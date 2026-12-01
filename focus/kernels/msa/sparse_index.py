"""Sparse indices: per-token forward q2k and CSR-format inverse k2q.

q2k uses a fixed top-k capacity with block IDs sorted in descending order.
k2q represents the set of queries attending to each KV block via row_ptr and
flat payload arrays, while carrying the selected-block ordinal for RiRoPE.
The inverse index is grouped by token tiles to improve memory locality in the
backward kernel. The production backward path uses build_kv_mha_work to
schedule all queries per KV block.
"""
from typing import NamedTuple, Optional

import random

import torch
import triton
import triton.language as tl

from ..common.py_utils import ceildiv


class SparseIndex(NamedTuple):
    """Sparse index for a batch. Both block IDs and token IDs are **document-local**.

    Attributes:
        q2k_idx: ``[Hkv, total_q, topk]`` int32, selected block IDs per token in
            **descending** order (from the diagonal block backward), padded with
            ``-1``. Descending order makes the dynamic PE ordinal equal to the
            slot index, allowing incremental rotation in the forward pass.
        k2q_row_ptr: ``[Hkv, total_kv_blocks + 1]`` int32, CSR row pointers.
        k2q_q_indices: ``[Hkv, nnz]`` int32, query token IDs attending to each
            block, grouped in **ascending** tile order within each row.
        k2q_pe: ``[Hkv, nnz]`` int32, dynamic PE ordinals aligned with
            ``k2q_q_indices``.
        kv_block_num_per_seq: ``[seq_num]`` int32, KV block count per document.
        kv_block_offset: ``[seq_num]`` int32, starting KV block row offset per
            document.
    """

    q2k_idx: torch.Tensor
    k2q_row_ptr: torch.Tensor
    k2q_q_indices: torch.Tensor
    k2q_pe: torch.Tensor
    kv_block_num_per_seq: torch.Tensor
    kv_block_offset: torch.Tensor


def build_q2k(sel: torch.Tensor, topk: int):
    """Convert a dense selection mask to a per-token rectangular q2k index.

    Args:
        sel: ``[Hkv, total_q, kv_block_num]`` bool, per-token block selection.
        topk: Block budget per token (maximum number of True entries per row).

    Returns:
        ``[Hkv, total_q, topk]`` int32, block IDs in descending order, ``-1`` padded.
    """
    Hkv, total_q, kv_block_num = sel.shape
    dev = sel.device
    ar = torch.arange(kv_block_num, device=dev)

    # Extract selected block IDs in descending order: mark unselected slots as
    # -1 and stable-sort descending so -1 naturally sinks to the tail.
    keyed = torch.where(sel, ar.expand_as(sel), torch.full_like(ar.expand_as(sel), -1))
    order = keyed.argsort(dim=-1, descending=True, stable=True)
    return keyed.gather(-1, order)[..., :topk].contiguous().to(torch.int32)


# Token tile width for bucketed counting sort. Empirically tuned on H20:
#
#   S       TT=64   128    256    512   1024   4096      <- build speedup vs. sort
#   4096    2.27x  2.20x  2.16x  2.09x  2.00x  2.19x
#   16384   2.80x  3.06x  2.99x  2.92x  2.66x  2.23x
#
# Across all 12 cells the fused backward kernel time stays at 0.992-1.001x, so
# a wide range of TT is safe. TT=256 is near-optimal at both lengths while
# keeping the bucket table at 0.13 MB (TT=64 takes 0.52 MB at S=16384).
#
# TT must not be too large: it bounds the length of unordered segments within
# each CSR row. Shuffling segments <=256 entries is free (0.96-1.00x), whereas
# full-row shuffling costs 1.11x. Retune jointly with backward kernel timing.
_CSR_TILE_TOKENS = 256


@triton.jit
def _csr_count_kernel(
    q2k_ptr,                # [Hkv, total_q, topk] int32, block IDs (seq-local or global)
    base_ptr,               # [total_q] int32, global block offset; unread when HAS_BASE is False
    counts_ptr,             # [Hkv, bucket_num] int32, output count per (block, tile) bucket
    total_q, topk, tile_num, bucket_num,
    s_q2k_h, s_q2k_t,
    HAS_BASE: tl.constexpr, TT: tl.constexpr, BLOCK: tl.constexpr,
):
    """Pass 1: histogram. Bucket ID = ``blk * tile_num + token_tile``.

    Buckets are block-major / tile-minor: a single exclusive prefix sum over
    the flattened bucket axis yields both (a) grouping by block (strided read
    gives ``row_ptr``) and (b) ascending token-tile order within each block.
    Only the intra-tile order is non-deterministic (atomic contention order).
    """
    h = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = total_q * topk
    inb = i < n
    # Flattened layout is [token, slot]; recover coordinates via div/mod.
    t = i // topk
    slot = i % topk
    blk = tl.load(q2k_ptr + h * s_q2k_h + t * s_q2k_t + slot, mask=inb, other=-1)
    ok = inb & (blk >= 0)
    if HAS_BASE:
        # Sequence-local -> global, matching `block_base` in `build_k2q_csr`.
        # Must run after `ok`: empty slots hold -1 and adding an offset would
        # turn them into valid block IDs.
        blk = blk + tl.load(base_ptr + t, mask=ok, other=0)
    tl.atomic_add(counts_ptr + h * bucket_num + blk * tile_num + t // TT, 1, mask=ok)


@triton.jit
def _csr_scatter_kernel(
    q2k_ptr,                # [Hkv, total_q, topk] int32
    base_ptr,               # [total_q] int32; unread when HAS_BASE is False
    cursor_ptr,             # [Hkv, bucket_num] int32, bucket cursors advanced in place
    qi_ptr,                 # [Hkv, nnz] int32, output owner token IDs
    pe_ptr,                 # [Hkv, nnz] int32, output dynamic PE ordinals (= q2k slot index)
    total_q, topk, tile_num, bucket_num, nnz,
    s_q2k_h, s_q2k_t,
    HAS_BASE: tl.constexpr, TT: tl.constexpr, BLOCK: tl.constexpr,
):
    """Pass 2: scatter. Each entry lands at ``cursor[h, bucket]++``.

    ``cursor`` is modified in place, so it must be a dedicated copy of the
    exclusive prefix sum rather than a view of ``row_ptr``. Intra-bucket order
    depends on atomic contention and may vary across runs; this is allowed
    because row order is a performance contract (tile-level grouping) rather
    than a strict correctness requirement (see :func:`build_k2q_csr`).
    """
    h = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = total_q * topk
    inb = i < n
    t = i // topk
    slot = i % topk
    blk = tl.load(q2k_ptr + h * s_q2k_h + t * s_q2k_t + slot, mask=inb, other=-1)
    ok = inb & (blk >= 0)
    if HAS_BASE:
        blk = blk + tl.load(base_ptr + t, mask=ok, other=0)
    pos = tl.atomic_add(cursor_ptr + h * bucket_num + blk * tile_num + t // TT,
                        1, mask=ok)
    tl.store(qi_ptr + h * nnz + pos, t, mask=ok)
    # The PE ordinal is simply the slot index because each q2k row is sorted
    # descending from the diagonal block, so no second pass is needed.
    tl.store(pe_ptr + h * nnz + pos, slot, mask=ok)


def build_k2q_csr(q2k_idx: torch.Tensor, kv_block_num: int,
                  block_base: Optional[torch.Tensor] = None,
                  _impl: str = "counting"):
    """Transpose q2k into a CSR inverse index carrying dynamic PE ordinals.

    Each PE ordinal comes directly from the slot index in ``q2k_idx``: because
    every row is sorted descending from the diagonal block, slot ``m`` is the
    ``m``-th selected block for that token. Carrying it during transposition
    avoids recomputing ordinals in the dK/dV backward pass.

    Args:
        q2k_idx: ``[Hkv, total_q, topk]`` int32, ``-1`` marks empty slots.
        kv_block_num: Total number of KV blocks (CSR rows). Must match the
            coordinate space of ``block_base`` (global if provided, else
            sequence-local).
        block_base: Optional ``[total_q]`` int32 global block offset per token
            (output of :func:`build_token_block_base`). When provided,
            sequence-local block IDs in ``q2k_idx`` are promoted to global IDs
            on the fly without materializing an intermediate tensor. Empty
            ``-1`` slots are left unmodified.
        _impl: ``"counting"`` (default, two Triton kernels + one cumsum) or
            ``"sort"`` (``torch.sort`` path yielding strict ascending order
            within each row). Underscore-prefixed for cross-checking both
            implementations. Callers needing strict ascending row order should
            select ``"sort"``; the production fused backward gathers Q/dO per
            row and only relies on tile-level grouping.

    Returns:
        ``(row_ptr, q_indices, pe)`` with shapes ``[Hkv, kv_block_num + 1]``,
        ``[Hkv, nnz]``, and ``[Hkv, nnz]``.

        Under ``"counting"``, entries within each row are grouped by ascending
        token tile, while intra-tile order depends on atomic contention and may
        vary across runs (do not compare ``q_indices`` / ``pe`` across runs
        with ``torch.equal``). Row order is a performance contract rather than
        a correctness contract: shuffling segments <=256 entries preserves
        backward kernel speed (0.96-1.00x), whereas full-row shuffling slows
        the backward kernel by 1.05-1.12x with negligible numerical drift
        (~5e-6).
    """
    Hkv, total_q, topk = q2k_idx.shape
    dev = q2k_idx.device
    n = total_q * topk

    if _impl not in ("counting", "sort"):
        raise ValueError(f"_impl must be 'counting' or 'sort'; got {_impl!r}")

    if _impl == "counting":
        return _build_k2q_csr_counting(q2k_idx, kv_block_num, block_base)

    blk = q2k_idx.reshape(Hkv, n).long()  # [Hkv, total_q, topk] -> [Hkv, total_q * topk]

    valid = blk >= 0
    if block_base is not None:
        # Sequence-local -> global. `valid` was computed before adding `base`,
        # so empty (-1) slots remain negative and map to the sentinel below.
        base = (block_base.to(torch.int64)
                .unsqueeze(-1).expand(total_q, topk).reshape(n)
                .unsqueeze(0))                       # [1, n], broadcasts across Hkv
        blk = torch.where(valid, blk + base, blk)
    q_of = (torch.arange(total_q, device=dev)
            .unsqueeze(-1).expand(total_q, topk).reshape(n)
            .unsqueeze(0).expand(Hkv, n))
    pe_of = (torch.arange(topk, device=dev)
             .unsqueeze(0).expand(total_q, topk).reshape(n)
             .unsqueeze(0).expand(Hkv, n))

    counts = torch.zeros(Hkv, kv_block_num, dtype=torch.int32, device=dev)
    counts.scatter_add_(1, torch.where(valid, blk, torch.zeros_like(blk)),
                        valid.to(torch.int32))

    row_ptr = torch.zeros(Hkv, kv_block_num + 1, dtype=torch.int32, device=dev)
    row_ptr[:, 1:] = counts.cumsum(-1).to(torch.int32)

    # One stable sort both groups by block and preserves ascending q_idx within
    # each group (since q_of is already non-decreasing along the flat axis).
    # Empty slots get sentinel key kv_block_num and sort to the end.
    key = torch.where(valid, blk, torch.full_like(blk, kv_block_num))
    sorted_key, order = key.sort(dim=-1, stable=True)
    sorted_q = q_of.gather(-1, order)
    sorted_pe = pe_of.gather(-1, order)
    keep = sorted_key < kv_block_num

    # Left-align and trim to max nnz across heads (empty slots are already at
    # the tail), avoiding a per-head Python loop.
    nnz = int(keep.sum(-1).max().item()) if Hkv > 0 else 0
    q_indices = torch.where(keep, sorted_q, torch.full_like(sorted_q, -1))
    pe = torch.where(keep, sorted_pe, torch.full_like(sorted_pe, -1))
    q_indices = q_indices[:, :nnz].contiguous().to(torch.int32)
    pe = pe[:, :nnz].contiguous().to(torch.int32)

    return row_ptr, q_indices, pe


def _build_k2q_csr_counting(q2k_idx: torch.Tensor, kv_block_num: int,
                            block_base: Optional[torch.Tensor],
                            tile_tokens: int = _CSR_TILE_TOKENS):
    """Bucketed counting-sort implementation for :func:`build_k2q_csr`.

    Transposing is naturally a counting sort rather than a comparison sort:
    ``torch.sort`` accounted for ~71% of the previous build time plus two
    payload gathers. Because the histogram and prefix sum are required for
    ``row_ptr`` anyway, adding one scatter pass speeds up index construction
    by 2.16-3.07x while keeping backward kernel latency at 0.988-1.001x.

    Bucketing by ``(block, token_tile)`` rather than ``block`` alone is
    essential: naive per-block counting sort leaves rows completely unordered,
    slowing the backward kernel by ~1.11x (losing more time than the build
    saves). Packing payloads into int64 sort keys was also tested and proved
    slower (0.93-0.97x) due to wider radix-sort keys.
    """
    Hkv, total_q, topk = q2k_idx.shape
    dev = q2k_idx.device
    n = total_q * topk
    tile_num = ceildiv(total_q, tile_tokens) if total_q else 1
    bucket_num = kv_block_num * tile_num

    counts = torch.zeros(Hkv, bucket_num, dtype=torch.int32, device=dev)
    has_base = block_base is not None
    # `base_ptr` is never dereferenced when `HAS_BASE` is False (constexpr
    # branch), so an existing tensor serves as a zero-allocation placeholder.
    base_arg = block_base if has_base else counts
    BLOCK = 1024
    grid = (ceildiv(n, BLOCK) if n else 1, Hkv)
    if n and Hkv:
        _csr_count_kernel[grid](
            q2k_idx, base_arg, counts, total_q, topk, tile_num, bucket_num,
            q2k_idx.stride(0), q2k_idx.stride(1),
            HAS_BASE=has_base, TT=tile_tokens, BLOCK=BLOCK, num_warps=4)

    # Bucket axis -> row_ptr: sum across tiles per block (block-major layout
    # reduces via view + sum without a gather).
    per_block = counts.view(Hkv, kv_block_num, tile_num).sum(-1)
    row_ptr = torch.zeros(Hkv, kv_block_num + 1, dtype=torch.int32, device=dev)
    row_ptr[:, 1:] = per_block.cumsum(-1).to(torch.int32)

    # Bucket cursors = exclusive prefix sum over the flat bucket axis. Must be
    # a fresh tensor since the scatter kernel advances it in place.
    cursor = (counts.cumsum(-1) - counts).to(torch.int32)

    # Single unavoidable D2H sync to size the output payload tensors (matches
    # the sort path's sync count).
    nnz = int(row_ptr[:, -1].max()) if Hkv else 0
    q_indices = torch.full((Hkv, nnz), -1, dtype=torch.int32, device=dev)
    pe = torch.full((Hkv, nnz), -1, dtype=torch.int32, device=dev)
    if n and Hkv and nnz:
        _csr_scatter_kernel[grid](
            q2k_idx, base_arg, cursor, q_indices, pe,
            total_q, topk, tile_num, bucket_num, nnz,
            q2k_idx.stride(0), q2k_idx.stride(1),
            HAS_BASE=has_base, TT=tile_tokens, BLOCK=BLOCK, num_warps=4)
    return row_ptr, q_indices, pe


def build_sparse_index(
    sel: torch.Tensor,
    topk: int,
    cu_seqlens_k: torch.Tensor,
    block_size: int,
) -> SparseIndex:
    """Build the complete sparse index (forward q2k + inverse CSR k2q).

    Args:
        sel: ``[Hkv, total_q, kv_block_num]`` bool, per-token selection with
            document-local block IDs.
        topk: Block budget per token.
        cu_seqlens_k: ``[seq_num + 1]`` int32 cumulative key lengths.
        block_size: KV block size.

    Returns:
        :class:`SparseIndex`.
    """
    kv_block_num = sel.shape[-1]
    q2k_idx = build_q2k(sel, topk)
    row_ptr, q_indices, pe = build_k2q_csr(q2k_idx, kv_block_num)

    seqlens_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int32)
    kv_block_num_per_seq = (seqlens_k + block_size - 1) // block_size
    kv_offset = torch.cumsum(kv_block_num_per_seq, 0) - kv_block_num_per_seq

    return SparseIndex(
        q2k_idx=q2k_idx,
        k2q_row_ptr=row_ptr,
        k2q_q_indices=q_indices,
        k2q_pe=pe,
        kv_block_num_per_seq=kv_block_num_per_seq.to(torch.int32),
        kv_block_offset=kv_offset.to(torch.int32),
    )


# ---------------------------------------------------------------------------
# Reference implementations (pure-Python loops used as test oracles)
# ---------------------------------------------------------------------------


def build_q2k_ref(sel: torch.Tensor, topk: int):
    """Naive reference implementation of :func:`build_q2k`."""
    Hkv, total_q, kv_block_num = sel.shape
    out = torch.full((Hkv, total_q, topk), -1, dtype=torch.int32)
    s = sel.cpu()
    for h in range(Hkv):
        for q in range(total_q):
            picked = [j for j in range(kv_block_num - 1, -1, -1) if s[h, q, j]]
            for m, j in enumerate(picked[:topk]):
                out[h, q, m] = j
    return out.to(sel.device)


def build_k2q_csr_ref(q2k_idx: torch.Tensor, kv_block_num: int,
                      block_base: Optional[torch.Tensor] = None):
    """Naive reference implementation of :func:`build_k2q_csr`."""
    Hkv, total_q, topk = q2k_idx.shape
    idx = q2k_idx.cpu()
    base = (block_base.cpu().tolist() if block_base is not None
            else [0] * total_q)
    rows = [[[] for _ in range(kv_block_num)] for _ in range(Hkv)]
    for h in range(Hkv):
        for q in range(total_q):
            for m in range(topk):
                j = int(idx[h, q, m])
                if j >= 0:
                    rows[h][j + int(base[q])].append((q, m))
    counts = [[len(rows[h][j]) for j in range(kv_block_num)] for h in range(Hkv)]
    nnz = max(sum(c) for c in counts) if Hkv else 0

    row_ptr = torch.zeros(Hkv, kv_block_num + 1, dtype=torch.int32)
    q_indices = torch.full((Hkv, nnz), -1, dtype=torch.int32)
    pe = torch.full((Hkv, nnz), -1, dtype=torch.int32)
    for h in range(Hkv):
        p = 0
        for j in range(kv_block_num):
            row_ptr[h, j] = p
            for q, m in sorted(rows[h][j]):     # ascending q within each row
                q_indices[h, p] = q
                pe[h, p] = m
                p += 1
        row_ptr[h, kv_block_num] = p
    dev = q2k_idx.device
    return row_ptr.to(dev), q_indices.to(dev), pe.to(dev)


def build_k2q_csr_counting_ref(q2k_idx: torch.Tensor, kv_block_num: int,
                               block_base: Optional[torch.Tensor] = None,
                               tile_tokens: int = _CSR_TILE_TOKENS,
                               race_seed: Optional[int] = None):
    """Naive bucketed reference for :func:`_build_k2q_csr_counting`.

    Unlike :func:`build_k2q_csr_ref` (which sorts strictly by ``q``), this
    reference mirrors the kernel's ``blk * tile_num + q // TT`` bucket layout
    so tests can pin the tile-grouping structure directly.

    Args:
        q2k_idx (torch.Tensor): ``[Hkv, total_q, topk]`` int32, ``-1`` marks
            empty slots.
        kv_block_num (int): Total KV block count in the same coordinate space
            as ``block_base``.
        block_base (Optional[torch.Tensor]): ``[total_q]`` int32 per-token
            global block offset. Empty ``-1`` slots are left unmodified.
            Defaults to None.
        tile_tokens (int): Token tile width corresponding to ``TT``.
            Defaults to ``_CSR_TILE_TOKENS``.
        race_seed (Optional[int]): When set, shuffles intra-bucket order to
            emulate atomic contention in the GPU scatter pass. Defaults to None
            (keeps ascending ``(q, slot)`` order within each bucket).

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``(row_ptr, q_indices, pe)``,
        with shapes ``[Hkv, kv_block_num + 1]``, ``[Hkv, nnz]``, ``[Hkv, nnz]``
        in int32 on ``q2k_idx.device``, padded with ``-1``.
    """
    Hkv, total_q, topk = q2k_idx.shape
    idx = q2k_idx.cpu()
    base = (block_base.cpu().tolist() if block_base is not None
            else [0] * total_q)
    tile_num = ceildiv(total_q, tile_tokens) if total_q else 1

    # Mirror the kernel's exact block-major / tile-minor bucket axis so entries
    # within each row are automatically grouped in ascending tile order.
    buckets = [[[] for _ in range(kv_block_num * tile_num)] for _ in range(Hkv)]
    for h in range(Hkv):
        for q in range(total_q):
            for m in range(topk):
                j = int(idx[h, q, m])
                if j < 0:
                    continue
                blk = j + int(base[q])
                buckets[h][blk * tile_num + q // tile_tokens].append((q, m))

    rng = random.Random(race_seed) if race_seed is not None else None
    nnz = max((sum(len(b) for b in buckets[h]) for h in range(Hkv)), default=0)

    row_ptr = torch.zeros(Hkv, kv_block_num + 1, dtype=torch.int32)
    q_indices = torch.full((Hkv, nnz), -1, dtype=torch.int32)
    pe = torch.full((Hkv, nnz), -1, dtype=torch.int32)
    for h in range(Hkv):
        p = 0
        for j in range(kv_block_num):
            row_ptr[h, j] = p
            for t in range(tile_num):
                entries = buckets[h][j * tile_num + t]
                if rng is not None:
                    entries = list(entries)
                    rng.shuffle(entries)
                for q, m in entries:
                    q_indices[h, p] = q
                    pe[h, p] = m
                    p += 1
        row_ptr[h, kv_block_num] = p

    dev = q2k_idx.device
    return row_ptr.to(dev), q_indices.to(dev), pe.to(dev)


def k2q_to_sel(row_ptr: torch.Tensor, q_indices: torch.Tensor,
               kv_block_num: int, total_q: int) -> torch.Tensor:
    """Convert CSR k2q back to a dense selection mask for round-trip tests."""
    Hkv = row_ptr.shape[0]
    sel = torch.zeros(Hkv, total_q, kv_block_num, dtype=torch.bool, device=row_ptr.device)
    rp = row_ptr.cpu()
    qi = q_indices.cpu()
    for h in range(Hkv):
        for j in range(kv_block_num):
            for p in range(int(rp[h, j]), int(rp[h, j + 1])):
                sel[h, int(qi[h, p]), j] = True
    return sel


def build_block_doc_map(cu_seqlens_k: torch.Tensor, block_size: int):
    """Map each global KV block to ``(kv_block_seq_idx, kv_block_local_idx)``.

    The KV-outer backward kernel loops over global block IDs, while causal and
    boundary checks operate in sequence-local coordinates. Both returned tables
    depend only on ``(cu_seqlens_k, block_size)`` and are independent of the
    selection data, so they can be reused across layers with matching shapes.

    Using ``searchsorted`` avoids the extra D2H syncs incurred by
    ``repeat_interleave`` with device-resident repeat counts; only the final
    ``kv_block_num`` length scalar is read back once on the host.

    Args:
        cu_seqlens_k: ``[seq_num + 1]`` cumulative key lengths.
        block_size: KV block size.

    Returns:
        ``(kv_block_seq_idx, kv_block_local_idx)``, each ``[kv_block_num]`` int32.
    """
    dev = cu_seqlens_k.device
    seqlens = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int64)
    per_seq = (seqlens + block_size - 1) // block_size  # blocks per sequence, (seq_num,)
    seq_num = per_seq.numel()

    # Cumulative block offsets: sequence s owns blocks [cu_blk[s], cu_blk[s+1]).
    cu_blk = torch.zeros(seq_num + 1, device=dev, dtype=torch.int64)
    cu_blk[1:] = torch.cumsum(per_seq, 0)

    # Single unavoidable host readback to allocate the exact number of blocks
    # (a loose upper bound would introduce zero-owner padding blocks).
    kv_block_num = int(cu_blk[-1])

    blk = torch.arange(kv_block_num, device=dev, dtype=torch.int64)
    # `searchsorted(..., right=True) - 1` finds the containing [lo, hi) interval;
    # `clamp_` guards only against the degenerate boundary blk == cu_blk[-1].
    seq_idx = (torch.searchsorted(cu_blk, blk, right=True) - 1).clamp_(
        min=0, max=max(seq_num - 1, 0))
    local_idx = blk - cu_blk[seq_idx]
    return seq_idx.to(torch.int32).contiguous(), local_idx.to(torch.int32).contiguous()


def build_token_block_base(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    block_size: int,
    total_q: int,
) -> torch.Tensor:
    """Return ``[total_q]`` int32 global KV block offsets per query token.

    Provides the additive offset for promoting sequence-local block IDs to
    global block IDs (``global = local + base[token]``). Passing this as
    ``block_base`` to :func:`build_k2q_csr` avoids materializing an
    intermediate ``[Hkv, total_q, topk]`` global index tensor. Depends only on
    sequence shapes, so it can be reused across layers.

    Args:
        cu_seqlens_q: ``[seq_num + 1]`` cumulative query lengths.
        cu_seqlens_k: ``[seq_num + 1]`` cumulative key lengths.
        block_size: KV block size.
        total_q: Total number of query tokens. Supplied by the caller (e.g.
            ``q.shape[0]``) so this helper performs zero device->host syncs.

    Returns:
        ``[total_q]`` int32 with no device->host synchronization.
    """
    dev = cu_seqlens_k.device
    seqlens_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int64)
    per_seq = (seqlens_k + block_size - 1) // block_size
    offs = torch.cumsum(per_seq, 0) - per_seq                  # [seq_num]

    seq_num = cu_seqlens_q.numel() - 1                         # host-side from tensor shape
    tok = torch.arange(total_q, device=dev, dtype=cu_seqlens_q.dtype)
    seq_of_tok = (torch.searchsorted(cu_seqlens_q, tok, right=True) - 1).clamp_(
        min=0, max=max(seq_num - 1, 0))
    return offs[seq_of_tok].to(torch.int32).contiguous()

def build_kv_mha_work(
    row_ptr: torch.Tensor,
    kv_block_num: int,
    q_head_per_kv: int,
):
    """Build MHA-expanded work items: one item = ``(q_head, kv_block, all owners)``.

    Unlike fixed-chunk packing (which splits owners into ``tile_q`` work items
    and duplicates per-item prologue work when ``tile_q`` shrinks), each work
    item here covers all owners of one ``(q_head, kv_block)`` pair and loops
    internally by ``tile_q``. This allows smaller ``tile_q`` for fused dK/dV
    register pressure without multiplying work items, while expanding the GQA
    group into work items so each item keeps dedicated ``acc_dk`` / ``acc_dv``
    accumulators.

    Row indices are not materialized into an ``O(nnz * G)`` table; each item
    records only ``(csr_lo, owner_num)`` and reads ``tile_q`` row IDs per inner
    iteration directly from ``q_indices``.

    Args:
        row_ptr: ``[Hkv, kv_block_num + 1]`` int32 CSR row pointers (from
            :func:`build_k2q_csr`).
        kv_block_num: Total number of KV blocks.
        q_head_per_kv: GQA group size ``G``; each active ``(kv_head, block)``
            expands into ``G`` work items.

    Returns:
        ``(work, work_num)``:

        * ``work``: ``[work_num, 4]`` int32 rows of
          ``(q_head_idx, kv_block, csr_lo, owner_num)``. ``kv_head_idx`` is
          recovered as ``q_head_idx // q_head_per_kv``.
        * ``work_num``: ``int``, total number of active work items.

    Note:
        Blocks with zero owners produce no work items (they contribute nothing
        to dK/dV), so ``work_num`` is typically smaller than
        ``Hkv * kv_block_num * G``.
    """
    Hkv = row_ptr.shape[0]
    dev = row_ptr.device
    if Hkv == 0 or kv_block_num == 0 or q_head_per_kv == 0:
        return torch.zeros((0, 4), dtype=torch.int32, device=dev), 0

    rp = row_ptr.long()
    lo = rp[:, :-1].reshape(-1)                     # [Hkv * kv_block_num]
    counts = rp[:, 1:].reshape(-1) - lo
    live = counts > 0
    if not bool(live.any()):
        return torch.zeros((0, 4), dtype=torch.int32, device=dev), 0

    flat = torch.nonzero(live, as_tuple=True)[0]    # flat indices of active (head, block)
    kv_head = flat // kv_block_num
    blk = flat - kv_head * kv_block_num
    csr_lo = lo[flat]
    owner_num = counts[flat]

    # Expand each (kv_head, block) into G q_heads consecutively so adjacent
    # items share the same K/V block in L2 cache.
    g = torch.arange(q_head_per_kv, device=dev)
    q_head = (kv_head[:, None] * q_head_per_kv + g[None, :]).reshape(-1)
    rep = lambda t: t[:, None].expand(-1, q_head_per_kv).reshape(-1)
    work = torch.stack([q_head, rep(blk), rep(csr_lo), rep(owner_num)],
                       dim=1).to(torch.int32)

    # Note: sorting work items descending by owner_num (LPT scheduling) was
    # benchmarked across 120 configs and measured 0.987-1.003x (median 1.000x)
    # because this kernel is memory/latency-bound rather than compute-bound,
    # so keeping contiguous per-block GQA ordering is preferable.
    return work.contiguous(), int(work.shape[0])


def build_kv_mha_work_ref(row_ptr: torch.Tensor, kv_block_num: int,
                          q_head_per_kv: int):
    """Naive Python-loop reference implementation of :func:`build_kv_mha_work`."""
    rows = []
    Hkv = row_ptr.shape[0]
    rp = row_ptr.tolist()
    for h in range(Hkv):
        for b in range(kv_block_num):
            lo, hi = rp[h][b], rp[h][b + 1]
            if hi <= lo:
                continue
            for g in range(q_head_per_kv):
                rows.append([h * q_head_per_kv + g, b, lo, hi - lo])
    if not rows:
        return torch.zeros((0, 4), dtype=torch.int32, device=row_ptr.device), 0
    return (torch.tensor(rows, dtype=torch.int32, device=row_ptr.device),
            len(rows))


# Sentinel pushed to the tail during ascending sort and used to mark invalid
# slots. Uses INT32_MAX (strictly larger than any valid block ID) rather than
# -1, which would sort to the front and break left-neighbor deduplication.
_UNION_SENT_TL = tl.constexpr(2 ** 31 - 1)


@triton.jit
def _union_group_kernel(
    cu_ptr,                 # [seq_num + 1] int32 cumulative query lengths
    seq_of_ptr,             # [tile_cap] int32, output sequence index for tile t
    toklo_ptr,              # [tile_cap] int32, output token start offset within its sequence
    nvalid_ptr,             # [1] int32, output valid work item count = tile_num * kv_head_num
    tile_cap, seq_num, kv_head_num,
    TOK: tl.constexpr, BLOCK: tl.constexpr, SEQ_POW2: tl.constexpr,
):
    """Build the tile-to-sequence grouping table in a single Triton launch.

    Groups never cross sequence boundaries because ``q2k`` block IDs are
    sequence-local: each sequence is partitioned into ``ceil(seqlen / TOK)``
    tiles starting at local offset 0. A linear scan over ``seq_num`` (typically
    <= 64) runs entirely in registers without branch divergence.
    """
    pid = tl.program_id(0)
    t = pid * BLOCK + tl.arange(0, BLOCK)
    inb = t < tile_cap

    # Linear scan: `accum` accumulates tile counts across sequences to locate
    # the first sequence where `t < accum`. The exact `tile_num` is computed on
    # device while the grid uses the static upper bound `total_q // TOK + seq_num`.
    s_idx = tl.zeros((BLOCK,), dtype=tl.int32)
    base = tl.zeros((BLOCK,), dtype=tl.int32)      # cumulative tiles before this sequence
    accum = tl.zeros((BLOCK,), dtype=tl.int32)
    for s in tl.range(0, SEQ_POW2):
        ok = s < seq_num
        bos = tl.load(cu_ptr + s, mask=ok, other=0)
        eos = tl.load(cu_ptr + s + 1, mask=ok, other=0)
        cnt = tl.where(ok, (eos - bos + TOK - 1) // TOK, 0)
        # Advance while tile t has not yet been placed (t >= accum + cnt).
        not_yet = t >= accum + cnt
        s_idx = tl.where(not_yet & ok, s + 1, s_idx)
        base = tl.where(not_yet & ok, accum + cnt, base)
        accum = accum + cnt

    # After the loop, `accum` equals the exact total tile count in every lane.
    # Padding slots (t >= tile_num) write safe dummy coordinates (0, 0) and are
    # excluded by the `nvalid` prefix bound in dQ.
    live = t < accum
    tl.store(seq_of_ptr + t, tl.where(live, s_idx, 0), mask=inb)
    tl.store(toklo_ptr + t, tl.where(live, (t - base) * TOK, 0), mask=inb)
    if pid == 0:
        # All lanes hold the same scalar `accum`; reduce to a scalar store.
        tl.store(nvalid_ptr, tl.min(accum, axis=0) * kv_head_num)


@triton.jit
def _union_gather_kernel(
    q2k_ptr,                # [kv_head_num, total_q, topk] int32
    keys_ptr,               # [work_num, N] int32, output block IDs padded with sentinel
    coord_ptr,              # [work_num, 3] int32, output (kv_head_idx, seq_idx, tok_lo)
    cu_ptr,                 # [seq_num + 1] int32 cumulative query lengths
    seq_of_ptr, toklo_ptr,  # [tile_cap] int32 grouping table from `_union_group_kernel`
    kv_head_num, topk, s_q2k_h, s_q2k_t,
    TOK: tl.constexpr, N_POW2: tl.constexpr,
):
    """One program per work item: gather its tile's block IDs and coordinates."""
    w = tl.program_id(0)
    # Tile-major work-item indexing (`w = t * kv_head_num + h`) ensures the
    # `tile_num * kv_head_num` active rows form a contiguous prefix, so dQ can
    # exclude all padding rows with a single loop upper bound.
    h = w % kv_head_num
    t = w // kv_head_num
    # `N_POW2` rounds `TOK * topk` up to a power of two for `tl.arange`; extra
    # lanes are masked out.
    i = tl.arange(0, N_POW2)
    n = TOK * topk
    inb = i < n
    tok_i = i // topk                  # token index within the tile
    slot_i = i % topk                  # top-k slot index for that token

    # Tiles never cross sequence boundaries (guaranteed by `seq_of` / `toklo`),
    # so single-sequence inputs simply pass `cu = [0, total_q]`.
    seq_idx = tl.load(seq_of_ptr + t)
    bos = tl.load(cu_ptr + seq_idx)
    tok_lo = tl.load(toklo_ptr + t)
    seqlen = tl.load(cu_ptr + seq_idx + 1) - bos
    g = bos + tok_lo + tok_i
    live = (tok_lo + tok_i) < seqlen

    ok = inb & live
    idv = tl.load(q2k_ptr + h * s_q2k_h + g * s_q2k_t + slot_i, mask=ok, other=-1)
    # Map empty slots (-1) and out-of-range tokens to sentinel so they sort last.
    tl.store(keys_ptr + w * n + i,
             tl.where(ok & (idv >= 0), idv, _UNION_SENT_TL), mask=inb)

    # Store only the shape-dependent coordinates here; data-dependent
    # `union_num` is written separately by the pack kernel.
    tl.store(coord_ptr + w * 3 + 0, h)
    tl.store(coord_ptr + w * 3 + 1, seq_idx)
    tl.store(coord_ptr + w * 3 + 2, tok_lo)


@triton.jit
def _union_pack_kernel(
    srt_ptr,                # [work_num, N] int32, ascending block IDs, sentinel-padded
    idx_ptr,                # [work_num, N] int64, original indices returned by sort
    union_ptr,              # [work_num] int32, output union size per work item
    blk_ptr,                # [work_num, U_CAP] int32, output left-aligned union blocks
    bitmask_ptr,            # [work_num, TOK, WORD_NUM] int32, output per-token bitmask
    u_cap, word_num, topk,
    TOK: tl.constexpr, N: tl.constexpr, N_POW2: tl.constexpr,
):
    """One program per work item: deduplicate, left-align, and build bitmasks.

    Inputs must already be sorted in ascending block-ID order (via
    ``torch.sort`` on the host; see :func:`build_q_union_work`).
    """
    w = tl.program_id(0)
    i = tl.arange(0, N_POW2)
    inb = i < N
    key = tl.load(srt_ptr + w * N + i, mask=inb, other=_UNION_SENT_TL)
    # Left neighbor: lane 0 uses -1 (never matches any valid block ID).
    prev = tl.load(srt_ptr + w * N + i - 1, mask=inb & (i > 0), other=-1)
    live = (key != _UNION_SENT_TL) & inb
    is_new = (key != prev) & live
    # Prefix sum gives compact left-aligned slot positions [0, union_num).
    slot = tl.cumsum(is_new.to(tl.int32), 0) - 1
    union_num = tl.sum(is_new.to(tl.int32), 0)

    tl.store(union_ptr + w, union_num)
    tl.store(blk_ptr + w * u_cap + slot, key, mask=is_new)

    # Bitmask: token `tok_of[i]` selected union block `slot[i]`. Dividing the
    # sort index by `topk` recovers the source token without a searchsorted lookup.
    #
    # Must use `atomic_or` rather than `atomic_add`: duplicate block IDs within
    # a single token's `q2k` row map to the same bit position, where addition
    # would carry into neighboring bits while bitwise OR is idempotent.
    tok_of = (tl.load(idx_ptr + w * N + i, mask=inb, other=0) // topk).to(tl.int32)
    addr = bitmask_ptr + w * TOK * word_num + tok_of * word_num + slot // 32
    tl.atomic_or(addr, (1 << (slot % 32)).to(tl.int32), mask=live)

def build_q_union_work(
    q2k: torch.Tensor,
    tok_per_tile: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
):
    """Build Q-outer work tables carrying per-tile unions of selected KV blocks.

    Each work item covers ``tok_per_tile`` query tokens (typically
    ``128 / q_head_per_kv`` when GQA heads are packed into the 128-row MMA
    M-tile) for a single KV head, along with the sorted union of their selected
    blocks and a compact per-token bitmask for O(1) membership checks in dQ.
    Taking sparse ``q2k`` directly avoids materializing an
    ``O(S^2 / block_size)`` dense selection mask.

    Work items never cross sequence boundaries because ``q2k`` block IDs are
    sequence-local. Passing ``cu_seqlens_q`` partitions each sequence
    independently; ``None`` is shorthand for ``[0, total_q]``.

    Args:
        q2k: ``[kv_head_num, total_q, topk]`` int32 sequence-local selected
            block IDs, ``-1`` for empty slots (order within each row does not
            matter).
        tok_per_tile: Number of query tokens per work item
            (``128 / q_head_per_kv``).
        cu_seqlens_q: ``[seq_num + 1]`` cumulative query lengths. ``None``
            maps to the single-sequence varlen case ``[0, total_q]``.

    Returns:
        ``(work_coord, union_num, work_blk, work_bitmask, valid_work_num)``:

        * ``work_coord``: ``[work_num, 3]`` int32 rows of
          ``(kv_head_idx, seq_idx, tok_lo)``, where ``tok_lo`` is the token
          start offset within its sequence.
        * ``union_num``: ``[work_num]`` int32 exact union size (``<= u_cap``),
          used as the kernel's per-item KV loop upper bound.
        * ``work_blk``: ``[work_num, u_cap]`` int32 union block IDs sorted
          ascending, left-aligned in the first ``union_num`` slots and padded
          with ``-1``.
        * ``work_bitmask``: ``[work_num, tok_per_tile, ceil(u_cap / 32)]``
          int32 bitmask indicating whether token ``t`` selected union block
          ``u``.
        * ``valid_work_num``: ``[1]`` int32 device tensor giving the number of
          valid prefix rows. Callers must use this (not ``work_coord.shape[0]``)
          as the kernel work-item bound so trailing padding rows are never
          executed.

    Note:
        ``u_cap = tok_per_tile * topk`` (``work_blk.shape[1]``) is a static
        allocation capacity, **not** the kernel loop bound. Keeping ``u_cap``
        independent of data prevents JIT recompilation on varying max union
        sizes while ``union_num`` keeps per-item KV iteration exact.
    """
    kv_head_num, total_q, topk = q2k.shape
    dev = q2k.device
    u_cap = tok_per_tile * topk           # static capacity; see docstring Note
    word_num = (u_cap + 31) // 32
    # `cu_seqlens_q is None` is shorthand for single-sequence `[0, total_q]`;
    # all callers share the same varlen path.
    cu = (torch.tensor([0, total_q], dtype=torch.int32, device=dev)
          if cu_seqlens_q is None else cu_seqlens_q.to(torch.int32))
    seq_num = cu.numel() - 1

    # Static upper bound on total tiles across sequences:
    # sum_s ceil(l_s / tok) <= total_q // tok + seq_num.
    # Keeping tensor shapes dependent only on `(total_q, seq_num)` preserves
    # CUDA graph bucket compatibility while adding at most `seq_num` empty
    # trailing items (avoiding multiplicative `ceil(max_seqlen / tok) * seq_num`
    # blowup on skewed packed batches). Empty inputs (`tile_cap == 0`) flow
    # through cleanly with zero-sized tensors and grid `(0,)`.
    tile_cap = total_q // tok_per_tile + seq_num

    # Compute the tile-to-sequence grouping table and exact `nvalid` on device
    # in one kernel launch (no host sync).
    seq_of = torch.empty(tile_cap, dtype=torch.int32, device=dev)
    toklo = torch.empty(tile_cap, dtype=torch.int32, device=dev)
    union_num = torch.empty(kv_head_num * tile_cap, dtype=torch.int32, device=dev)
    nvalid = torch.empty(1, dtype=torch.int32, device=dev)
    work_coord = torch.empty((kv_head_num * tile_cap, 3), dtype=torch.int32, device=dev)
    BLOCK = 256
    _union_group_kernel[(ceildiv(tile_cap, BLOCK),)](
        cu, seq_of, toklo, nvalid, tile_cap, seq_num, kv_head_num,
        TOK=tok_per_tile, BLOCK=BLOCK,
        SEQ_POW2=triton.next_power_of_2(max(seq_num, 1)), num_warps=4)

    # Gather -> sort -> pack. Sorting uses PyTorch's radix sort (faster than
    # in-kernel bitonic `tl.sort` and avoids int16 block-ID overflow).
    n = tok_per_tile * topk
    npow = triton.next_power_of_2(n)
    work_num = kv_head_num * tile_cap
    keys = torch.empty((work_num, n), dtype=torch.int32, device=dev)
    _union_gather_kernel[(work_num,)](
        q2k, keys, work_coord, cu, seq_of, toklo,
        kv_head_num, topk, q2k.stride(0), q2k.stride(1),
        TOK=tok_per_tile, N_POW2=npow, num_warps=4)

    srt, order = keys.sort(dim=-1)

    # Pre-fill `work_blk` with -1 and `work_bitmask` with 0: the pack kernel
    # writes only deduplicated union entries and active bit positions.
    work_blk = torch.full((work_num, u_cap), -1, dtype=torch.int32, device=dev)
    work_bitmask = torch.zeros((work_num, tok_per_tile, word_num), dtype=torch.int32,
                               device=dev)
    # Empirically chosen warp heuristic `clamp(N // 512, 4, 16)`: matches
    # autotuned steady-state latency across N=128..8192 without triggering
    # synchronous autotune benchmarks (which would break CUDA graph capture).
    _union_pack_kernel[(work_num,)](
        srt, order, union_num, work_blk, work_bitmask, u_cap, word_num, topk,
        TOK=tok_per_tile, N=n, N_POW2=npow,
        num_warps=max(4, min(16, n // 512)))
    return work_coord, union_num, work_blk, work_bitmask, nvalid


def build_q_union_work_ref(q2k: torch.Tensor, tok_per_tile: int,
                           cu_seqlens_q: Optional[torch.Tensor] = None):
    """Naive Python reference implementation of :func:`build_q_union_work`."""
    kv_head_num, total_q, topk = q2k.shape
    dev = q2k.device
    qc = q2k.cpu().tolist()
    cu = ([0, total_q] if cu_seqlens_q is None
          else cu_seqlens_q.cpu().tolist())

    tiles = []                              # (seq_idx, tok_lo, g_lo, g_hi)
    for d in range(len(cu) - 1):
        lo, hi = int(cu[d]), int(cu[d + 1])
        p = 0
        while p < hi - lo:
            n = min(tok_per_tile, hi - lo - p)
            tiles.append((d, p, lo + p, lo + p + n))
            p += n

    # Tile-major work-item indexing (`w = t * kv_head_num + h`) matches the
    # kernel so valid items form a contiguous prefix.
    rows, meta = [], []                     # sorted union per work item + (h, tile)
    for ti, (_, _, g_lo, g_hi) in enumerate(tiles):
        for h in range(kv_head_num):
            u = set()
            for t in range(g_lo, g_hi):
                u.update(j for j in qc[h][t] if j >= 0)
            rows.append(sorted(u))
            meta.append((h, ti))

    u_cap = tok_per_tile * topk             # static capacity, matching `build_q_union_work`
    word_num = (u_cap + 31) // 32
    work_num = len(rows)
    # Preserve `work_num` rows even for an all-empty selection (all `union_num`
    # equal 0), matching `build_q_union_work`.
    nt = len(tiles)
    coord = torch.zeros((work_num, 3), dtype=torch.int32)
    union_num = torch.zeros(work_num, dtype=torch.int32)
    blk = torch.full((work_num, u_cap), -1, dtype=torch.int32)
    bits = torch.zeros((work_num, tok_per_tile, word_num), dtype=torch.int64)
    for i, b in enumerate(rows):
        h, ti = meta[i]
        d, tok_lo, g_lo, g_hi = tiles[ti]
        coord[i, 0] = h
        coord[i, 1] = d
        coord[i, 2] = tok_lo
        union_num[i] = len(b)
        slot_of = {v: s for s, v in enumerate(b)}
        for j, v in enumerate(b):
            blk[i, j] = v
        for t in range(g_lo, g_hi):
            for v in qc[h][t]:
                if v >= 0:
                    s = slot_of[v]
                    bits[i, t - g_lo, s >> 5] |= (1 << (s & 31))
    bits = (bits - (bits >= 2 ** 31).long() * 2 ** 32).to(torch.int32)
    return (coord.to(dev), union_num.to(dev), blk.to(dev), bits.to(dev), work_num)

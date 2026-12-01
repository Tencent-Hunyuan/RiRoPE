"""Variable-length MSA block scoring and top-k selection in Triton.

Q and K have layouts [total_q, H, D] and [total_k, Hkv, D]. Cumulative sequence
lengths delimit documents; each document may have different query and key
lengths for cached decoding. KV contains raw tokens, so the number of blocks is
ceildiv(seqlen_k, block_size). Block IDs are document-local.

The kernel maintains top-k scores in registers. Packed int64 keys carry scores
and deterministic tie-breaks; the final selection is sorted by descending block
ID. Output reserves 1 + force_local_blocks + topk slots. The diagonal and forced
local blocks are merged with scored historical blocks.
"""
import math
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from ..common.py_utils import ceildiv, is_power_of_two
from ..common.triton.triton_online_topk import (
    SENTINEL,
    check_topk_shape,
    finalize_by_block_id,
    floor_div,
    init_running_topk,
    merge_topk,
    pack_score_blk,
)


class BlockIndexerOutput(NamedTuple):
    """What the block indexer returns: a ranked selection plus the optional carrier.

    The arity is **fixed at three** whether or not the argmax carrier was requested;
    ``argmax_pos`` is ``None`` when it was not. A tuple whose *length* varied with a
    flag forced every caller to re-derive which of two shapes it had been handed, and
    made ``idx, val = ...`` silently correct on one path and a ``ValueError`` on the
    other. Fixed arity plus a nullable field puts that question in the type.

    Both entry points return this: :func:`msa_block_scores_topk_varlen` (the kernel)
    and :func:`~.block_indexer_interface.msa_block_indexer` (the autograd wrapper), so
    the wrapper's "same forward contract as the kernel" claim covers the return shape
    too. ``torch.autograd.Function.apply`` flattens a ``NamedTuple`` back to a plain
    tuple, so the wrapper re-wraps what ``apply`` hands back.

    Attributes:
        idx (torch.Tensor): ``[q_head_num, total_q, slot_num]`` int32 block ids,
            **descending** with the query's own block at slot 0, **sequence-local**.
            Unfilled slots are ``-1`` and always form a suffix.
        val (torch.Tensor): ``[q_head_num, total_q, slot_num]`` in ``val_dtype``, the
            score each slot was selected with. ``pad_value`` on empty slots,
            ``forced_value`` on forced ones. Differentiable out of the autograd entry
            point; a plain tensor out of the kernel.
        argmax_pos (Optional[torch.Tensor]): ``[q_head_num, total_q, slot_num]`` uint8,
            the intra-block offset of the key that attained each slot's ``max`` -- the
            gradient's carrier. ``None`` unless the carrier was requested, which is what
            keeps inference from paying for it.
    """

    idx: torch.Tensor
    val: torch.Tensor
    argmax_pos: Optional[torch.Tensor]

# Imported, not copied: these carry the measurements that chose them (a 15-config
# kTileQ grid, the tf32x3 PTX study). Duplicating the numbers here would let the two
# files drift apart silently.
# Tile defaults are module-level so callers can inspect the launch configuration.

# `kTileQ`, from a 15-config grid (S={8k,16k,32k} x topk={8..128} x
# kTileQ={16,32,64,128}, each A/B in one process). 64 wins 12/15 and is within 1.04x on the
# rest; the curve is strongly unimodal (16 and 32 are 2-3x slower everywhere, 128
# turns back up), so a flat default is the measured answer, not an un-tuned one.
#
# ⚠️ Two theories about this knob were measured **false** -- do not re-propose:
#  * "the packed Q tile's register pressure is the constraint" -- spill went
#    1,051,648 -> 0 sectors while time got slightly *worse*.
#  * "the best kTileQ depends on the GQA ratio" -- it did, but only while the GQA
#    group was packed into the GEMM's M dimension. The kernel is per-query-head
#    now, so the M extent is just kTileQ and the ratio does not enter.
_K_TILE_Q_DEFAULT = 64


# Bits of the packed top-k key reserved for the intra-block argmax position, when
# `return_argmax=True`. 8 covers `block_size <= 256` -- every value these kernels
# support -- and leaves the block-id field 24 bits (16.7M blocks, S up to 2.1e9).
#
# 🔴 **`pos` sits BELOW `blk` on purpose and must stay there.** The key orders by
# (score desc, blk asc); `pos` is an inert payload that never decides a comparison,
# because a candidate set holds each block id at most once, so two keys that reach
# `pos` would have to share a `blk`. Verified exhaustively (228,528 ordered pairs,
# 0 order flips) before this was introduced. Moving `pos` above `blk`, or widening it
# until `blk` no longer fits, breaks the documented tie-break -- which
# `test_ties_are_broken_toward_the_smaller_block_id` pins.
_POS_BITS = 8


_BLOCK_ARGMAX_DTYPE = torch.uint8

# 🔴 The carrier's **storage** width must be able to hold every value the packing can
# produce. These are two independent decisions -- `_POS_BITS` is how many key bits are
# stolen from `blk`, `_BLOCK_ARGMAX_DTYPE` is what the output tensor is made of -- and
# they happen to coincide at 8 today. Asserted rather than assumed, because a
# `_POS_BITS` raise that outgrows the dtype would truncate positions **silently**.
assert _POS_BITS <= torch.iinfo(_BLOCK_ARGMAX_DTYPE).bits, (
    f"_POS_BITS={_POS_BITS} does not fit in {_BLOCK_ARGMAX_DTYPE} "
    f"({torch.iinfo(_BLOCK_ARGMAX_DTYPE).bits} bits)")


def block_argmax_bits() -> int:
    """How many **key** bits the packing reserves for the intra-block argmax position.

    🔴 The single source of truth for ``POS_BITS``: the forward passes it to
    ``pack_score_blk`` / ``finalize_by_block_id``, and the block-id capacity guard
    derives its limit from it. ⚠️ **Not the same question as**
    :func:`block_argmax_dtype`, which is about *storage*: one could store ``uint8``
    while reserving only 7 key bits. The module-level assert above pins the one
    relationship that must hold between them.
    """
    return _POS_BITS


def block_argmax_dtype(block_size: int) -> torch.dtype:
    """The dtype holding an **intra-block** key position, chosen from ``block_size``.

    ``uint8`` covers ``block_size <= 256`` -- every value these kernels support (64 /
    96 / 128 / 256) -- at a quarter of int32. Larger blocks are **rejected**, not
    silently wrapped: a wrapped position sends the gradient to the wrong key and
    raises nothing.

    🔴 **Both the forward and the backward must obtain the dtype from here** -- and so
    must the PyTorch reference, which is why ``focus.reference.msa`` re-exports *this*
    function rather than defining its own. It once had a second copy that had drifted
    (no ``isinstance`` guard), so the reference accepted ``block_size=128.0`` and
    ``True`` where the kernel rejected them -- the exact "hard-coded in one place and
    not the other" failure this docstring warns about, realized in the validator itself.

    ⚠️ This answers *storage*, not *packing*; for the key-bit count use
    :func:`block_argmax_bits`.
    """
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size <= 0:
        raise ValueError(f"block_size must be a positive int; got {block_size!r}")
    if block_size > 256:
        raise ValueError(
            f"block_size={block_size} > 256: an intra-block key position does not fit "
            f"in uint8, and the argmax carrier is deliberately uint8 (1/4 of int32, "
            f"and it covers every block_size these kernels support). Widening it is a "
            f"real change -- switch the dtype here, raise `_POS_BITS`, and re-check "
            f"the block-id capacity guard, together.")
    return _BLOCK_ARGMAX_DTYPE


def _max_block_id_capacity(pos_bits: int) -> int:
    """Largest block id the packed key can carry, given ``pos_bits`` stolen for ``pos``.

    🔴 **The binding constraint is ``finalize_by_block_id``, not ``pack_score_blk``**,
    and the two differ by 2x. ``pack`` stores ``~blk`` in a ``32 - pos_bits`` field
    (capacity ``2**(32 - pos_bits) - 1``), but the re-sort then builds
    ``((blk + 1) << pos_bits | pos) << 32``, whose high word must stay **below 2**31**
    or the int64 key goes *negative* -- below the ``0`` that ``SENTINEL`` maps to, so
    the entry sinks and the selection is destroyed. Hence ``2**(31 - pos_bits) - 2``.

    ⚠️ Verified on H20 by round-tripping the real Triton primitives
    for the packed representation: at ``pos_bits=8``, block id 8388606
    round-trips and 8388607 comes back corrupted. The guard used to use ``pack``'s
    looser number, leaving a window (8388607..16777214) that it *passed* and that
    silently corrupted the selection. Unreachable at today's lengths (S=131072 /
    block_size=128 needs 1024 blocks) -- but it is exactly the class of bug the guard
    exists to catch.
    """
    return (1 << (31 - pos_bits)) - 2



def _default_k_tile_n(topk: int) -> int:
    """The ``_k_tile_n`` a launch picks for this ``topk``: blocks per merge.

    Must be a power of two, ``>= next_pow2(topk)`` (``tl.topk``) and ``>= 16`` (it
    is also a ``tl.dot`` ``N`` dimension).

    ⚠️ Bigger is monotonically worse: 1.28 -> 4.74 ms going 16 -> 256 at
    S=32768/topk=8, because ``tl.topk`` is ``O(n log^2 n)``, which grows faster
    than the merge count falls. "Raise kTileN for throughput" is a natural, wrong
    instinct. This lands on the measured optimum at topk=8 (16) and topk=32 (32).
    """
    return max(triton.next_power_of_2(topk), 16)


# `tl.dot` precision for **fp32** operands, from the emitted PTX on H20
# (PTX inspection):
#
#   ieee    -> 0 tensor-core instrs, 8192 `fma.rn.f32`   rel err 3.1e-07
#   tf32    -> 16 `wgmma.mma_async...f32.tf32`           rel err 8.5e-04
#   tf32x3  -> 48 `wgmma` + 128 `add.f32`                rel err 3.1e-07
#
# ⚠️ So `"ieee"` gives up the tensor cores entirely -- 15-16x slower for the whole
# kernel. `"tf32x3"` splits each fp32 into three TF32 pieces, reaching ieee's
# accuracy *on* the tensor cores, so it is the fp32 default; `"ieee"` stays
# selectable as the reference path.
#
# ⚠️ For bf16/fp16 the flag is **inert** (identical PTX, both emitting
# `wgmma...f32.bf16`) since those use the tensor cores natively. That is why the
# knob is private: it reads as a meaningful choice in the common case and is not.
_PRECISION_FP32_DEFAULT = "tf32x3"
_PRECISION_HALF_DEFAULT = "tf32"
_PRECISIONS = ("ieee", "tf32", "tf32x3")


@triton.jit
def _msa_score_topk_varlen_kernel(
    mQ,             # [total_q, H, D]
    mK,             # [total_k, Hkv, D]
    mIdx,           # [H, total_q, slot_num] int32
    mVal,           # [H, total_q, slot_num] fp32/bf16/fp16
    mPos,           # [H, total_q, slot_num] uint8, or None when POS_BITS == 0
    mCuSeqLensQ,    # [seq_num + 1] int32
    mCuSeqLensK,    # [seq_num + 1] int32
    sm_scale,
    stride_q_t, stride_q_h, stride_q_d,
    stride_k_t, stride_k_h, stride_k_d,
    stride_o_h, stride_o_t, stride_o_j,
    stride_p_h, stride_p_t, stride_p_j,
    # Constexpr spelling convention, as in the batched twin: `kXxx` is a tile size or
    # shape extent, UPPER_SNAKE is an algorithm parameter or mode switch.
    kBlkSize: tl.constexpr,
    kHeadDim: tl.constexpr,
    kTileQ: tl.constexpr,
    kTileK: tl.constexpr,     # keys per dot; must divide kBlkSize
    kTileN: tl.constexpr,     # blocks scored per merge; pow2, >= TOPK_PAD
    # Strides also affect Triton alignment specialization and compilation caching.
    TOPK,
    TOPK_PAD: tl.constexpr,   # next_pow2(TOPK)
    FORCED: tl.constexpr,     # 1 + force_local_blocks
    Q_PER_KV: tl.constexpr,   # H // Hkv; constexpr so the divide is strength-reduced
    PAD_VAL: tl.constexpr,    # value stored on empty (idx == -1) slots
    FORCED_VAL: tl.constexpr,  # value stored on forced slots
    PRECISION: tl.constexpr,  # tl.dot input_precision
    # Bits of the packed key reserved for the intra-block argmax position. 0 disables
    # the whole carrier (inference), so `mPos` is then never written -- and the host
    # passes `None` for it, which only works *because* the store below is compiled out.
    POS_BITS: tl.constexpr,
):
    q_tile_idx, q_head_idx, seq_idx = (
        tl.program_id(0), tl.program_id(1), tl.program_id(2))

    bos_q = tl.load(mCuSeqLensQ + seq_idx).to(tl.int32)
    eos_q = tl.load(mCuSeqLensQ + seq_idx + 1).to(tl.int32)
    bos_k = tl.load(mCuSeqLensK + seq_idx).to(tl.int32)
    eos_k = tl.load(mCuSeqLensK + seq_idx + 1).to(tl.int32)
    seqlen_q = eos_q - bos_q
    seqlen_k = eos_k - bos_k

    bot_q = q_tile_idx * kTileQ
    # The grid is sized by max_seqlen_q, so shorter sequences retire their extra tiles
    # here. This also covers an EMPTY sequence (seqlen_q == 0), whose rows do not
    # exist and must be left at the buffer's `(-1, pad_value)` initialization.
    if bot_q >= seqlen_q:
        return

    kv_head_idx = q_head_idx // Q_PER_KV

    # Align the query suffix with its full KV prefix using seqlen_k - seqlen_q.
    q_offset = seqlen_k - seqlen_q

    offs_m = bot_q + tl.arange(0, kTileQ)       # sequence-local query rows
    mask_m = offs_m < seqlen_q
    offs_d = tl.arange(0, kHeadDim)
    slot_n = tl.arange(0, kTileN)               # one slot per candidate block

    # Blocks this sequence actually owns. Derived, not passed in -- see the module
    # docstring on why there is no cu_seqlens_kb.
    kv_block_num = (seqlen_k + kBlkSize - 1) // kBlkSize

    # ⚠️ floor_div, not `//`: with seqlen_k < seqlen_q (or a negative decode offset)
    # the dividend goes negative and Triton's `//` truncates toward zero, which would
    # put a **non-causal** block in slot 0 -- contractually the diagonal block and
    # dynamic PE's ordinal 0. Costs nothing: one arithmetic shift, outside the j0 loop.
    self_blk = floor_div(offs_m + q_offset, kBlkSize)       # [kTileQ]

    # Keep this path consistent with the variable-length MSA contract.
    anchor = tl.minimum(self_blk, kv_block_num - 1)
    cand_hi = anchor - FORCED                              # inclusive; may be < 0

    # Tile-wide candidate bound: the last row of the tile sees the most.
    last_q = tl.minimum(bot_q + kTileQ - 1, seqlen_q - 1)
    j_max = tl.minimum(floor_div(last_q + q_offset, kBlkSize) - FORCED,
                       kv_block_num - 1)                   # inclusive

    # int64 for pointer arithmetic only: `total_q * H * D` exceeds int32 at long
    # context (the batched twin measured an illegal access at B=140/S=4096/H=32/D=128),
    # and `bos_q` is already a global row offset. Arithmetic above stays int32.
    bos_q_i64 = bos_q.to(tl.int64)
    bos_k_i64 = bos_k.to(tl.int64)

    # Load the Q tile ONCE, outside both loops -- re-loading it inside measured
    # 1.45x slower in the batched twin (12.90 vs 8.96 ms at S=16384).
    q_val = tl.load(
        mQ + (bos_q_i64 + offs_m[:, None]) * stride_q_t
        + q_head_idx.to(tl.int64) * stride_q_h + offs_d[None, :] * stride_q_d,
        mask=mask_m[:, None], other=0.0,
    )

    k_base = mK + bos_k_i64 * stride_k_t + kv_head_idx.to(tl.int64) * stride_k_h

    run = init_running_topk(kTileQ, TOPK_PAD)

    for j0 in range(0, j_max + 1, kTileN):     # kTileN blocks per merge
        scores = tl.full((kTileQ, kTileN), float("-inf"), tl.float32)
        # ⚠️ int32, and narrowing it saves **nothing** -- measured, do not re-propose.
        # H20 measurement, production tile configuration:
        # int32 194 regs / 0 spills, uint16 **194** / 0, int8 193 / 0. Two reasons it
        # cannot help: `pack_score_blk` immediately does `pos.to(tl.int64)`, so the
        # narrow value is widened before use, and PTX has no sub-32-bit register file --
        # a `.u16` occupies a full 32-bit register anyway. Keeping int32 also keeps
        # `t0 + tl.argmax(...)` free of a truncation on the *gradient* path, which is
        # the silent-wrong-key failure `block_argmax_dtype` exists to prevent.
        positions = tl.zeros((kTileQ, kTileN), tl.int32)

        for jj in tl.static_range(kTileN):
            blk = j0 + jj
            col = tl.full((kTileQ,), float("-inf"), tl.float32)
            # Intra-block argmax, tracked in lockstep with `col`. This is what makes
            # the indexer differentiable: `col` is a max, so its subgradient goes to
            # exactly one key. ⚠️ Computed here rather than in a second pass -- a
            # recompute pass measured 1.93 ms against the forward's own 1.49 ms.
            col_pos = tl.zeros((kTileQ,), tl.int32)
            # Candidates are fully visible (forced blocks are skipped, so every
            # candidate is <= self_blk - FORCED), hence no intra-block causal mask --
            # just the tile-level guard, which the compiler hoists.
            if blk <= j_max:
                for t0 in range(0, kBlkSize, kTileK):
                    offs_n = blk * kBlkSize + t0 + tl.arange(0, kTileK)
                    mask_n = offs_n < seqlen_k          # sequence-local bound
                    k_val = tl.load(
                        k_base + offs_n[:, None] * stride_k_t
                        + offs_d[None, :] * stride_k_d,
                        mask=mask_n[:, None], other=0.0,
                    )
                    # ⚠️ PRECISION is inert for fp16/bf16 (they use the tensor cores
                    # natively); it only matters for fp32. See _PRECISION_FP32_DEFAULT.
                    logits = tl.dot(q_val, tl.trans(k_val),
                                    input_precision=PRECISION) * sm_scale
                    logits = tl.where(mask_n[None, :], logits, float("-inf"))
                    # MSA's block score: max over the block's keys, accumulated across
                    # the kTileK sub-tiles making up one block.
                    sub = tl.max(logits, axis=1)                   # [kTileQ]
                    sub_pos = t0 + tl.argmax(logits, axis=1).to(tl.int32)
                    take = sub > col
                    col = tl.where(take, sub, col)
                    col_pos = tl.where(take, sub_pos, col_pos)
            scores = tl.where(slot_n[None, :] == jj, col[:, None], scores)
            positions = tl.where(slot_n[None, :] == jj, col_pos[:, None], positions)

        blk_id = j0 + slot_n
        ok = (blk_id[None, :] <= cand_hi[:, None]) & mask_m[:, None]
        run = merge_topk(
            run,
            tl.where(ok, pack_score_blk(scores, blk_id[None, :], positions,
                                        POS_BITS=POS_BITS), SENTINEL),
            TOPK_PAD)

    val, idx, pos = finalize_by_block_id(run, TOPK, TOPK_PAD, PAD_VAL,
                                         POS_BITS=POS_BITS)

    # Output is [H, total_q, slot_num] -- head-major, matching build_q2k and the
    # sparse q2k the CuTe kernels consume.
    out_off = (q_head_idx.to(tl.int64) * stride_o_h
               + (bos_q_i64 + offs_m.to(tl.int64)) * stride_o_t)
    out_base = mIdx + out_off
    val_base = mVal + out_off
    val_dtype = mVal.dtype.element_ty

    # Forced prefix: the anchor block, then the FORCED-1 preceding ones. A row whose
    # block does not exist (fb < 0) is *empty*, so it takes PAD_VAL -- not FORCED_VAL,
    # which would claim a block that was never selected.
    #
    # In the forced prefix, valid blocks are filled as it is (block_id, FORCED_VAL),
    # invalid ones (<=0) are filled as (-1, PAD_VAL), mapped from SENTINEL.
    for m in tl.static_range(FORCED): 
        fb = anchor - m
        real = fb >= 0
        tl.store(out_base + m * stride_o_j,
                 tl.where(real, fb, -1).to(tl.int32), mask=mask_m)
        tl.store(val_base + m * stride_o_j,
                 tl.where(real, FORCED_VAL, PAD_VAL).to(val_dtype), mask=mask_m)

    # Score-selected tail.
    # In the tail, if the off-band block count is < TOPK, 
    # the remaining slots are filled with (-1, PAD_VAL). re-mapped from SENTINEL.
    kp = tl.arange(0, TOPK_PAD)
    keep = (kp[None, :] < TOPK) & mask_m[:, None]
    off = (FORCED + kp[None, :]) * stride_o_j
    tl.store(out_base[:, None] + off, idx, mask=keep)
    tl.store(val_base[:, None] + off, val.to(val_dtype), mask=keep)
    if POS_BITS > 0:
        # Only the score-selected tail has a meaningful argmax; the forced prefix
        # carries FORCED_VAL rather than a score, so it has no gradient path and its
        # position is left at the buffer's initial 0.
        pos_base = mPos + (q_head_idx.to(tl.int64) * stride_p_h
                           + (bos_q_i64 + offs_m.to(tl.int64)) * stride_p_t)
        tl.store(pos_base[:, None] + (FORCED + kp[None, :]) * stride_p_j,
                 pos.to(tl.uint8), mask=keep)


def msa_block_scores_topk_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    topk: int = 16,
    block_size: int = 128,
    force_local_blocks: int = 0,
    sm_scale: float = None,
    pad_value: float = float("-inf"),
    forced_value: float = float("-inf"),
    val_dtype: torch.dtype = torch.float32,
    return_argmax: bool = False,
    max_seqlen_k: int = None,
    *,
    _k_tile_q: int = None,
    _k_tile_k: int = 64,
    _k_tile_n: int = None,
    _input_precision: str = None,
):
    """Fused MSA block scoring + top-k over a varlen batch (forward only).

    Selection is **per query head**: head ``h`` scores against KV head
    ``h // (H // Hkv)``. Semantics, budget and output contract are identical to the
    batched ``fused_batch_matmul_blkreduce_topk.msa_block_scores_topk``;
    see that docstring for the parts not specific to varlen (topk's cost cliff at 64,
    the ``pad_value`` / ``forced_value`` / ``val_dtype`` rationale, the private tuning
    knobs).

    Args:
        q: ``[total_q, H, D]``; ``D`` a power of two.
        k: ``[total_k, Hkv, D]``; ``H % Hkv == 0``.
        cu_seqlens_q: ``[seq_num + 1]`` int32, cumulative query lengths.
        cu_seqlens_k: ``[seq_num + 1]`` int32, cumulative key lengths. Q and K lengths
            are independent per sequence, and causal alignment is bottom-right, so the
            first query of a sequence sits at position ``seqlen_k - seqlen_q``.

            ⚠️ **Decode needs no extra argument**: ``seqlen_q=1`` against a
            ``seqlen_k``-long cache puts the query at ``seqlen_k - 1``, which the same
            identity yields. (The offset follows from the query and key lengths.)
        max_seqlen_q: the largest ``seqlen_q`` in the batch; sizes the grid.
        topk: blocks picked **by score**, on top of the forced ones.
        block_size: MSA KV block size.
        force_local_blocks: blocks immediately preceding the query's own block to
            force, **on top of** the query's own block, which is always forced and is
            not counted here. So ``slot_num = 1 + force_local_blocks + topk`` and the
            default 0 forces exactly one block: the query's own.

            ⚠️ **This is off by one from upstream MSA's ``force_end_blocks``**, whose
            count *includes* the nearest block (``nvp-N..nvp-1``,
            ``reference/MSA/python/fmha_sm100/api.py:1214``). Our ``0`` is upstream's
            ``1``; our ``1`` would be upstream's ``2``. The names differ deliberately
            because the self block is not optional here.

            🔴 **The self block is unconditional because dynamic PE requires it** at
            ``q2k`` slot 0 -- otherwise every position shifts *silently*
            (``check_diagonal_selected_q2k`` enforces it). That also matches the paper's
            "always retaining the most recent block to ensure training stability": under
            causality the most recent block *is* the query's own.
        sm_scale: defaults to ``D ** -0.5``.
        pad_value: ``val`` on empty slots (``idx == -1``). Default ``-inf``.
        forced_value: ``val`` on forced slots. Default ``-inf``.
        val_dtype: dtype of ``val``: fp32 (default), bf16 or fp16.
        max_seqlen_k: the largest ``seqlen_k`` in the batch. **Optional and used only by
            the ``return_argmax`` capacity guard** -- it does not size the grid or reach
            the kernel, so omitting it changes no result. When omitted the guard falls
            back to ``k.shape[0]``, which is a valid but looser bound.

            ⚠️ It is *not* derived from ``cu_seqlens_k[-1]``: that read is a
            device->host sync (13.3 us/call).
            Optional-with-``total_k``-fallback is also what FA4 does
            (``flash_attn/cute/interface.py:2010``), so the signature matches upstream.

    Returns:
        :class:`BlockIndexerOutput` -- ``(idx, val, argmax_pos)``, always three fields.
        ``idx`` and ``val`` are ``[H, total_q, 1 + force_local_blocks + topk]``; ``idx``
        is int32, **block-id descending**, with the query's own block at slot 0, and the
        ids are **sequence-local**. ``val`` has dtype ``val_dtype``. Unfilled slots are
        ``(-1, pad_value)`` and always form a suffix. ``argmax_pos`` is the uint8
        carrier, or ``None`` unless ``return_argmax``.
    """
    if q.dim() != 3 or k.dim() != 3:
        raise ValueError(
            f"varlen q/k must be [total, H, D]; got {tuple(q.shape)} and "
            f"{tuple(k.shape)}"
        )
    total_q, q_head_num, head_dim = q.shape
    total_k, kv_head_num, head_dim_k = k.shape

    # Resolve every default first, then validate -- so a validation message never
    # refers to a `None` and the tile knobs are all decided in one place.
    kTileQ = _K_TILE_Q_DEFAULT if _k_tile_q is None else _k_tile_q
    kTileK = _k_tile_k
    kTileN = _default_k_tile_n(topk) if _k_tile_n is None else _k_tile_n
    if sm_scale is None:
        sm_scale = head_dim ** -0.5
    if _input_precision is None:
        _input_precision = (_PRECISION_FP32_DEFAULT if q.dtype == torch.float32
                            else _PRECISION_HALF_DEFAULT)

    if head_dim_k != head_dim:
        raise ValueError(
            f"q and k must agree on head_dim; got {head_dim} and {head_dim_k}")
    if q_head_num % kv_head_num != 0:
        raise ValueError(
            f"q_head_num ({q_head_num}) must be divisible by kv_head_num "
            f"({kv_head_num})")
    if cu_seqlens_q.dim() != 1 or cu_seqlens_k.dim() != 1:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be 1-D")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError(
            f"cu_seqlens_q and cu_seqlens_k must have the same length; got "
            f"{cu_seqlens_q.numel()} and {cu_seqlens_k.numel()}")
    if cu_seqlens_q.numel() < 2:
        raise ValueError("cu_seqlens must have at least 2 entries (one sequence)")
    if not is_power_of_two(head_dim):
        # tl.arange over the head dim needs a power-of-2 extent; without this the
        # failure surfaces as an opaque Triton compile error.
        raise ValueError(f"head_dim must be a power of two; got {head_dim}")
    if block_size % kTileK != 0:
        raise ValueError(
            f"kTileK ({kTileK}) must divide block_size ({block_size}) so that a KV "
            "tile never straddles two scored blocks")
    if not is_power_of_two(kTileK):
        # `tl.arange(0, kTileK)` needs a power-of-two extent, and this is reachable
        # from a *legitimate* use of the knob -- `block_size=96, kTileK=48` passes the
        # divisibility rule above but fails to compile.
        raise ValueError(f"kTileK must be a power of two; got {kTileK}")
    if not is_power_of_two(kTileQ):
        raise ValueError(f"kTileQ must be a power of two; got {kTileQ}")
    if force_local_blocks < 0:
        raise ValueError(f"force_local_blocks must be >= 0; got {force_local_blocks}")
    if max_seqlen_q < 0:
        raise ValueError(f"max_seqlen_q must be >= 0; got {max_seqlen_q}")
    if max_seqlen_k is not None and max_seqlen_k < 0:
        raise ValueError(f"max_seqlen_k must be >= 0 when given; got {max_seqlen_k}")
    if max_seqlen_k is not None and max_seqlen_k > total_k:
        # A guard fed a bound larger than the tensor it guards is a caller bug, and it
        # would make the guard *less* conservative than the free fallback.
        raise ValueError(
            f"max_seqlen_k ({max_seqlen_k}) exceeds total_k ({total_k}); a single "
            f"sequence cannot be longer than the whole packed batch")
    if _input_precision not in _PRECISIONS:
        raise ValueError(
            f"_input_precision must be one of {_PRECISIONS}; "
            f"got {_input_precision!r}")
    if val_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(
            f"val_dtype must be float32, bfloat16 or float16; got {val_dtype}")
    # A sentinel not representable in val_dtype would be stored as a different number
    # (or inf), so the caller's comparison against it would silently never match.
    for name, v in (("pad_value", pad_value), ("forced_value", forced_value)):
        if math.isfinite(v) and torch.tensor(v, dtype=val_dtype).item() != v:
            raise ValueError(
                f"{name}={v!r} is not representable in {val_dtype}; it would be "
                "stored as a different number and never compare equal")
    topk_pad = check_topk_shape(topk, kTileN)

    seq_num = cu_seqlens_q.numel() - 1
    cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int32, device=q.device)
    cu_seqlens_k = cu_seqlens_k.to(dtype=torch.int32, device=q.device)

    forced = 1 + force_local_blocks
    slot_num = forced + topk

    # ⚠️ Initialized, not torch.empty. Only rows below `cu_seqlens_q[-1]` are written,
    # so a pre-padded / reused `q` buffer (total_q > cu_seqlens_q[-1]) or an empty
    # sequence would otherwise keep allocator garbage -- measured in the batched twin
    # as block id 12345, which a consumer gathering `k[idx]` turns into an
    # out-of-bounds read rather than a benign -1.
    # --- argmax carrier: capacity guards ------------------------------------------
    # ⚠️ These are hard correctness bounds, not tuning. The packed key is
    #     [ score : 32 ][ ~blk : 32 - POS_BITS ][ pos : POS_BITS ]
    # so stealing bits for `pos` shrinks what `blk` can represent. Both directions are
    # checked, and both would otherwise fail **silently**: an overflowing `pos` sends
    # the gradient to the wrong key, and an overflowing `blk` corrupts the selection
    # itself.
    pos_bits = 0
    if return_argmax:
        block_argmax_dtype(block_size)          # uint8 carrier: block_size <= 256;
        pos_bits = block_argmax_bits()          # ...and the matching key-bit count
        if block_size > (1 << pos_bits):
            raise ValueError(
                f"return_argmax=True needs an intra-block position to fit in {pos_bits} "
                f"bits, but block_size={block_size} > {1 << pos_bits}. Raising _POS_BITS "
                f"would shrink the block-id field correspondingly -- change both together "
                f"and re-check this guard.")
        # ⚠️ Bounded from **host-side** values only -- deliberately not
        # `int(cu_seqlens_k[-1])`. Reading the last element forces a device->host sync,
        # measured at **13.3 us per call**, on a function every layer of every training
        # step calls. `max_seqlen_k` (when given) and `k.shape[0]` are both free.
        #
        # 🔴 The axis is **K**, not Q. Block ids count KV blocks, so bounding them by
        # `max_seqlen_q` was wrong in the *unsafe* direction: decode (`seqlen_q=1`
        # against a 100k-token cache) gave `ceildiv(1, 128) = 1`, off by ~800x. It is
        # also why there is no `seq_num *` factor -- ids are **sequence-local**, so the
        # largest one is set by the longest *single* sequence, not by the batch total.
        blk_cap = _max_block_id_capacity(pos_bits)
        if max_seqlen_k is not None:
            kv_block_num_ub = ceildiv(max(max_seqlen_k, 1), block_size)
            bound_src = f"ceildiv(max_seqlen_k={max_seqlen_k}, {block_size})"
        else:
            # `total_k >= max_seqlen_k` always, so this is conservative -- looser for a
            # multi-sequence batch, which is all a capacity guard needs.
            kv_block_num_ub = ceildiv(max(total_k, 1), block_size)
            bound_src = (f"ceildiv(total_k={total_k}, {block_size}); pass max_seqlen_k "
                         f"for a tighter bound")
        if kv_block_num_ub > blk_cap:
            raise ValueError(
                f"return_argmax=True reserves {pos_bits} low bits for the argmax "
                f"position, leaving room for {blk_cap} KV blocks, but this batch can "
                f"reach {kv_block_num_ub} ({bound_src}). The selection would be "
                f"silently corrupted. Use return_argmax=False, or a larger block_size.")

    idx = torch.full((q_head_num, total_q, slot_num), -1,
                     device=q.device, dtype=torch.int32)
    val = torch.full((q_head_num, total_q, slot_num), pad_value,
                     device=q.device, dtype=val_dtype)
    # The argmax carrier, only when asked for -- see `return_argmax`'s docstring for the
    # measured reason it is opt-in. Zero-filled so the forced prefix (which the kernel
    # never writes) reads as 0 rather than garbage.
    #
    # `None` goes straight to the kernel on the inference path -- no dummy buffer. Triton
    # accepts a `None` pointer argument, and `POS_BITS=0` compiles the only `tl.store`
    # that dereferences `mPos` away, so nothing can touch it. That is checked by
    # construction rather than by convention: with the store live, `None` is a
    # **compile-time** `AttributeError("'NoneType' object has no attribute 'type'")`, not
    # a null dereference at runtime. Measured bitwise-identical to the dummy-view version
    # it replaced, at 1.007x (noise) on the inference path.
    #
    # The strides still need real integers -- they are plain scalars, not pointers -- so
    # they fall back to zeros that the compiled-away store never uses.
    pos = (torch.zeros((q_head_num, total_q, slot_num), device=q.device,
                       dtype=block_argmax_dtype(block_size))
           if return_argmax else None)
    pos_strides = pos.stride() if return_argmax else (0, 0, 0)
    if total_q == 0 or max_seqlen_q == 0:
        return BlockIndexerOutput(idx, val, pos)

    _msa_score_topk_varlen_kernel[
        (triton.cdiv(max_seqlen_q, kTileQ), q_head_num, seq_num)
    ](
        q, k, idx, val, pos,
        cu_seqlens_q, cu_seqlens_k,
        sm_scale,
        *q.stride(),
        *k.stride(),
        *idx.stride(),
        *pos_strides,
        kBlkSize=block_size,
        kHeadDim=head_dim,
        kTileQ=kTileQ,
        kTileK=kTileK,
        kTileN=kTileN,
        TOPK=topk,
        TOPK_PAD=topk_pad,
        FORCED=forced,
        Q_PER_KV=q_head_num // kv_head_num,
        PAD_VAL=pad_value,
        FORCED_VAL=forced_value,
        PRECISION=_input_precision,
        POS_BITS=(pos_bits if return_argmax else 0),
        # ⚠️ Kept at 1, and not because of the DEV_NOTE.md miscompile -- see the
        # batched twin for the measurement (median 0.974x but regressing in 6/36
        # configs; `long_scoreboard` is only 4.55%, so there is almost no memory
        # latency for pipelining to hide).
        num_stages=1,
    )
    return BlockIndexerOutput(idx, val, pos)

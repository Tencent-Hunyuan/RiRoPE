"""Block-indexer backward: the ``dq`` / ``dk`` kernel and its host wrapper.

⚠️ **The autograd wiring is not here** -- it lives in
:mod:`.block_indexer_interface` (``msa_block_indexer``), mirroring how
:mod:`.blocksparse_attn_bwd` and :mod:`.blocksparse_attn_interface` are split. This
module is the kernel layer: it takes an explicit ``dval`` and ``argmax_pos`` and
returns gradients, with no opinion about when the carrier should be built.

The forward (:mod:`.block_indexer_fwd`) returns ``(idx, val, argmax_pos)`` where

    val[h, i, s] = sm_scale * max_{j in block idx[h,i,s], j visible} q[i,h] . k[j,hk]

Making the indexer **trainable** needs two things. The first comes from the forward, the
second is here:

1. the **argmax carrier** -- for each selected slot, *which* key inside that block
   attained the max. ``max`` has a one-hot subgradient, so this is the whole content of
   the chain rule. ⚠️ It is produced by the forward
   (``return_argmax=True``), riding in the packed top-k key -- **not** by this module;
   the second pass that used to compute it has been deleted (see below).
2. ``msa_block_indexer_bwd`` -- given ``dval``, scatter that subgradient::

       dq[i,h]   += sm_scale * sum_s dval[h,i,s] * k[j*,hk]
       dk[j*,hk] += sm_scale * dval[h,i,s] * q[i,h]      (atomic: many (i,s) hit one j*)

🔴 **``idx`` is not differentiable** and never will be -- it is a discrete top-k result.
Only ``val`` carries gradient, exactly as in the fused block-selection operation. A caller
wanting "gradient through the selection" is asking for something top-k does not have.
(The ``mark_non_differentiable`` that enforces this is in
:mod:`.block_indexer_interface`.)

⚠️ **Forced and empty slots contribute nothing.** The forward writes ``forced_value`` /
``pad_value`` into those slots instead of a score, so there is no gradient path through
them; whatever the caller puts in ``dval`` there is ignored. This is checked by
``idx >= 0`` plus the forced-prefix skip, not assumed.

⚠️ **``q`` and ``k`` here need not be the attention's ``q`` / ``k``.** MSA's indexer is
meant to be a cheap proxy with its own projections (design doc 1792: our exact scorer
happens to share q/k, but "that is an accident of the current implementation, not a
contract"). Nothing in this module cares -- it differentiates whatever two tensors it
was given, and autograd returns the gradient to whichever projection produced them.

**How the argmax is obtained: it rides in the packed top-k key.** The forward's key is
``[score : 32][~blk : 24][pos : 8]`` -- ``pack_score_blk``'s low bits, which were
previously spare (a block id needs ~11 bits at S=131072, not 32). So the argmax falls out
of the *same scan* that computed the max, with no extra pass over q/k.

🔴 **``pos`` sits below ``blk`` and must stay there.** The key orders by
(score desc, blk asc); ``pos`` never decides a comparison because a candidate set holds
each block id at most once, so two keys reaching ``pos`` would have to share a ``blk``.
Verified exhaustively -- 228,528 ordered pairs across tied and untied scores, **0 order
flips** -- before the field was introduced.

⚠️ **An earlier version of this module recomputed the argmax in a second pass** and this
docstring described it as if the forward produced it. Measured, that pass cost
**2.07-2.36x** of the forward (it re-read q/k and redid the dot); the fused carrier costs
**1.08-1.45x**, i.e. a 1.6-2.4x saving. That standalone pass has since been **deleted** --
once the forward produces the carrier, a second kernel computing the same thing is dead
weight. The cross-check it used to provide now comes from ``msa_block_argmax_ref``
(pure PyTorch, in ``focus/reference/msa/block_scoring.py``), which is a stronger oracle
anyway: it shares no code with any kernel.

⚠️ **Two optimisations of the carrier were measured and rejected** -- do not re-propose
without reading the numbers:

* **one packed reduction** instead of ``tl.max`` + ``tl.argmax`` (pack ``(score, lane)``
  into an int64 and take a single max): *correct*, but slower in absolute terms at every
  length, and it slowed the **inference** path 26% because ``mono_f32(logits)`` is
  evaluated even when ``POS_BITS == 0``. ⚠️ Its *ratio* looked better (1.03x vs 1.11x)
  purely because the denominator got worse -- a misleading ratio when
  ``producer_threads=64``.
* **``kTileK=128``** (one reduction round per block instead of two): 1.45x/1.12x/1.09x
  against 1.43x/1.11x/1.08x, and the baseline regressed 2.5% too. The cost does not
  live in the *number* of reductions -- the total element count is unchanged -- so
  halving the rounds buys nothing while widening ``logits`` costs registers.

**Storing the position rather than recomputing it** is also the better trade on memory,
measured (H=32, D=128, block_size=128, topk=16 -> slot_num=18):

============  ==========================  ================================
S             argmax carrier (uint8)      recompute cost, vs fwd scoring
============  ==========================  ================================
4096          2.2 MB (7.0% of ``q``)      **101.8%** -- a second full pass
16384         9.0 MB (7.0%)               28.6%
65536         36.0 MB (7.0%)              7.1%
131072        72.0 MB (7.0%)              3.6%
============  ==========================  ================================

The carrier is a flat **7% of ``q``** at every length and a quarter of the ``val`` the
forward already returns.

⚠️ ``return_argmax`` therefore **defaults to False**: inference pays nothing, training
opts in.
"""
from typing import Optional

import torch
import triton
import triton.language as tl

from .block_indexer_fwd import _K_TILE_Q_DEFAULT, block_argmax_dtype


@triton.jit
def _msa_block_indexer_bwd_kernel(
    # dq [total_q, H, D] in q's dtype (plain store, register accum) ;
    # dk [total_k, Hkv, D] fp32 (atomic_add across colliding rows)
    mDQ, mDK,
    mDVal, mIdx, mPos, mQ, mK,
    mCuQ, mCuK,
    sm_scale,
    stride_dq_t, stride_dq_h, stride_dq_d,
    stride_dk_t, stride_dk_h, stride_dk_d,
    stride_g_h, stride_g_t, stride_g_j,
    stride_i_h, stride_i_t, stride_i_j,
    stride_p_h, stride_p_t, stride_p_j,
    stride_q_t, stride_q_h, stride_q_d,
    stride_k_t, stride_k_h, stride_k_d,
    q_head_per_kv,
    kHeadDim: tl.constexpr,
    kTileQ: tl.constexpr,
    kBlkSize: tl.constexpr,
    SLOT_NUM: tl.constexpr,
    FORCED: tl.constexpr,
):
    """``dq`` and ``dk`` in one pass over the selected slots.

    Pure gather/scatter over ``SLOT_NUM`` rows -- no GEMM, because the argmax already
    collapsed each block to a single key. ``dq`` accumulates in registers (a query row
    belongs to exactly one program); ``dk`` must be **atomic**, since many query rows --
    including rows inside this very tile -- can select the same block and land on the same
    ``j*``.

    ⚠️ That difference is why ``mDQ`` may be a narrow dtype while ``mDK`` is fp32: the
    ``dq`` store rounds the fp32 register accumulator once, which is exactly what a
    separate fp32 buffer plus a cast would have done.
    """
    pid_m, q_head_idx, seq_idx = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    kv_head_idx = q_head_idx // q_head_per_kv

    bos_q = tl.load(mCuQ + seq_idx)
    eos_q = tl.load(mCuQ + seq_idx + 1)
    bos_k = tl.load(mCuK + seq_idx)
    eos_k = tl.load(mCuK + seq_idx + 1)
    seqlen_q = eos_q - bos_q
    seqlen_k = eos_k - bos_k

    bot_q = pid_m * kTileQ
    if bot_q >= seqlen_q:
        return

    offs_m = bot_q + tl.arange(0, kTileQ)
    mask_m = offs_m < seqlen_q
    offs_d = tl.arange(0, kHeadDim)
    bos_q_i64 = bos_q.to(tl.int64)
    bos_k_i64 = bos_k.to(tl.int64)

    row_q = bos_q_i64 + offs_m.to(tl.int64)
    q_val = tl.load(
        mQ + row_q[:, None] * stride_q_t + q_head_idx.to(tl.int64) * stride_q_h
        + offs_d[None, :] * stride_q_d,
        mask=mask_m[:, None], other=0.0,
    ).to(tl.float32)

    idx_base = mIdx + q_head_idx.to(tl.int64) * stride_i_h + row_q * stride_i_t
    pos_base = mPos + q_head_idx.to(tl.int64) * stride_p_h + row_q * stride_p_t
    g_base = mDVal + q_head_idx.to(tl.int64) * stride_g_h + row_q * stride_g_t
    k_base = mK + bos_k_i64 * stride_k_t + kv_head_idx.to(tl.int64) * stride_k_h
    dk_base = mDK + bos_k_i64 * stride_dk_t + kv_head_idx.to(tl.int64) * stride_dk_h

    vis_hi = offs_m + (seqlen_k - seqlen_q)
    dq_acc = tl.zeros((kTileQ, kHeadDim), dtype=tl.float32)

    for sl in tl.static_range(SLOT_NUM):
        blk = tl.load(idx_base + sl * stride_i_j, mask=mask_m, other=-1)
        pos = tl.load(pos_base + sl * stride_p_j, mask=mask_m, other=0).to(tl.int32)
        g = tl.load(g_base + sl * stride_g_j, mask=mask_m, other=0.0).to(tl.float32)
        # Forced / empty slots carry no score in the forward, so no gradient flows.
        row = blk * kBlkSize + pos
        live = (mask_m & (blk >= 0) & (sl >= FORCED)
                                & (row < seqlen_k) & (row <= vis_hi))
        gv = tl.where(live, g, 0.0) * sm_scale

        k_val = tl.load(
            k_base + row.to(tl.int64)[:, None] * stride_k_t + offs_d[None, :] * stride_k_d,
            mask=live[:, None], other=0.0,
        ).to(tl.float32)
        dq_acc += gv[:, None] * k_val

        # Scatter into dk. Rows within this tile can collide, so it must be atomic.
        tl.atomic_add(
            dk_base + row.to(tl.int64)[:, None] * stride_dk_t
            + offs_d[None, :] * stride_dk_d,
            gv[:, None] * q_val,
            mask=live[:, None],
        )

    tl.store(
        mDQ + row_q[:, None] * stride_dq_t + q_head_idx.to(tl.int64) * stride_dq_h
        + offs_d[None, :] * stride_dq_d,
        dq_acc, mask=mask_m[:, None],
    )


def msa_block_indexer_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    idx: torch.Tensor,
    argmax_pos: torch.Tensor,
    dval: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_size: int = 128,
    force_local_blocks: int = 0,
    sm_scale: Optional[float] = None,
    *,
    _k_tile_q: Optional[int] = None,
):
    """``(dq, dk)`` for the block indexer, given ``dval``.

    Args:
        q, k, idx, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, block_size,
        force_local_blocks, sm_scale: as passed to the forward, and they **must**
                        be the same values the forward and the argmax pass saw.
        argmax_pos: ``[H, total_q, slot_num]`` uint8, the forward's carrier
                (``return_argmax=True``).
        dval: ``[H, total_q, slot_num]`` gradient w.r.t. the forward's ``val``. Entries
                        on forced / empty slots are **ignored** (no gradient path exists there).

    Returns:
        ``(dq, dk)`` shaped like ``q`` / ``k``, in their dtypes.

    ⚠️ ``dk`` is accumulated with ``atomic_add`` into an fp32 buffer, so it is **not
    bitwise reproducible** -- many query rows legitimately land on the same key.
    """
    block_argmax_dtype(block_size)      # same validation, same message
    total_q, q_head_num, head_dim = q.shape
    kv_head_num = k.shape[1]
    slot_num = idx.shape[2]
    if argmax_pos.shape != idx.shape:
        raise ValueError(
            f"argmax_pos {tuple(argmax_pos.shape)} must match idx {tuple(idx.shape)}")
    if dval.shape != idx.shape:
        raise ValueError(
            f"dval {tuple(dval.shape)} must match idx {tuple(idx.shape)}")
    if sm_scale is None:
        sm_scale = head_dim ** -0.5
    k_tile_q = _k_tile_q or _K_TILE_Q_DEFAULT

    q, k = q.contiguous(), k.contiguous()
    idx, argmax_pos = idx.contiguous(), argmax_pos.contiguous()
    dval = dval.contiguous()
    # 🔴 `dq` is allocated **directly in q's dtype**, `dk` in fp32, and the asymmetry is
    # structural rather than an oversight: `dq_acc` is accumulated in *registers* and a
    # query row belongs to exactly one program, so the store is a plain `tl.store` --
    # whereas `dk` is scattered with `atomic_add` across many colliding rows and does
    # need an fp32 accumulator.
    # ⚠️ Verified **bitwise identical** to the previous fp32-buffer-then-`.to()` route
    # (varlen 2-seq, 30720 live rows,
    # `torch.equal` True, max diff 0.0) -- expected, since `dq_acc` is fp32 in registers
    # either way, so both paths round the same fp32 value exactly once. Saves the extra
    # buffer and the cast pass: **256 MB -> 128 MB** at S=16384/H=32/D=128, plus 1.1% of
    # the bwd (0.112 ms cast + 0.071 ms alloc out of 15.7 ms). The memory is the point.
    # ⚠️ Still `zeros`, not `empty`: rows the grid retires (`bot_q >= seqlen_q`) and
    # padding rows are never written.
    dq = torch.zeros(q.shape, device=q.device, dtype=q.dtype)
    # fp32 accumulator: atomic_add on bf16 is not natively supported everywhere and
    # would lose precision across the many rows that hit one key.
    dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
    seq_num = cu_seqlens_q.numel() - 1

    _msa_block_indexer_bwd_kernel[
        (triton.cdiv(max_seqlen_q, k_tile_q), q_head_num, seq_num)
    ](
        dq, dk, dval, idx, argmax_pos, q, k,
        cu_seqlens_q, cu_seqlens_k, sm_scale,
        *dq.stride(), *dk.stride(), *dval.stride(), *idx.stride(),
        *argmax_pos.stride(), *q.stride(), *k.stride(),
        q_head_num // kv_head_num,
        kHeadDim=head_dim, kTileQ=k_tile_q, kBlkSize=block_size,
        SLOT_NUM=slot_num, FORCED=1 + force_local_blocks,
        num_stages=1,
    )
    return dq, dk.to(k.dtype)

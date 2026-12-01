"""The trainable block indexer: autograd over the scoring + top-k kernels.

This is the user-facing entry for the *selection* stage, the way
:mod:`.blocksparse_attn_interface` is for attention. It composes:

===========================  ==================================================
pass                         kernel
===========================  ==================================================
forward                      :func:`~.block_indexer_fwd.msa_block_scores_topk_varlen`
backward                     :func:`~.block_indexer_bwd.msa_block_indexer_bwd`
===========================  ==================================================

``val[h, i, s]`` is a ``max`` over the selected block's visible keys, so it **is**
differentiable -- the subgradient reaches exactly one key per slot. That is what makes
MSA's selection stage trainable rather than a fixed preprocessing step.

**Only ``val`` carries gradient.** ``idx`` is a discrete top-k result and is marked
non-differentiable, so backprop through the *selection* raises instead of silently
returning zeros -- the same contract as the fused block-selection operation.

**The indexer's ``q`` / ``k`` need not be attention's.** MSA's design has the indexer
as a cheap proxy with its own projections (design doc 1792: our exact scorer happening to
share q/k is "an accident of the current implementation, not a contract"). Nothing here
assumes otherwise -- it differentiates whatever it is handed, and autograd routes the
gradient to whichever projection produced it.

**Inference costs nothing.** The argmax carrier is requested only when a gradient is
actually needed (``needs_input_grad``, decided per call), and ``POS_BITS`` is a
``tl.constexpr``, so at 0 Triton drops the argmax branch at compile time. Measured at
**1.001-1.003x** of the bare forward, pinned by a mutation-verified test. Passing
``return_argmax=True`` opts *out* of that -- it forces the carrier whether or not a
gradient is wanted, which is what makes it useful for inspection and wrong for a hot
inference path.
"""
from typing import Optional

import torch

from .block_indexer_bwd import msa_block_indexer_bwd
from .block_indexer_fwd import (
    BlockIndexerOutput,
    block_argmax_dtype,
    msa_block_scores_topk_varlen,
)

class MSABlockIndexerFunction(torch.autograd.Function):
    """Autograd over the block indexer: scoring + top-k forward, ``dq``/``dk`` backward.

    Returns a plain ``(idx, val, argmax_pos)`` 3-tuple -- ``apply`` flattens a
    ``NamedTuple``, so :func:`msa_block_indexer` is what re-wraps it into a
    :class:`~.block_indexer_fwd.BlockIndexerOutput`. ``argmax_pos`` is ``None`` when no
    carrier was built, which keeps the arity fixed either way.

    **Only ``val`` is differentiable.** ``idx`` and ``argmax_pos`` are marked
    non-differentiable explicitly, so a caller who tries to backprop through the
    selection gets an error rather than a silently-zero gradient.
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, topk, block_size,
                force_local_blocks, sm_scale, val_dtype, pad_value, forced_value,
                return_argmax, max_seqlen_k):
        if sm_scale is None:
            sm_scale = q.shape[-1] ** -0.5
        # @PERF: 1. The carrier is produced **by the forward itself** (`return_argmax`),
        # not by a second pass. It rides in the low bits of the packed top-k key, so the
        # argmax falls out of the same scan that computed the max. Measured: the fused
        # carrier costs 1.08-1.45x of the forward, against 2.07-2.36x for the separate
        # recompute pass it replaced -- a 1.6-2.4x saving.
        # 2. It is requested only when a gradient is actually wanted, so inference pays
        # neither the time nor the carrier's memory.
        need_bwd = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        return_argmax = need_bwd or return_argmax
        if return_argmax:
            block_argmax_dtype(block_size) # check if block_size is valid
        idx, val, pos = msa_block_scores_topk_varlen(
            q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, topk=topk,
            block_size=block_size, force_local_blocks=force_local_blocks,
            sm_scale=sm_scale, pad_value=pad_value, forced_value=forced_value,
            val_dtype=val_dtype, return_argmax=return_argmax, max_seqlen_k=max_seqlen_k)
        ctx.save_for_backward(q, k, idx, pos, cu_seqlens_q, cu_seqlens_k)
        ctx.cfg = (max_seqlen_q, block_size, force_local_blocks, sm_scale)
        ctx.mark_non_differentiable(idx)
        if pos is not None:
            # The carrier is an intra-block *offset* (uint8), as discrete as `idx`.
            ctx.mark_non_differentiable(pos)
        return idx, val, pos

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_idx, d_val, grad_pos):
        # only d_val, which is differentiable, is read
        del grad_idx, grad_pos
        q, k, idx, pos, cu_q, cu_k = ctx.saved_tensors
        max_seqlen_q, block_size, force_local_blocks, sm_scale = ctx.cfg
        n_in = 14 # number of inputs in the fwd signature
        if pos is None: # once bwd is reached, pos must be not None
            raise RuntimeError(
                "MSABlockIndexerFunction.backward reached without the argmax carrier; "
                "the forward saw no needs_input_grad on q/k")
        dq, dk = msa_block_indexer_bwd(
            q, k, idx, pos, d_val, cu_q, cu_k, max_seqlen_q,
            block_size=block_size, force_local_blocks=force_local_blocks,
            sm_scale=sm_scale)
        return (dq, dk) + (None,) * (n_in - 2)


# The forward's `pad_value` / `forced_value` / `return_argmax` / `max_seqlen_k` are
# forwarded as **keyword-only** arguments. They are diagnostic knobs, not part of the
# training contract, and keeping them past the `*` is what stops them from being passed
# positionally into the block of parameters a caller does mean to tune.
def msa_block_indexer(
    q: torch.Tensor,
    k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    topk: int = 16,
    block_size: int = 128,
    force_local_blocks: int = 0,
    sm_scale: Optional[float] = None,
    val_dtype: torch.dtype = torch.float32,
    *,
    pad_value: float = float("-inf"),
    forced_value: float = float("-inf"),
    return_argmax: bool = False,
    max_seqlen_k: Optional[int] = None,
):
    """**The trainable block indexer**: fused scoring + top-k, with autograd.

    Same forward contract as
    :func:`~.block_indexer_fwd.msa_block_scores_topk_varlen` -- see it for the output
    layout, the budget (``slot_num = 1 + force_local_blocks + topk``) and the tuning
    knobs -- but wired through :class:`MSABlockIndexerFunction`, so ``val`` carries a
    gradient back to ``q`` and ``k``.

    Note that:
    1. Only ``val`` is differentiable; ``idx`` and ``argmax_pos`` are discrete and are
    marked non-differentiable.
    2. ``dk`` uses ``atomic_add`` and is not bitwise
    reproducible.

    Args:
        q (torch.Tensor): ``[total_q, q_head_num, head_dim]``, the indexer's queries.
        k (torch.Tensor): ``[total_k, kv_head_num, head_dim]``, the indexer's keys.
        cu_seqlens_q (torch.Tensor): ``[seq_num + 1]`` int32 cumulative query lengths.
        cu_seqlens_k (torch.Tensor): ``[seq_num + 1]`` int32 cumulative key lengths.
        max_seqlen_q (int): the largest ``seqlen_q`` in the batch; sizes the grid.
        topk (int): blocks picked by score, on top of the forced ones. Defaults to 16.
        block_size (int): MSA KV block size. Defaults to 128.
        force_local_blocks (int): blocks forced *in addition* to the query's own, which
            is always forced. Defaults to 0.
        sm_scale (Optional[float]): softmax scale applied before the block ``max``.
            Defaults to None, i.e. ``head_dim ** -0.5``.
        val_dtype (torch.dtype): dtype of ``val``. Defaults to torch.float32.
        pad_value (float): ``val`` on empty slots (``idx == -1``). Keyword-only.
            Defaults to float("-inf").
        forced_value (float): ``val`` on forced slots. Keyword-only. Defaults to
            float("-inf").
        return_argmax (bool): also return the forward's argmax carrier -- the
            intra-block offset of the key that attained each slot's ``max``. Keyword-only,
            exposed for inspection. Note that, for no_grad branch, `return_argmax=True`
            invokes the training-time kernel, incurring some extra cost (1.08-1.45x).
            Defaults to False.
        max_seqlen_k (Optional[int]): the largest ``seqlen_k`` in the batch. Used only by
            the carrier's block-id capacity guard, where it tightens a bound that
            otherwise falls back to ``k.shape[0]``; it reaches no kernel and changes no
            result. Keyword-only. Defaults to None.

    Returns:
        :class:`~.block_indexer_fwd.BlockIndexerOutput` -- the same three-field return as
        the bare kernel, with ``val`` differentiable. ``argmax_pos`` is the uint8
        ``[q_head_num, total_q, slot_num]`` carrier when ``return_argmax``, else
        ``None``.
    """
    return BlockIndexerOutput(*MSABlockIndexerFunction.apply(
        q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, topk, block_size,
        force_local_blocks, sm_scale, val_dtype, pad_value, forced_value,
        return_argmax, max_seqlen_k))

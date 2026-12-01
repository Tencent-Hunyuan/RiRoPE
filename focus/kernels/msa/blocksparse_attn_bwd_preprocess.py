"""Preprocessing helpers for sparse SM90 attention backward.

Build token/block mappings and auxiliary tensors consumed by the backward
kernels. Document-local block IDs can be lifted to global IDs while preserving
negative padding entries.
"""
from typing import Optional

import torch

from ..common._cute_rt import (
    align_for_kernel,
    broadcast_dims,
    compile_kernel,
    cute,
    cutlass,
    env_stream,
    to_cute,
)

_KERNEL_CACHE = {}



def _build_preprocess(head_dim: int, dtype_str: str, thread_num: int = 256,
                      dlse: bool = False):
    """Build the preprocess kernel: ``delta[h, i] = sum_d O[i,h,d] * dO[i,h,d]``.

    Args:
        head_dim: Head dimension; must be <= 128 (see the warp-reduction note below).
        dtype_str: ``"bfloat16"`` or ``"float16"``.
        thread_num: Threads per CTA; must be a multiple of 32.
        dlse: Also subtract the incoming ``lse`` gradient, i.e. emit ``D' = D - dLSE``.

            🔴 **This is the whole cost of supporting a differentiable ``lse``** -- one
            elementwise subtraction in a kernel that already runs, and the main backward
            kernel is untouched. The algebra (FA4's, ``flash_bwd_preprocess.py:6-13``)::

                dS = P * (dP - D) + dlse * P
                   = P * (dP - (D - dlse))

            so replacing ``D`` with ``D - dlse`` here is exactly equivalent. Verified
            against ``torch.autograd`` in fp64: **2.2e-16** with the substitution,
            **5.2e-01** without it when the loss uses ``lse``.

            ⚠️ It is a **compile-time** flag, so with no ``lse`` gradient the load and the
            subtraction do not exist in the kernel at all.

    Returns:
        A ``@cute.jit`` callable to hand to :func:`compile_kernel`.
    """

    DT = {"bfloat16": cutlass.BFloat16, "float16": cutlass.Float16}[dtype_str]
    D = head_dim
    DLSE = dlse

    @cute.kernel
    def pre_kernel(
        mO: cute.Tensor,        # (total_q, q_head_num, head_dim)
        mDO: cute.Tensor,       # (total_q, q_head_num, head_dim)
        mDelta: cute.Tensor,    # (q_head_num, total_q) fp32
        mDLse: cute.Tensor,     # (q_head_num, total_q) fp32 -- only read when `DLSE`
        total_q: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, q_head_idx, _ = cute.arch.block_idx()
        row_num = cute.arch.grid_dim()[0]

        # One warp per token: head_dim <= 128 spread over 32 lanes is <= 4 elements
        # per lane, so a single warp reduction collects the whole row.
        #
        # An earlier version spread D over all 256 threads but still reduced over
        # only 32 lanes -- the other 7 warps' partial sums were silently dropped,
        # giving rel err ~0.9. Lesson: the reduction's scope must cover **every**
        # thread that contributed, or the error lands in the
        # "numerically plausible, raises nothing" category.
        warp_num = thread_num // 32
        lane = tidx % 32
        warp = tidx // 32

        for i in cutlass.range(row * warp_num + warp, total_q, row_num * warp_num,
                               unroll=1):
            acc = cutlass.Float32(0.0)
            for d in cutlass.range(lane, D, 32, unroll=1):
                acc += mO[(i, q_head_idx, d)].to(cutlass.Float32) * \
                       mDO[(i, q_head_idx, d)].to(cutlass.Float32)
            acc = cute.arch.warp_reduction_sum(acc, threads_in_group=32)
            # `D' = D - dLSE`, folded in before the store so the main backward kernel
            # needs no change at all. Same layout for both, so this is a single load.
            if cutlass.const_expr(DLSE):
                acc -= mDLse[(q_head_idx, i)]
            if lane == 0:
                mDelta[(q_head_idx, i)] = acc

    @cute.jit
    def pre(
        mO: cute.Tensor, mDO: cute.Tensor, mDelta: cute.Tensor, mDLse: cute.Tensor,
        total_q: cutlass.Int32, row_num: cutlass.Int32,
        q_head_num: cutlass.Int32,
        stream,
    ):
        pre_kernel(mO, mDO, mDelta, mDLse, total_q).launch(
            grid=(row_num, q_head_num, 1), block=(thread_num, 1, 1), stream=stream,
        )

    return pre

def bsa_bwd_preprocess(
    o: torch.Tensor,
    do: torch.Tensor,
    dlse: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``delta[h, i] = sum_d O[i,h,d] * dO[i,h,d]``, in CuTe-DSL.

    Args:
        o: ``[total_q, q_head_num, head_dim]`` forward output, fp16/bf16.
        do: ``[total_q, q_head_num, head_dim]`` output gradient, same dtype and
            shape as ``o``. May be non-contiguous.
        dlse: Optional ``[q_head_num, total_q]`` fp32 gradient w.r.t. the forward's
            ``lse``. When given, the result is ``D' = D - dlse`` instead of ``D``.

            🔴 **That substitution is the entire implementation of a differentiable
            ``lse``**, because ``dS = P*(dP - D) + dlse*P = P*(dP - (D - dlse))`` -- so the
            main backward kernel consumes ``D'`` unchanged and needs no ``dlse`` input of
            its own. FA4 does the same (``flash_bwd_preprocess.py:6-13``).
            ⚠️ Same shape and layout as ``delta`` itself, which is what makes it a single
            aligned load rather than a gather.

    Returns:
        ``[q_head_num, total_q]`` fp32, laid out like the forward's ``lse``. ⚠️ This is
        ``D'`` when ``dlse`` is given -- the name ``delta`` is kept because every consumer
        treats it identically.
    """
    if o.shape != do.shape:
        raise ValueError(
            f"o {tuple(o.shape)} and do {tuple(do.shape)} must have the same shape")
    total_q, q_head_num, head_dim = o.shape
    if dlse is not None:
        if tuple(dlse.shape) != (q_head_num, total_q):
            raise ValueError(
                f"dlse must be [q_head_num, total_q] = {(q_head_num, total_q)}; "
                f"got {tuple(dlse.shape)}")
        if dlse.dtype != torch.float32:
            raise ValueError(f"dlse must be float32; got {dlse.dtype}")
        # 🔴 **`lse.sum().backward()` hands us a stride-0 EXPANDED tensor**, and
        # `to_cute(..., leading_dim=...)` rejects that ("Expected strides[leading_dim] ==
        # 1, but got 0"). That is not an exotic input -- summing an output is the most
        # obvious way to use it -- so materialise instead of refusing. ⚠️ Found by a test
        # that used exactly `lse.sum()`; the weighted-sum form has stride (N, 1) and hid
        # the problem.
        if not dlse.is_contiguous():
            dlse = dlse.contiguous()

    o = align_for_kernel(o)
    do = align_for_kernel(do)
    delta = torch.empty((q_head_num, total_q), device=o.device, dtype=torch.float32)

    dtype_str = {torch.bfloat16: "bfloat16", torch.float16: "float16"}[o.dtype]

    sm_count = torch.cuda.get_device_properties(o.device).multi_processor_count
    # ⚠️ **This does NOT recompile per shape**, which is worth stating because it looks
    # like it should: `row_num` varies with `total_q`, but it is passed as a *runtime*
    # `cutlass.Int32` and is deliberately absent from `cache_key` below. Measured across
    # `row_num` in {78, 64, 32} (total_q 4096 / 64 / 32): the cache stays at **one** entry
    # and only the first call pays (202 ms, then 0.76-0.91 ms).
    row_num = min(sm_count, total_q)

    # Only the builder's arguments belong here -- see the note in
    # `msa_bwd_dv_packed`. `total_q` / `q_head_num` / `row_num` are runtime scalars.
    use_dlse = dlse is not None
    cache_key = (head_dim, dtype_str, use_dlse,
                 broadcast_dims(o), broadcast_dims(do))

    # With no `lse` gradient the kernel's load is inside `const_expr(False)`, so this
    # placeholder is never dereferenced -- a slice of `delta` avoids allocating for it.
    # 🔴 Aliasing is deliberate but only safe because of that `const_expr`; a read moved
    # outside it would consume `delta`'s own (uninitialised) bytes.
    dlse_arg = dlse if use_dlse else delta[:1, :1]
    args = [to_cute(o), to_cute(do), to_cute(delta, assumed_align=4),
            to_cute(dlse_arg, assumed_align=4)]
    scalars = [cutlass.Int32(total_q), cutlass.Int32(row_num),
               cutlass.Int32(q_head_num)]
    stream = env_stream()

    # 🔴 **The manual cache is required: CuTe-DSL's own caches cannot help here.** The DSL
    # has two (an in-process `JitCacheDict` and a file cache), but both are keyed on
    # `get_module_hash` -- a SHA-256 of the **already-generated MLIR bytecode** -- so the
    # key does not exist until the Python body has been re-traced, which is the expensive
    # half. And on our path they are switched off outright: `cute.compile` hard-sets
    # `compile_only=True`, which forces `no_cache=True` (verified: 0 in-memory entries, 0
    # files on disk after a compile). Measured cost of a repeat `cute.compile` of *this*
    # kernel: **0.158 s**, versus 0.0008 s through this dict.
    fn = _KERNEL_CACHE.get(cache_key)
    if fn is None:
        fn = compile_kernel(_build_preprocess(head_dim, dtype_str, dlse=use_dlse),
                            *args, *scalars, stream)
        _KERNEL_CACHE[cache_key] = fn
    fn(*args, *scalars)
    return delta




def _q2k_seq_local_to_global(
    q2k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Shift sequence-local block ids in ``q2k`` to global block ids.

    Production backward folds this conversion into build_k2q_csr via its
    block_base argument to avoid materializing an intermediate index tensor.

    The KV-outer loop and ``kv_block_seq_idx`` / ``kv_block_local_idx`` are indexed by
    **global** block id, whereas ``q2k`` carries **sequence-local** ids. Since every
    sequence owns a contiguous run of global blocks, the conversion is just adding that
    sequence's block offset -- ``-1`` padding is left alone.

    This uses an O(S * topk) add rather than a dense scatter.

    Args:
        q2k: ``[kv_head_num, total_q, topk]`` int32, sequence-local block ids,
            ``-1`` padded.
        cu_seqlens_q: ``[seq_num + 1]`` cumulative query lengths.
        cu_seqlens_k: ``[seq_num + 1]`` cumulative key lengths.
        block_size: KV block size.

    Returns:
        ``[kv_head_num, total_q, topk]`` int32 with global block ids, ``-1`` preserved.
    """
    dev = q2k.device
    seqlens_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int64)
    kv_block_num_per_seq = (seqlens_k + block_size - 1) // block_size
    offs = torch.cumsum(kv_block_num_per_seq, 0) - kv_block_num_per_seq
    seqlens_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
    seq_idx_of_token = torch.repeat_interleave(
        torch.arange(seqlens_q.numel(), device=dev), seqlens_q)
    base = offs[seq_idx_of_token].to(torch.int32)              # [total_q]
    return torch.where(q2k >= 0, q2k + base[None, :, None], q2k)

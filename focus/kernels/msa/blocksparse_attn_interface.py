"""Autograd over **our own** CuTe-DSL SM90 kernels: WS forward + fused WS backward.

This is the production path for the ``msa`` family's attention. It composes three
kernels, all of them ours -- no ``flash_attn`` on the execution path:

======================  =============================================================
pass     kernel
======================  =============================================================
forward                 :func:`~.blocksparse_attn_fwd.bsa_fwd_cute_ws`
backward (preprocess)   :func:`~.blocksparse_attn_bwd_preprocess.bsa_bwd_preprocess` (``O . dO``)
backward (dQ+dK+dV)     :func:`~.blocksparse_attn_bwd.bsa_bwd_fused_ws`
======================  =============================================================

**Why these three and not the others.** Both are the fastest measured member of their
family and neither regressed anywhere on the full 72-configuration grid:

* the WS forward is **1.195x / 1.092x** (PE off / on) over the non-WS forward, 0/72
  regressions, and **bitwise identical** to it (see
  ``tests/kernels/msa/test_ws_stability.py``);
* the WS fused backward is **1.239x / 1.257x** over the non-WS fused kernel, 72/72, which
  brings backward/forward to **2.61x** -- level with FA4 dense-causal's 2.51-2.59x.

⚠️ **Varlen-native, unlike the FA4-backed
``attention_fa4.msa_attn``.** Inputs are
``(total_q, head_num, head_dim)`` + ``cu_seqlens`` (FlashAttention's varlen convention),
because our backward takes ``cu_seqlens`` directly. The FA4 path could not -- FA4 asserts
"Varlen backward with block sparsity is not yet supported" -- which is the entire reason
``varlen.py`` reaches varlen by block-diagonal *packing*. That workaround is unnecessary
here.

⚠️ **``dq`` is not bitwise reproducible.** The fused backward is KV-outer and accumulates
dQ with ``atomicAdd``, so repeated calls agree only to ~1e-5 relative. The separate
``msa_bwd_dq_gqa`` is Q-outer and *is* bitwise reproducible, at the cost of the fusion's
1.139x and the WS 1.24x on top. If bitwise-reproducible training is a hard requirement,
that is the trade to revisit -- it is not reachable through this entry point.

⚠️ **``lse`` is differentiable** (its gradient folds into the backward preprocess as
``D' = D - dlse`` -- one subtraction, no extra kernel), but it reaches only ``q`` and
``k``, never ``v``. See :func:`bsa_attn_cute`'s ``return_lse``.

⚠️ **``q2k`` is not differentiable and not recomputed here.** The selection is an input,
so this function is "attention given a selection" -- the same contract as
``attention_fa4.msa_attn``. Scoring plus top-k
lives in the production scorer
:func:`~.block_indexer_fwd.msa_block_scores_topk_varlen`.
"""
from typing import Optional

import torch

from .blocksparse_attn_bwd_preprocess import bsa_bwd_preprocess
from .blocksparse_attn_bwd import bsa_bwd_fused_ws
from .blocksparse_attn_fwd import bsa_fwd_cute_ws
from .intra_block_rope import rotate_intra_block_fused


class BSACuteAttentionFunction(torch.autograd.Function):
    """Autograd wrapper over our forward and fused backward.
    """
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, cu_seqlens_q, cu_seqlens_k, q2k,
        block_size, sm_scale, rope_inv_freqs, qk_intra_rotated, softmax1, gate):
        # `rotate_here` = "PE is on and the caller has NOT already applied the
        # intra-block term", i.e. this class owns the rotation for this call.
        rotate_here = rope_inv_freqs is not None and not qk_intra_rotated
        if rotate_here:
            # 🔴 One fused Triton kernel per tensor, with the position derived **inside**
            # from `cu_seqlens` -- so the `.tolist()` device sync that building `pos` on
            # the host required is gone, along with the eager version's two full-size fp32
            # temporaries. Measured **3.48-4.42x** over `intra_block_positions` + two
            # `rotate_intra_block` calls.
            #
            # ⚠️ **The second argument is the *reference frame*, not a mode flag.** Q's
            # position is measured in K coordinates (bottom-right causal alignment), so it
            # passes `cu_seqlens_k`; K's frame is itself, so the offset is identically
            # zero. Q and K rotate *identically* -- only the frame differs.
            q = rotate_intra_block_fused(q, rope_inv_freqs,
                                         cu_seqlens_q, cu_seqlens_k, block_size)
            k = rotate_intra_block_fused(k, rope_inv_freqs,
                                         cu_seqlens_k, cu_seqlens_k, block_size)

        # if `rope_inv_freqs` is set, by here `q`/`k` always carry the intra-block rotation,
        #    left the inter-block rotation to the kernel.
        # otherwise, `q`/`k` are the original tensors, and the kernel does not apply any rotation.
        out, lse = bsa_fwd_cute_ws(
            q, k, v, cu_seqlens_q, cu_seqlens_k, q2k,
            block_size=block_size, sm_scale=sm_scale,
            rope_inv_freqs=rope_inv_freqs, softmax1=softmax1, gate=gate,
            return_lse=True)

        # ⚠️ `gate` joins `save_for_backward` rather than `ctx`: it is a Tensor that may
        # require grad, and stashing such a tensor on `ctx` directly leaks the graph
        # (and defeats autograd's save/release bookkeeping).
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, q2k,
            rope_inv_freqs, gate)
        ctx.block_size = block_size
        ctx.sm_scale = sm_scale
        # 🔴 **Ask autograd for `None` rather than a materialised zeros tensor** when
        # `lse` is unused downstream. That makes the `dlse is not None` test in `backward`
        # *exact* and free -- it is the difference between "did anyone use this output" and
        # "are its gradients all zero", and the latter used to cost a device-side reduction
        # (`dlse.abs().any()`) on **every** backward call. FA4 does the same
        # (`interface.py:3130`); its test notes the second benefit -- no extra zeroing
        # kernel is launched either.
        ctx.set_materialize_grads(False)
        # roatete_here is needed by the backward to know whether to un-rotate the gradients
        ctx.rotate_here = rotate_here 

        return out, lse

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, dout, dlse):
        (q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, q2k,
         rope_inv_freqs, gate) = ctx.saved_tensors

        # 🔴 **`lse` IS differentiable, and it costs one subtraction.** Its gradient enters
        # through `delta`: `dS = P*(dP - D) + dlse*P = P*(dP - (D - dlse))`, so the
        # preprocess emits `D' = D - dlse` and the fused backward kernel is untouched.
        # Verified against `torch.autograd` in fp64 -- 2.2e-16 with the term, 5.2e-01
        # without it when the loss uses `lse`.
        #
        # ⚠️ `dlse` reaches **q and k but never v**: `lse = logsumexp(q·kT)` has no `v` on
        # its path, so `d lse/d v == 0` structurally. A test asserts `dv` is *exactly* zero
        # for an lse-only loss, which is what makes it hard to fool.
        # ⚠️ There is no conflict between "the gradient from `o`" and "the gradient from
        # `lse`" -- they are additive components of one gradient of one loss
        # (`g(o+lse) == g(o) + g(lse)`, 2.2e-16 in fp64). Which components exist is decided
        # by what the caller's loss consumed.
        #
        # `dlse` is `None` (not zeros) whenever `lse` went unused, thanks to
        # `set_materialize_grads(False)` above -- so this is a free host-side test, and
        # `bsa_bwd_preprocess` then compiles the subtraction away entirely.
        # ⚠️ `dout` can likewise be `None` under that setting, if *only* `lse` is
        # differentiated.
        if dout is None:
            dout = torch.zeros_like(out)
        delta = bsa_bwd_preprocess(out, dout, dlse)
        # `q`/`k` here are the rotated pair, and the kernel neither re-applies the
        # intra-block term nor undoes it -- it does inter-block only. So `dq`/`dk` come
        # back w.r.t. the *rotated* tensors, and the un-rotation below is ours to do.
        # 🔴 **`softmax1` is deliberately absent from everything below, and that is a
        # result rather than an omission.** Off-by-one adds a virtual logit of 0 that
        # carries no `V` and receives no `dO`, so it changes `lse` and nothing else:
        # `dS = P * (dP - delta)` and `d lse/d s = P` hold verbatim for the augmented
        # softmax (checked in fp64 against autograd). The backward reads `lse` from the
        # forward, so it already has the whole effect. ⚠️ Consequently a *new* backward
        # kernel that recomputed `lse` instead of reading it would break this silently.
        # 🔴 **`gate` is passed only when its gradient is actually wanted.** With it, the
        # kernel compiles a variant that also reduces `dgate` and pays an `atomicAdd` per
        # (token, slot); `needs_input_grad` makes an inference-time or frozen-gate call
        # free. ⚠️ The gate still has to reach the *forward* unconditionally -- it changes
        # the output -- so only the backward is conditional.
        want_dgate = ctx.needs_input_grad[11]
        res = bsa_bwd_fused_ws(
            q, k, v, dout, lse, delta, cu_seqlens_q, cu_seqlens_k, q2k,
            block_size=ctx.block_size, sm_scale=ctx.sm_scale,
            inv_freq=rope_inv_freqs,
            gate=gate if want_dgate else None)
        dgate = None
        if want_dgate:
            dq, dk, dv, dgate = res
        else:
            dq, dk, dv = res

        # the backward of rotation is just to rotate back
        if ctx.rotate_here:
            dq = rotate_intra_block_fused(dq, rope_inv_freqs, cu_seqlens_q,
                                          cu_seqlens_k, ctx.block_size, inverse=True)
            dk = rotate_intra_block_fused(dk, rope_inv_freqs, cu_seqlens_k,
                                          cu_seqlens_k, ctx.block_size, inverse=True)

        return (dq, dk, dv, None, None, None, None, None, None, None, None,
                dgate)


def bsa_attn_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q2k_idx: torch.Tensor,
    q2k_val: Optional[torch.Tensor] = None,
    block_size: int = 128,
    sm_scale: Optional[float] = None,
    rope_inv_freqs: Optional[torch.Tensor] = None,
    softmax1: bool = False,
    qk_intra_rotated: bool = False,
    return_lse: bool = False,
):
    """Varlen MSA block-sparse attention with a precomputed selection, fwd + bwd.

    Args:
        q: ``[total_q, q_head_num, head_dim]``, fp16/bf16, varlen packed. May be
            non-contiguous as long as the last dimension is.
        k, v: ``[total_k, kv_head_num, head_dim]``, same dtype.
        cu_seqlens_q, cu_seqlens_k: ``[seq_num + 1]`` int32 cumulative lengths.
        q2k_idx: ``[kv_head_num, total_q, topk]`` int32 selected block ids, **shared across
            the GQA group** (MSA's ``q2k_indices``), ``-1`` for empty slots, ids
            **sequence-local**. Typically from
            :func:`~.block_indexer_fwd.msa_block_scores_topk_varlen` or
            :func:`~.sparse_index.build_q2k`.
        q2k_val: **log-gate**, ``[kv_head_num, total_q, topk]`` fp32 aligned to
            ``q2k_idx``'s slots, or ``None`` (default). ``q2k_val[h, t, m]`` is added to
            the logit of every key in block ``q2k_idx[h, t, m]``, before the softmax.

            🔴 **This is what makes the selection trainable end to end.** Feed it the
            indexer's (normalised) block scores and ``d loss / d q2k_val`` flows back to
            the indexer -- so the top-k stays discrete and non-differentiable while the
            *scores* that produced it still learn. Compose it with
            :func:`~.block_indexer_interface.msa_block_indexer` and
            :func:`~focus.functional.msa.indexer_score_transform`; that pairing is what
            ``focus.functional.msa.minimax_sparse_attention`` wires up.

            🔴 **Differentiable, and it is the only new gradient here.** ``dS`` is
            unchanged (``dS = P*(dP - delta)``, verified in fp64), so dQ/dK/dV gain no
            terms; ``dgate[h, t, m]`` is the sum of ``dS`` over that block's keys. The
            backward computes it **only when ``q2k_val.requires_grad``**, so a frozen gate
            costs nothing.

            ⚠️ **Slot-aligned, so it requires ``q2k_idx`` rows to be block-id descending**
            -- that is what makes slot ``m`` and the block being processed correspond. A
            violation puts every gate value on the wrong block, *silently*; checked rather
            than assumed. ⚠️ It does **not** require the diagonal at slot 0 -- that half of
            the index protocol belongs to dynamic PE, which reads the ordinal as an
            absolute angle rather than as an index. The two features are orthogonal and
            share only the counter.
            ⚠️ Shared across the GQA group (``kv_head_num``), because ``q2k_idx`` is. ⚠️
            ``dgate`` is therefore ``atomicAdd``-accumulated over the group and is **not
            bitwise reproducible** at ``G > 1``.
            ⚠️ Entries at unselected or causally-invisible slots are unobservable and get
            **zero** gradient.
        block_size: KV block size. 128 on SM90.
        sm_scale: defaults to ``head_dim ** -0.5``.
        rope_inv_freqs: ``[head_dim // 2]`` fp32 RoPE inverse frequencies. Passing it
            enables **dynamic position encoding**, where a key's effective position is
            its *selected-block ordinal* rather than its absolute index.

            ⚠️ Pass **un-rotated** ``q`` / ``k`` unless you also set
            ``qk_intra_rotated``. The host-side terms of the angle are applied inside
            (once per step, not once per pass), so pre-rotating without saying so applies
            them twice.
            ⚠️ Requires the diagonal block at ``q2k_idx`` slot 0 (i.e.
            ``force_local_blocks=1`` when selecting) -- checked, not assumed, because
            otherwise every position shifts *silently*.
        softmax1: **softmax off by one** -- add ``1`` to the softmax denominator, i.e. an
            extra virtual logit of ``0`` carrying no ``V``. Attention weights then sum to
            less than one, letting a row attend to *nothing* rather than being forced to
            spend its full mass on its best available key. See
            :func:`~.blocksparse_attn_fwd.bsa_fwd_cute_ws` for the exact definition.

            🔴 **Fully differentiable at no cost, and the backward is untouched.** The
            virtual entry contributes no ``V`` and receives no ``dO``, so it enters the
            gradient *only* through ``lse`` -- which the backward already reads from the
            forward. ``dS = P * (dP - delta)`` is unchanged.

            ⚠️ The ``lse`` this returns is the **augmented** one,
            ``log(1 + sum exp(s))``. A caller using ``lse`` as a measure of the selected
            KV's probability mass gets a different quantity under this flag.
        qk_intra_rotated: ``q``/``k`` already carry the **intra-block** rotation. Only
            valid together with ``rope_inv_freqs``; raises otherwise.

            **This is the decode / KV-cache shape.** K's intra-block term depends on
            neither the query nor the selection, so a serving stack can rotate K once and
            reuse it across layers and decode steps instead of re-deriving it per call --
            which also skips a device sync (the positions are built host-side from
            ``cu_seqlens``).

            ⚠️ **Autograd follows the flag.** With it set, ``dq``/``dk`` come back as
            gradients w.r.t. the **rotated** tensors, because your rotation is in your own
            graph and continues the chain itself. Leave it unset and you get gradients
            w.r.t. the raw ``q``/``k`` you passed. Both are correct; mixing them is
            silent, so let the flag follow the tensors.

            ⚠️ Not needed for training with PE on: the forward already rotates once and
            tells the backward, so the work is not duplicated. It is also **not** the flag
            for standard RoPE -- that is applied by the caller with PE off
            (``rope_inv_freqs=None``) and this flag stays False.
        return_lse: also return ``lse`` ``[q_head_num, total_q]`` fp32.

        ⚠️ ``lse`` **is differentiable** -- a loss may use it (log-gate, attention-entropy
        regularisers, or an auxiliary signal for training an indexer, since ``lse``
        measures how much probability mass the selected KV covers). Its gradient reaches
        ``q`` and ``k`` but **never** ``v``, because ``lse = logsumexp(q·kT)`` has no ``v``
        on its path. Costs one subtraction in the backward preprocess (``D' = D - dlse``),
        no extra kernel.

    Returns:
        ``out`` ``[total_q, q_head_num, head_dim]``, or ``(out, lse)`` if ``return_lse``.
    """
    # TODO: clean up the doc string above, it contains many gibberish like ":empty: &nbsp;&nbsp;&nbsp;&nbsp"

    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5

    if qk_intra_rotated and rope_inv_freqs is None:
        raise ValueError(
            "qk_intra_rotated=True requires rope_inv_freqs: without it dynamic PE is off "
            "entirely and nothing rotates, so the flag would silently mean nothing. If "
            "you applied standard RoPE yourself, that is the PE-off path -- just drop "
            "the flag.")

    out, lse = BSACuteAttentionFunction.apply(
        q, k, v, cu_seqlens_q, cu_seqlens_k, q2k_idx,
        block_size, sm_scale, rope_inv_freqs, qk_intra_rotated, softmax1, q2k_val)
    return (out, lse) if return_lse else out

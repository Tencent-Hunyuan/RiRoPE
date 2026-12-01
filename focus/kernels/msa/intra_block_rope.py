"""Intra-block RoPE: the host-side half of dynamic position encoding.

Perform apply_rope(x, position % block_size) for each token in the sequence.

A dot product only depends on the *relative* rotation, ``(R_a q) . (R_b k) = q . R_(b-a) k``,
so the whole scheme is fixed by the relative angle between a query and a key. For query
``i`` (with ``ik = i + kv_off`` its position in K coordinates, ``kv_off = seqlen_k -
seqlen_q`` for bottom-right causal alignment) and a key ``t`` in the block at slot ``m``:

    relative angle = (ik % BS) + m * BS - (t % BS)

which splits three ways by ``R(a + b) = R(a) . R(b)``. ⚠️ **A dot product's relative
rotation is ``q_angle - k_angle``, so the ``-(t % BS)`` term means K rotates by
*plus* ``t % BS``** -- getting that sign backwards is silent (still a valid rotation, just
of the wrong relative amount) and it cost a wrong answer here before the end-to-end check
caught it:

============================  =============================  ========================================
term in the relative angle    depends on                      applied as
============================  =============================  ========================================
``-(t % BS)``                 the key's intra-block offset     outside attn kernel, K by ``+(t % BS)``
``+(ik % BS)``                the query token alone            outside attn kernel, Q by ``+(ik % BS)``
``+m * BS``                   the *selection*                  inside attn kernel, Q by ``+m * BS``
============================  =============================  ========================================

"""
import torch
import triton
import triton.language as tl

@triton.jit
def _rotate_intra_block_kernel(
    mX,             # [total, H, D] bf16/fp16/fp32
    mOut,           # [total, H, D] same dtype
    mInvFreq,       # [D // 2] fp32
    mCuSeqLens,     # [seq_num + 1] int32 -- x's own cumulative lengths
    mCuSeqLensRef,  # [seq_num + 1] int32 -- the reference frame's
    total, seq_num,
    stride_x_t, stride_x_h,   # last dim assumed contiguous
    stride_o_t, stride_o_h,
    sin_sign,                 # +1.0 forward, -1.0 inverse -- see below
    # Constexpr spelling convention, as in `block_indexer_fwd`: `kXxx` is a tile size or
    # shape extent, UPPER_SNAKE is an algorithm parameter or mode switch.
    kHeadNum: tl.constexpr,
    kHalfDim: tl.constexpr,       # head_dim // 2
    kHalfDimPad: tl.constexpr,    # ...rounded up; `tl.arange` needs a power of two
    kBlkSize: tl.constexpr,
    kSeqNumPad: tl.constexpr,     # next_pow2(seq_num)
    kTileHead: tl.constexpr,      # heads handled per loop iteration
):
    """One **token** per program, looping over its heads in tiles of ``kTileHead``.

    🔴 **One program per (token, head) was 3.2x off the memory floor.** That shape gives
    each program only ``D`` elements (256 B at head_dim=128) and a grid of ``total * H``
    -- 2.1 M blocks at S=65536/H=32 -- so the per-program fixed cost (program launch, the
    ``cu_seqlens`` vector load, the ``sincos``) never amortises. Measured **~620 GB/s
    achieved against H20's ~4 TB/s**, and the achieved figure was flat in ``S``, which is
    the tell that the limit is scheduling rather than bandwidth.

    Batching the heads into one program fixes both: the grid drops by ``H``, and -- the
    part that actually matters -- **the sequence lookup and the angle are computed once
    per token instead of once per (token, head)**. Measured **4.7-5.3x**, landing at
    **0.63-0.67x of ``torch.clone()``** on the same bytes (`clone` is not a true floor; it
    also allocates).

    🔴 **The position is derived here, from ``cu_seqlens``** -- that is the point of the
    fusion. The host used to build ``pos`` with a ``.tolist()`` (a device sync) purely to
    hand it back to an elementwise op.

    ``pos = local_idx + (seqlen_ref - seqlen_self)`` covers **both** operands with no
    branch: for Q the reference is K (bottom-right causal alignment, the ``kv_off`` term),
    and for K the reference *is* K, so the offset is identically zero. Verified against
    the two separate rules on varlen, MQA and cross-attention (``lq != lk``) shapes.
    """
    pid_t = tl.program_id(0)
    if pid_t >= total:
        return

    # Which sequence does this token belong to, and where does that sequence start?
    #
    # 🔴 **Vectorised lookup, not a per-program loop.** The obvious form -- scan the
    # `seq_num` sequences in a `tl.range` -- is what `_union_group_kernel` does, and there
    # it is right because that kernel runs once per *tile*. Here a program is one
    # (token, head), so the scan is paid `total * H` times and its cost shows up directly:
    # measured **1.00 / 1.90 / 8.72 / 16.49x** at seq_num = 1 / 8 / 32 / 64, i.e. at a
    # realistic batch it was slower than the eager version it replaces.
    #
    s = tl.arange(0, kSeqNumPad)
    ok = s < seq_num
    bos_v = tl.load(mCuSeqLens + s, mask=ok, other=0).to(tl.int32)
    eos_v = tl.load(mCuSeqLens + s + 1, mask=ok, other=0).to(tl.int32)
    ref_bos_v = tl.load(mCuSeqLensRef + s, mask=ok, other=0).to(tl.int32)
    ref_eos_v = tl.load(mCuSeqLensRef + s + 1, mask=ok, other=0).to(tl.int32)
    # Which sequence owns this token: exactly one `s` satisfies `bos <= pid_t < eos`, so
    # masking on `hit` and summing selects that entry -- a reduction, not a search.
    hit = ok & (pid_t >= bos_v) & (pid_t < eos_v)
    seq_lo = tl.sum(tl.where(hit, bos_v, 0), axis=0)
    # `seqlen_ref - seqlen_self`; zero whenever the two frames coincide.
    off = tl.sum(tl.where(hit, (ref_eos_v - ref_bos_v) - (eos_v - bos_v), 0), axis=0)

    pos = (pid_t - seq_lo) + off
    # Only `BS` distinct angles exist -- the angle is `(pos % BS) * inv_freq`.
    phase = (pos % kBlkSize).to(tl.float32)

    # ⚠️ `tl.arange` needs a power-of-two extent, but `kHalfDim = head_dim / 2` is **48**
    # at the supported `head_dim = 96`. So iterate a padded range and mask -- passing
    # `kHalfDim` directly fails to compile ("arange's range must be a power of 2").
    d = tl.arange(0, kHalfDimPad)
    m = d < kHalfDim
    inv = tl.load(mInvFreq + d, mask=m, other=0.0)   # fp32, the precision contract
    ang = phase * inv
    cos = tl.cos(ang)
    # flip the sign of sin to get inverse rotation
    sin = tl.sin(ang) * sin_sign

    # ⚠️ Everything above -- the sequence lookup, the angle, `cos`/`sin` -- is per
    # **token**, so it is hoisted out of this loop. That hoist is most of the speedup;
    # the smaller grid is the rest.
    for h0 in tl.range(0, kHeadNum, kTileHead):
        hh = h0 + tl.arange(0, kTileHead)
        hm = hh < kHeadNum
        mm = hm[:, None] & m[None, :]
        # 524288 tokens * 32 heads * 128 dims reaches 2**31 elements.
        # Widen BEFORE multiplying so the first cached decode beyond 512K
        # cannot overflow a signed int32 address offset. RoPE math is unchanged.
        x_base = mX + pid_t.to(tl.int64) * stride_x_t + hh[:, None].to(tl.int64) * stride_x_h
        o_base = mOut + pid_t.to(tl.int64) * stride_o_t + hh[:, None].to(tl.int64) * stride_o_h
        # fp32 math, one narrowing on store -- FlashInfer's contract and what the eager
        # reference does (`.float()` then `.to(x.dtype)`).
        x1 = tl.load(x_base + d[None, :], mask=mm, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + d[None, :] + kHalfDim, mask=mm, other=0.0).to(tl.float32)
        tl.store(o_base + d[None, :],
                 (x1 * cos[None, :] - x2 * sin[None, :]).to(mOut.dtype.element_ty),
                 mask=mm)
        tl.store(o_base + d[None, :] + kHalfDim,
                 (x2 * cos[None, :] + x1 * sin[None, :]).to(mOut.dtype.element_ty),
                 mask=mm)


class _RotateIntraBlockFused(torch.autograd.Function):
    """Autograd over the fused intra-block rotation for dynamic RoPE. 
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, x, inv_freq, cu_seqlens, cu_seqlens_ref, block_size, inverse):
        ctx.save_for_backward(inv_freq, cu_seqlens, cu_seqlens_ref)
        ctx.block_size = block_size
        ctx.inverse = inverse
        return _rotate_intra_block_fused_impl(
            x, inv_freq, cu_seqlens, cu_seqlens_ref, block_size, inverse)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_out):
        inv_freq, cu_seqlens, cu_seqlens_ref = ctx.saved_tensors
        grad_x = _rotate_intra_block_fused_impl(
            grad_out.contiguous(), inv_freq, cu_seqlens, cu_seqlens_ref,
            ctx.block_size, not ctx.inverse)
        # inv_freq / cu_seqlens / cu_seqlens_ref / block_size / inverse are not
        # differentiable.
        return grad_x, None, None, None, None, None


def rotate_intra_block_fused(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_ref: torch.Tensor,
    block_size: int = 128,
    inverse: bool = False,
) -> torch.Tensor:
    """Differentiable wrapper over :func:`_rotate_intra_block_fused_impl`.

    See that function for the contract; this adds the autograd chain, which a caller
    rotating inside its own graph (``qk_intra_rotated=True``) depends on.
    """
    return _RotateIntraBlockFused.apply(
        x, inv_freq, cu_seqlens, cu_seqlens_ref, block_size, inverse)


def _rotate_intra_block_fused_impl(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_ref: torch.Tensor,
    block_size: int = 128,
    inverse: bool = False,
) -> torch.Tensor:
    """apply intra-block rotation to the input tensor for dynamic PE.

    Basically do apply_rope(x, pos%block_size)

    Args:
        x: ``[total, num_heads, head_dim]``. ``head_dim`` must be even, and its last
            dimension contiguous; other strides are free.
        inv_freq: ``[head_dim // 2]`` **fp32** -- see
            :func:`~focus.reference.msa.intra_block_rope.rotate_intra_block` for why
            this is a contract rather than a preference.
        cu_seqlens: ``[seq_num + 1]`` int32, ``x``'s own cumulative lengths.
        cu_seqlens_ref: ``[seq_num + 1]`` int32, the reference frame's. Pass
            ``cu_seqlens_k`` for both Q and K; for K it coincides with ``cu_seqlens``.
        block_size: the selection's block size; the modulus on the position.
        inverse: rotate **back** (the gradient's direction). ⚠️ This replaced a
            ``sign: float`` parameter, which was a trap: ``sign=-1`` had two meanings, one
            legitimate (undoing a rotation) and one a *silent* wrong answer (misreading
            the relative angle's ``-(t % BS)`` as "K rotates backwards", measured max|err|
            1.2-1.4). "Am I undoing a rotation" is a yes/no question, so it is a bool.

    Returns:
        ``x`` rotated, same shape and dtype. A new tensor; ``x`` is untouched.
    """
    if inv_freq.dtype != torch.float32:
        raise ValueError(
            f"inv_freq must be float32, got {inv_freq.dtype}. A lower-precision "
            "frequency table has already lost mantissa bits that cannot be recovered by "
            "upcasting -- avoid model.to(bf16/fp16) on the module holding it, or keep the "
            "buffer fp32.")
    if x.dim() != 3:
        raise ValueError(f"x must be [total, num_heads, head_dim]; got {tuple(x.shape)}")
    total, heads, head_dim = x.shape
    if head_dim % 2:
        raise ValueError(f"head_dim must be even for RoPE; got {head_dim}")
    if inv_freq.numel() != head_dim // 2:
        raise ValueError(
            f"inv_freq must have head_dim//2 = {head_dim // 2} entries; "
            f"got {inv_freq.numel()}")
    if cu_seqlens.numel() != cu_seqlens_ref.numel():
        raise ValueError(
            f"cu_seqlens and cu_seqlens_ref must describe the same batch; got "
            f"{cu_seqlens.numel()} and {cu_seqlens_ref.numel()} entries")
    if x.stride(-1) != 1:
        x = x.contiguous()

    out = torch.empty_like(x)
    if total == 0:
        return out
    seq_num = cu_seqlens.numel() - 1
    inv_freq = inv_freq.contiguous()
    # 🔴 **`kTileHead` and `num_warps=2` are measured, not guessed.** Sweep over
    # `kTileHead in {1..32} x warps in {1,2,4,8}` at S=16384/65536 x H=32/4/2 (H20):
    #
    #   S=16384 H=32: hb=1 w4 (the old shape) 0.232 -> hb=32 w2 **0.081**  [clone 0.135]
    #   S=65536 H=32: hb=1 w4               0.878 -> hb=32 w2 **0.306**  [clone 0.532]
    #   S=16384 H=4 : hb=1 w4               0.027 -> hb=4  w1 **0.023**  [clone 0.010]
    #
    # ⚠️ **More warps is worse at every point** -- `w8` is 2-5x `w2`. With the heads
    # batched, one program's tile is `kTileHead * head_dim` contiguous elements and two
    # warps already saturate the load; extra warps only add scheduling pressure.
    # ⚠️ Capped at 32 so a small `head_num` does not pay for a masked-off tile, and a power
    # of two because `tl.arange` requires one.
    tile_head = min(triton.next_power_of_2(heads), 32)
    _rotate_intra_block_kernel[(total,)](
        x, out, inv_freq, cu_seqlens, cu_seqlens_ref,
        total, seq_num,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        -1.0 if inverse else 1.0,
        kHeadNum=heads,
        kHalfDim=head_dim // 2,
        kHalfDimPad=triton.next_power_of_2(head_dim // 2),
        kBlkSize=block_size,
        kSeqNumPad=triton.next_power_of_2(max(seq_num, 1)),
        kTileHead=tile_head,
        num_warps=2,
    )
    return out

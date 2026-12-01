"""Online (rolling) top-k over a stream of score tiles, for fused scoring kernels.

Block selection is normally two passes: materialize the whole
``[.., total_q, kv_block_num]`` score matrix, then ``topk``/``argsort`` it down to a
few blocks per row. That intermediate is pure overhead (~1 GB of fp32 at S=32k /
H=32) since only ``topk`` entries per row survive. This module keeps the top-k **in
registers** while the caller streams over KV block tiles -- online-softmax applied
to top-k -- so the wide intermediate never exists.

**Mechanism: one int64 per candidate.** Triton has ``tl.sort`` / ``tl.topk`` /
``tl.bitonic_merge`` but no *key-value* sort, so score and block id are packed into
one sortable integer::

    key = (mono(score) << 32) | (0xFFFFFFFF - blk)     SENTINEL = INT64_MIN

``mono`` maps fp32 to an order-preserving int32. Since ``(hi << 32) | lo`` equals
``hi * 2^32 + lo`` for ``lo`` in ``[0, 2^32)``, one integer compare is lexicographic
on ``(score, -blk)``: **higher score wins; on an exact tie the smaller block id
wins**. That tie-break is deterministic by construction -- ``torch.topk``'s is
unspecified, which would make tests flaky. ``SENTINEL`` is below every real key, so
masked-out candidates lose without a separate validity mask.

**Rolling step.** ``run ++ reverse(tile_top)`` is bitonic, so an elementwise ``max``
against the reversed partner keeps the union's top-k (still bitonic) for
``bitonic_merge`` to sort. ⚠️ Valid only because **each block id appears in exactly
one tile**, so the two are always disjoint -- no dedup.

Cross-checked against :func:`online_topk_ref`, which reaches the same ordering by an
**unrelated** route (a radix of stable sorts, no bit tricks).

⚠️ **Triton traps, each of which produced a wrong answer here:**

1. **Never write ``key & 0xFFFFFFFF``** -- Triton narrows the literal to int32
   ``-1``, so the mask becomes a silent no-op and a negative score's sign bits leak
   into the high word. Use :func:`split_hi_lo`. Invisible for non-negative scores,
   so ``randn().abs()`` inputs pass and real ones fail.
2. **Widen before subtracting from a 32-bit literal**: ``U32 - blk`` on an int32
   ``blk`` fails to compile ("Scalar 4294967295 is out of range for type int32").
3. **Globals read inside ``@triton.jit`` must be ``tl.constexpr``**, hence the
   paired ``_*_PY`` / constexpr definitions below.

⚠️ **Known, deliberate divergence from the oracle: signed zero.** The packing ranks
``+0.0`` above ``-0.0`` (distinct int32 patterns) where torch treats them as equal.
Reaching it needs a block's max score to be exactly ``-0.0``, which no realistic
``max(q·k)`` produces; canonicalizing would cost an op per candidate in a kernel
that is already 77% ALU.
"""
import torch
import triton
import triton.language as tl

# Paired host / device constants: the constexpr ones for @triton.jit bodies (trap 3
# above), the _PY ones for the torch reference and host asserts.
_SENTINEL_PY = -(2**63)
_U32_PY = 0xFFFFFFFF
_BIAS31_PY = 2**31
_SIGN31_PY = 0x7FFFFFFF

SENTINEL: tl.constexpr = tl.constexpr(_SENTINEL_PY)
U32: tl.constexpr = tl.constexpr(_U32_PY)
BIAS31: tl.constexpr = tl.constexpr(_BIAS31_PY)
SIGN31: tl.constexpr = tl.constexpr(_SIGN31_PY)


# ---------------------------------------------------------------------------
# host helpers
# ---------------------------------------------------------------------------


def next_pow2(n: int) -> int:
    """Round up to a power of two (``tl.sort``'s hypercube reshape requires it)."""
    return triton.next_power_of_2(n)


def check_topk_shape(topk: int, tile_n: int, name: str = "topk",
                     min_tile_n: int = 1) -> int:
    """Validate a top-k width against the bitonic primitives' constraints.

    The bitonic primitives reshape to a ``[2] * log2(numel)`` hypercube, so extents
    must be powers of two, and ``tl.topk(x, k)`` needs ``k <= x.shape[-1]``.

    Args:
        min_tile_n: extra lower bound on ``tile_n``. Pass 16 when the tile is also
            a ``tl.dot`` ``N`` dimension (MMA requires ``N >= 16``) -- otherwise
            that failure surfaces as an opaque compile error inside the dot.

    Returns:
        ``topk_pad``, the power-of-two width the kernel carries internally. Named
        ``topk_pad`` rather than ``k_pad`` because ``k`` already means the *key*
        tensor in a scoring kernel (``mK``, ``kTileK``); this is top-``k``'s ``k``.
    """
    if topk < 1:
        raise ValueError(f"{name} must be >= 1; got {topk}")
    topk_pad = next_pow2(topk)
    if tile_n < topk_pad:
        raise ValueError(
            f"the candidate tile width ({tile_n}) must be >= next_pow2({name}) "
            f"({topk_pad}), because tl.topk(x, k) requires k <= x.shape[-1]"
        )
    if tile_n < min_tile_n:
        raise ValueError(
            f"the candidate tile width ({tile_n}) must be >= {min_tile_n}: it is "
            "also the N dimension of a tl.dot, and MMA requires N >= 16"
        )
    if tile_n & (tile_n - 1):
        raise ValueError(f"the candidate tile width must be a power of two; got {tile_n}")
    return topk_pad


# ---------------------------------------------------------------------------
# device: packing
# ---------------------------------------------------------------------------


@triton.jit
def mono_f32(x):
    """fp32 -> order-preserving int32, widened to int64.

    ⚠️ **Byte-order independent, and it is worth knowing why.** ``bitcast`` here is a
    *register* reinterpretation, not a memory view, and everything downstream (``<<``,
    ``|``, ``^``, comparisons) is arithmetic defined on values. So nothing in this
    packing depends on endianness -- not because it was handled, but because it never
    touches bytes. 🔴 That property is lost the moment someone reinterprets a tensor
    through memory (``Tensor.view(torch.int16)`` and friends) to save bit-width; do not
    introduce one here.
    """
    b = x.to(tl.int32, bitcast=True)
    return tl.where(b >= 0, b, b ^ SIGN31).to(tl.int64)


@triton.jit
def unmono_i32(b):
    """Inverse of :func:`mono_f32`, on an int32."""
    return tl.where(b >= 0, b, b ^ SIGN31).to(tl.float32, bitcast=True)


@triton.jit
def split_hi_lo(key):
    """Split ``(hi << 32) | lo`` (``lo`` in ``[0, 2^32)``) into ``(hi, lo)``.

    ⚠️ Use this instead of ``key & 0xFFFFFFFF`` (trap 1 in the module docstring):
    an arithmetic shift plus a subtraction recovers both halves with no 32-bit
    literal involved.
    """
    hi = key >> 32
    return hi, key - (hi << 32)


@triton.jit
def pack_score_blk(score, blk, pos=0, POS_BITS: tl.constexpr = 0):
    """(fp32 score, int blk) -> int64 ordered by (score desc, then blk asc).

    With ``POS_BITS > 0`` the low ``POS_BITS`` bits carry an extra payload ``pos`` and
    ``blk`` is shifted up out of the way, so the key becomes
    ``[score : 32][~blk : 32 - POS_BITS][pos : POS_BITS]``.

    🔴 **``pos`` is an inert payload: it never decides a comparison.** That holds for a
    structural reason, not by luck -- a candidate set contains each block id **at most
    once**, so once two keys differ they already differ in the ``blk`` field, above
    ``pos``. It is the same argument :func:`finalize_by_block_id` relies on to park the
    score in its low word.
    ⚠️ Verified exhaustively (228,528 ordered pairs across tied and untied scores, 0
    order flips) before this parameter was introduced. ⚠️ That sweep was a one-off and
    the file it used to cite (``tests/kernels/test_online_topk_pos.py``) has never
    existed in this repo; what *is* pinned lives in
    ``tests/kernels/msa/production/test_block_indexer_bwd.py``
    (``test_carrier_does_not_perturb_the_selection`` for the inertness,
    ``test_capacity_limit_is_finalize_not_pack`` for how far ``pos`` may grow).
    Do **not** widen ``pos`` past the point
    where ``blk`` still fits, and do not move it above ``blk``: either breaks the
    documented "ties go to the smaller block id" rule, which is pinned by
    ``test_ties_are_broken_toward_the_smaller_block_id``.
    """
    # ⚠️ `pos` must be masked to POS_BITS, and dropped entirely when POS_BITS == 0.
    # Without the guard the shifts become no-ops and `| pos` ORs the argmax positions
    # straight into the block-id field: measured as `[3, 2, 0, 0]` -- block 0 twice,
    # which is not even a representable selection. The bug is silent because the
    # corrupted ids are still in range.
    if POS_BITS > 0:
        inv = ((U32 >> POS_BITS) - blk.to(tl.int64)) << POS_BITS
        return (mono_f32(score) << 32) | inv | (pos.to(tl.int64)
                                                & ((1 << POS_BITS) - 1))
    return (mono_f32(score) << 32) | (U32 - blk.to(tl.int64))


# ---------------------------------------------------------------------------
# device: the rolling merge
# ---------------------------------------------------------------------------


@triton.jit
def floor_div(a, b: tl.constexpr):
    """``floor(a / b)`` for a **positive** constexpr ``b``, matching torch's ``//``.

    ⚠️ Triton's ``//`` lowers to ``sdiv``, which **truncates toward zero**, while
    torch's floors; they agree only for ``a >= 0``. A block index derived from a
    possibly-negative position (``seqlen_k < seqlen_q``, or a negative decode
    offset) would then come out as block ``0`` for a token that can see **no**
    block at all -- handing a non-causal block to the attention kernel. That is a
    *supported* configuration pinned by ``test_seqlen_k_shorter_than_seqlen_q``
    (the original bug: 254 mismatching rows at ``S_q=512 / S_k=384``), so do not
    "simplify" this back to ``//``.

    For a power-of-two ``b`` this is one arithmetic right shift, which rounds
    toward negative infinity and so *is* floor division; the constexpr branch folds
    away, leaving PTX identical to a bare shift (2 ``shr``, 0 ``selp`` -- the
    previous select form was 6/2). ⚠️ Relies on ``>>`` being **arithmetic** for
    signed operands; a logical shift would turn negative ``a`` into a large
    positive block id. The non-power-of-two fallback is needed because
    ``block_size`` is not required to be a power of two.
    """
    if b & (b - 1) == 0:
        log_b: tl.constexpr = b.bit_length() - 1
        return a >> log_b
    q = a // b
    return tl.where(a < 0, tl.where(q * b == a, q, q - 1), q)


@triton.jit
def init_running_topk(TILE_M: tl.constexpr, TOPK_PAD: tl.constexpr):
    """All-SENTINEL running state, ``[TILE_M, TOPK_PAD]`` int64."""
    return tl.full((TILE_M, TOPK_PAD), SENTINEL, tl.int64)


@triton.jit
def merge_topk(run, cand, TOPK_PAD: tl.constexpr):
    """Fold a tile of packed candidates into the running top-k.

    Args:
        run: ``[TILE_M, TOPK_PAD]`` int64, descending — the running state.
        cand: ``[TILE_M, TILE_N]`` int64 packed candidates, ``SENTINEL`` where
            invalid. ``TILE_N`` must be a power of two and ``>= TOPK_PAD``.

    Returns:
        The updated ``[TILE_M, TOPK_PAD]`` descending running state.

    ⚠️ Assumes ``run`` and ``cand`` are **disjoint** in block id — true when each
    block is visited by exactly one tile. A block appearing in two tiles could
    occupy two slots.

    Not ``tl.topk(concat(run, cand), TOPK_PAD)``: that discards the fact that
    ``run`` is already sorted and re-sorts it every tile. Counting
    compare-exchanges at ``TOPK_PAD = TILE_N = 32``, the fused call is ~960 against
    ~640 here -- and that ~1.4x is precisely the 17.1% the ablation attributes to
    ``bitonic_merge``.
    """
    tile_top = tl.topk(cand, TOPK_PAD)
    # desc ++ reversed(desc) is bitonic, so elementwise max keeps the top TOPK_PAD
    # (as a bitonic sequence) and bitonic_merge re-sorts it.
    return tl.bitonic_merge(tl.maximum(run, tl.flip(tile_top, 1)), descending=True)


@triton.jit
def finalize_by_block_id(run, TOPK, TOPK_PAD: tl.constexpr,
                         PAD_VAL: tl.constexpr = 0.0,
                         POS_BITS: tl.constexpr = 0):
    """Trim to ``TOPK`` and re-emit in **block-id-descending** order.

    ``TOPK`` is a **runtime scalar** while ``TOPK_PAD`` is ``tl.constexpr``, and the
    asymmetry is deliberate: ``TOPK_PAD`` sizes the register tile (the bitonic primitives
    need a power of two), whereas ``TOPK`` only ever appears as ``slot < TOPK``. Making it
    constexpr forks the compile cache per ``topk`` value for no codegen benefit -- measured
    32 compilations for ``topk=1..32`` against 14 once downgraded.

    Returns ``(value, blk, pos)`` -- fp32
    scores and int32 ids, ``[TILE_M, TOPK_PAD]``, unfilled slots ``(PAD_VAL, -1)``
    forming a suffix. The caller stores only the first ``TOPK`` columns.

    Two subtleties:

    * The trim to ``TOPK`` happens **while still score-ordered** -- trimming after the
        id-sort would drop the lowest block *ids* instead of the lowest *scores*.
    * The re-sort puts ``blk + 1`` in the high word and the score in the low word as
        inert payload (ids are distinct, so the low word never decides a compare). The
        score is biased by ``2^31`` so a negative one cannot pollute the high word, and
        ``SENTINEL -> 0`` sinks below every real entry (``blk + 1 >= 1``).

    ⚠️ **Where ``pos`` rides, and why it cannot ride in the low word.** The re-sort's low
    word is already fully occupied by the biased score, so ``pos`` travels **with**
    ``blk`` in the *high* word: ``[(blk + 1) << POS_BITS | pos]``. Ordering is unaffected
    for the same reason as in :func:`pack_score_blk` -- ``blk`` sits above ``pos``, and a
    candidate set holds each block id at most once, so no two entries can reach ``pos``
    with an equal ``blk``.
    ⚠️ ``POS_BITS`` must equal what :func:`pack_score_blk` was given; a mismatch
    silently reinterprets ``blk``, which is why both are ``tl.constexpr`` and the host
    side derives them from one place.
    """
    slot = tl.arange(0, TOPK_PAD)
    run = tl.where(slot[None, :] < TOPK, run, SENTINEL)

    mono_s, lo = split_hi_lo(run)
    if POS_BITS > 0:
        pos = lo & ((1 << POS_BITS) - 1)
        blk = ((U32 >> POS_BITS) - (lo >> POS_BITS)).to(tl.int32)
        # `pos` joins `blk` in the high word; `blk` still dominates the compare.
        key2 = tl.where(run == SENTINEL, 0,
                        ((((blk + 1).to(tl.int64) << POS_BITS) | pos) << 32)
                        | (mono_s + BIAS31))
    else:
        blk = (U32 - lo).to(tl.int32)
        key2 = tl.where(run == SENTINEL, 0,
                        ((blk + 1).to(tl.int64) << 32) | (mono_s + BIAS31))
    key2 = tl.sort(key2, descending=True)

    hi2, lo2 = split_hi_lo(key2)
    pad = key2 == 0
    out_val = tl.where(pad, PAD_VAL, unmono_i32((lo2 - BIAS31).to(tl.int32)))
    # ⚠️ Always the same arity: Triton rejects a JIT function whose return shape
    # depends on a constexpr branch ("Inconsistent return types"). With POS_BITS == 0
    # `out_pos` is simply zeros and callers ignore it.
    if POS_BITS > 0:
        out_pos = tl.where(pad, 0, hi2 & ((1 << POS_BITS) - 1)).to(tl.int32)
        out_blk = tl.where(pad, -1, (hi2 >> POS_BITS).to(tl.int32) - 1)
    else:
        out_pos = tl.zeros_like(hi2).to(tl.int32)
        out_blk = tl.where(pad, -1, hi2.to(tl.int32) - 1)
    return out_val, out_blk, out_pos


# ---------------------------------------------------------------------------
# torch reference (the tie-break oracle shared by both families' tests)
# ---------------------------------------------------------------------------


def _stable_sort_by(keys, *tensors, descending: bool):
    """Stable-sort ``keys`` along the last dim and apply the permutation to all."""
    perm = keys.sort(dim=-1, descending=descending, stable=True).indices
    return tuple(t.gather(-1, perm) for t in tensors)


def online_topk_ref(scores: torch.Tensor, valid: torch.Tensor, topk: int,
                    pad_value: float = 0.0):
    """Reference top-k with **the kernel's exact tie-break**.

    Both families' tests compare against this rather than ``torch.topk``, whose
    ordering among equal scores is unspecified -- and with bf16 over 128-token
    blocks exact ties are common, which would make the tests flaky rather than
    wrong.

    ⚠️ **Deliberately not a transcription of the kernel's int64 packing.** An
    oracle that packed too would share the *encoding assumption*, so a bug in how
    the contract was conceived (not merely coded) would cancel on both sides.
    Instead the ordering is spelled out as a **radix of stable sorts**,
    least-significant key first::

        1. block id ascending      (the tie-break)
        2. score descending        (the ranking)
        3. validity, valid first   (invalid candidates lose unconditionally)

    Stability means a later pass never disturbs an earlier one, so the result is
    exactly lexicographic ``(valid, score desc, blk asc)`` -- no bit tricks, no
    sentinel, and step 3 does not assume "invalid implies ``-inf``".

    Args:
        scores: ``[..., n_blocks]`` fp32. Values at ``~valid`` are ignored (may be
            anything, including ``-inf``/NaN).
        valid: ``[..., n_blocks]`` bool — which candidates may be selected.
        topk: how many to keep.
        pad_value: value emitted on unfilled slots (``idx == -1``).

    Returns:
        ``(value, blk)``: ``[..., topk]`` fp32 and int32, **block-id descending**,
        padded with ``(pad_value, -1)`` as a suffix.
    """
    if scores.dtype != torch.float32:
        raise ValueError(f"scores must be fp32; got {scores.dtype}")
    n = scores.shape[-1]
    blk = torch.arange(n, device=scores.device, dtype=torch.int64).expand_as(scores)
    blk = blk.contiguous()
    # NaN would make the score sort order-dependent; invalid entries are allowed to
    # hold anything, so neutralize them before they reach a comparison.
    s = torch.where(valid, scores, torch.zeros_like(scores))
    v = valid

    # Radix of stable sorts, least-significant key first.
    blk, s, v = _stable_sort_by(blk, blk, s, v, descending=False)
    blk, s, v = _stable_sort_by(s, blk, s, v, descending=True)
    blk, s, v = _stable_sort_by(v.to(torch.int8), blk, s, v, descending=True)

    # Keep the first `topk`; short rows are padded out to width `topk`.
    keep = min(topk, n)
    blk, s, v = blk[..., :keep], s[..., :keep], v[..., :keep]
    if keep < topk:
        shape = blk.shape[:-1] + (topk - keep,)
        blk = torch.cat([blk, blk.new_zeros(shape)], dim=-1)
        s = torch.cat([s, s.new_zeros(shape)], dim=-1)
        v = torch.cat([v, v.new_zeros(shape, dtype=torch.bool)], dim=-1)

    # Re-emit block-id descending, with the (now trimmed) invalid slots sinking to
    # the tail: sort on the id, but with invalid ids forced below every real one.
    order = torch.where(v, blk, torch.full_like(blk, -1))
    order, s, v = _stable_sort_by(order, order, s, v, descending=True)

    out_blk = torch.where(v, order, torch.full_like(order, -1)).to(torch.int32)
    out_val = torch.where(v, s, torch.full_like(s, pad_value))
    return out_val, out_blk

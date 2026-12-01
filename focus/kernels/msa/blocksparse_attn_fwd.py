"""Warp-specialized sparse SM90 attention forward in CuTe DSL.

A 128-thread producer loads contiguous KV blocks while two consumer warpgroups
perform MMA. Pipeline state persists across work items; mbarrier phases protect
stage reuse. Selected blocks are traversed in descending order, and optional
RiRoPE rotations use the selected-block ordinal and intra-block token position.
LogGate is added before the running row maximum so both output and log-sum-exp
include its contribution.
"""
from typing import Optional

import torch

from ..common._cute_rt import (
    align_for_kernel,
    broadcast_dims,
    compile_kernel,
    copy_utils as q_copy_utils,
    cpasync,
    cute,
    cutlass,
    env_stream,
    layout_utils,
    LayoutEnum,
    pick_cp_cols,
    q_sm90_utils,
    sm90_utils,
    to_cute,
    utils,
)
from ._check_index_protocol import checks_enabled
from ...protocol.selection import (
    check_diagonal_selected_q2k,
    check_q2k_descending,
)
from .sparse_index import build_q_union_work

_KERNEL_CACHE = {}


def _build_ws(m_tile: int, tile_kv: int, head_dim: int, dtype_str: str,
           q_head_per_kv: int, pe: bool = False,
           pe_debug: bool = False, softmax1: bool = False, gate: bool = False):
    """Build the jit entry for one (M tile, KV tile, head_dim, dtype, GQA) config.

    Swizzled layouts and MMAs must be constructed inside the jit/kernel body, so the
    configuration is baked in as Python constants closed over by the kernel.

    Note:
        The KV loop always walks the union **descending**, from the diagonal backwards.
        ⚠️ This used to be a `desc` flag defaulting to ascending, and the flag is gone
        because it bought nothing: an interleaved same-process A/B measured
        **desc/asc = 0.9941-0.9998 across 8 configurations (8/8 never slower)**, i.e. no
        difference beyond the harness's ~0.5% resolution, while costing a **second ~1.3 s
        compile** because it sat in the compile key. Dynamic PE *requires* descending (a
        per-row counter over a descending walk is what yields each token's own
        selected-block ordinal `m`), so ascending was already unreachable whenever PE was
        on -- the flag only ever selected the order for the non-PE path.

        ⚠️ Descending is **not bitwise identical** to ascending (the online-softmax rescale
        sequence differs), so this flip changed the non-PE forward's output at fp-rounding
        scale. Comparisons must use the same block traversal order.

    Note:
        There is deliberately **no** ``u_cap`` parameter. The KV loop is bounded by the
        per-work-item ``union_num`` read from ``mUnionNum[w]``, so nothing about the
        union's size is compile-time. dQ learned this the expensive way: with ``u_cap``
        in the key, 18 calls at *identical shapes* triggered 7 compilations at ~950 ms
        each, because the largest union drifts with the selection's locality.
    """

    DT = {"bfloat16": cutlass.BFloat16, "float16": cutlass.Float16}[dtype_str]
    M, TK, D, G = m_tile, tile_kv, head_dim, q_head_per_kv
    TOK = M // G
    # Keep this path consistent with the variable-length MSA contract.
    PE = pe
    PE_REG = pe
    PE_DEBUG = pe_debug
    # 🔴 **Softmax off by one: one extra virtual logit of value 0, no extra key.**
    #
    # `O = sum_j exp(s_j - lse) V_j` with `lse = log(1 + sum_j exp(s_j))` instead of
    # `log(sum_j exp(s_j))`. The probabilities then sum to *less* than 1, which is the
    # point -- a row with nothing worth attending to can decay towards 0 rather than
    # being forced to spend its full mass on whatever it has ("attention sink" /
    # "quiet attention", Miller 2023).
    #
    # ⚠️ **It reduces to two initial values in the online softmax**, because a logit of
    # 0 is exactly what `row_max = 0.0, row_sum = 1.0` encodes: the running state means
    # "over the keys seen so far", and the virtual logit is simply *seen first*. The
    # rescale, the `exp2`, the epilogue and `lse = m + log(l)` are all untouched -- and
    # `m >= 0` holds thereafter, so the `-inf` guards in the epilogue become dead rather
    # than wrong.
    #
    # 🔴 **The backward needs NO change, and that is a claim worth stating.**
    # `dS = P * (dP - delta)` and `d lse/d s = P` hold identically for the augmented
    # softmax (verified in fp64 against autograd): the extra term contributes no `V` and
    # no `dO`, so it enters *only* through `lse`, which the backward already reads from
    # the forward. Nothing in `blocksparse_attn_bwd.py` or the preprocess is aware of
    # this flag, by construction rather than by oversight.
    SOFTMAX1 = softmax1
    # 🔴 **Log-gate: a per-(token, block) additive bias on the logit.** This is what makes
    # the *selection* trainable end to end -- the indexer's block score enters attention
    # in the log domain, so `d loss / d gate` reaches the indexer without anyone having to
    # differentiate the discrete top-k.
    #
    # 🔴 **It is indexed by the token's own `q2k` slot, and that index is `row_pe` --
    # already computed, for free.** The gate arrives **sparse**,
    # `[kv_head_num, total_q, topk]` aligned to `q2k`'s slots, because a dense
    # `[.., .., kv_block_num]` one is `O(S**2/block_size)` (1 GB at S=131072 vs 16 MB).
    # A sparse tensor cannot be indexed by block id, so the kernel needs "which slot did
    # *this token* use for *this block*" -- which is exactly the dynamic-PE ordinal, since
    # `q2k` rows are sorted descending from the diagonal. ⇒ `GATE` turns the `row_pe`
    # counter on whether or not PE itself is on (`PE` below), and nothing else is shared.
    #
    # ⚠️ **The gate and dynamic PE are orthogonal *features* that happen to share one
    # mechanism, and the distinction matters.** They share the per-row ordinal counter and
    # nothing else -- no operand, no angle, no smem, no traffic. But they consume it for
    # different purposes, and consequently need different guarantees from it:
    #
    #   * **PE** uses the ordinal as an absolute **angle** (`m * block_size`), so it needs
    #     slot 0 to *be* the diagonal -- shift the origin and every position shifts.
    #   * **the gate** uses it only as a **lookup index**, so all it needs is that slot `m`
    #     and the block being processed correspond. Where the row starts is irrelevant.
    #
    # ⇒ the gate requires `check_q2k_descending` but **not** the diagonal, and both halves
    # are measured rather than argued (see the host wrapper). Either feature works with the
    # other off; the only code-level coupling is the `PE or GATE` condition below.
    GATE = gate
    LOG2E = 1.4426950408889634
    LN2 = 0.6931471805599453
    # Elements moved per vectorized load (16B = 8 bf16), matching FA4's
    # `universal_copy_bits = 128`. A non-divisible `D` would **silently drop the tail
    # columns**, so fall back to scalar; head_dim in {64, 96, 128} is always divisible
    # by 8, this branch only guards odd head dims.
    VEC = 8 if D % 8 == 0 else 1
    # 🔴 **`head_dim = 96` used to produce a silently wrong answer on this path.**
    # Measured against the dense-causal reference at `D=96`: `rel err 1.5` (i.e. the
    # output is nonsense), where `D=64` and `D=128` give 2.0e-3. It **did not raise** --
    # the kernel ran to completion and returned finite values.
    #
    # Cause: the async copy's thread layout must account for every thread *and* tile the
    # `(TK, D)` block exactly. The naive `(thread_num // (D // VEC), D // VEC)` gives
    # `(256 // 12, 12)` = `(21, 12)` = **252 threads, not 256** at D=96 -- idiom 15f lists
    # that as a *silently wrong* partition.
    #
    # ⚠️ **Nothing crashes.** An earlier note claimed dQ hit a hard
    # `CUDA error: misaligned address` here; that was wrong and is corrected. Both kernels
    # failed this the same way -- quietly.
    #
    # ⚠️ It was **latent and untested**: `validate_sm90` accepts head_dim 96, so it is
    # reachable from the public API, but no forward test parametrized it -- the whole
    # `test_cute_fwd.py` grid is D=128. It surfaced only because dQ *is* tested at 96.
    #
    # ⚠️ **Fixed by generalizing the layout, not by refusing D=96.** An intermediate
    # version asserted instead; that was the wrong call, because a valid layout exists
    # (`(64, 4)` at D=96) and the alternative -- dQ's scalar fallback -- measured
    # **2.35-3.49x slower**. See `_cute_rt.pick_cp_cols` for the three
    # divisibility conditions and the measurements. Pinned by
    # `test_cute_fwd.py::test_head_dim_96_matches_reference`.
    # 🔴 The K/V copy belongs to the **producer** now: 128 threads, not the consumers' 256.
    CP_COLS = pick_cp_cols(D // VEC, 128, tile_kv)
    assert CP_COLS is not None, (
        f"no valid cp.async thread layout for head_dim={D}, m_tile={m_tile}, "
        f"tile_kv={tile_kv} -- see _cute_rt.pick_cp_cols")
    # K/V stages: block u+1 is loaded while block u computes.
    #
    # ⚠️ **`STAGE` depends on whether dynamic PE is on, and the two want opposite values.**
    # Measured over 120 configurations x 2 load models (bitwise identical either way, so
    # this is purely a perf choice):
    #
    #   PE off: STAGE=3 is *slower* in **120/120** (median 1.009x, up to 1.033x)
    #   PE on:  STAGE=3 is *faster* in **119/120** (median 0.988x, down to 0.977x)
    #
    # Aggregated over the grid: STAGE=3 buys 1.30% with PE and loses 0.96% without it. So
    # neither value dominates and the honest answer is to pick per path. `STAGE` is a
    # `_build` argument and PE is already in the compile key, so this costs nothing.
    #
    # **Why the flip** (interpretation, not measured): PE drives registers to the 255 ceiling
    # (design doc section 5.2 e2), which shortens the window in which the compiler can keep
    # loads in flight; a third smem stage restores some of that overlap. Without PE there is
    # register headroom already, and the extra stage only adds smem pressure. This is
    # consistent with section 2.24 -- cp.async's win is the wide async load, not the overlap
    # (removing prefetching *entirely* costs only 1.5-7.7%), so the third stage was never
    # worth much in either direction, which is why both effects are ~1%.
    #
    # smem budget against H20's **227 KB** opt-in limit
    # (`shared_memory_per_block_optin` = 232448 B), including PE's 1.5 KB of tables:
    #
    #   STAGE=3 -> 225.5 KB, 1.5 KB spare      <- fits, but nothing more will
    #   STAGE=2 -> 161.5 KB, 65.5 KB spare
    #
    # ⚠️ The old comment here was wrong twice: it claimed "192 KB (sQ + sP + ...)" and
    # "STAGE=3 needs 256 KB", but `sP` was deleted when `P` moved to registers (`2355792`)
    # and `STAGE` was in fact already 3.
    #
    # ⚠️ **If anything else ever needs staging, STAGE=3 is the first thing to give up** --
    # 1.5 KB of headroom is not enough for a second buffer of anything, and the measured
    # cost of dropping to 2 is ~1%.
    STAGE = 3 if pe else 2
    # ------------------------------- WS layout -------------------------------
    # 🔴 `producer [0, 128) | consumer [128, 128 + CONS_THREADS)` -- **producer FIRST**,
    # copying FA4; see the module docstring for why the backward's "consumer first" rule
    # does not carry over. ⚠️ New names only; **nothing above is reordered** (in the
    # backward, moving a constant's definition site changed behaviour without changing its
    # value, and cost a full round).
    CONS_THREADS = m_tile // 64 * 128
    PROD_THREADS = 128
    ALL_THREADS = CONS_THREADS + PROD_THREADS
    # 🔴 **The register budget -- the second half of warp specialization, and the reason
    # `PE` was 0.94-0.98x (i.e. *slower*) before this was wired in.**
    #
    # Two separate ceilings, and confusing them wasted a round in the backward:
    #  * **static**, `65536 / ALL_THREADS` = `65536 / 384` = **170**. Set at compile time by
    #    the CTA's width; `setmaxregister` cannot raise it.
    #  * **dynamic**, `sum(per-warpgroup limit) <= 512`, independent of CTA size. This is
    #    what `setmaxregister` redistributes.
    #
    # The producer only holds copy descriptors and a loop counter, so it gives its share
    # back to the two consumer warpgroups, which want ~216 with PE:
    #
    #   PROD 24 + 2 x CONS 244 = 512   <- but 244 > the 170 static ceiling, so it binds
    #
    # ⚠️ **Both ceilings apply at once; the effective limit is the min.** Measured here
    # with no `setmaxregister` at all: 166 reg/thread, and with PE **278.9 M local-load +
    # 145.0 M local-store spill sectors** (PE off spills exactly 0). That spill is the
    # entire PE regression -- the non-WS kernel at 256 threads gets 190 registers and does
    # not spill.
    PROD_REGS = 24                       # floor is 24, granularity 8 (`_cute_rt` idiom)
    CONS_REGS = ((512 - PROD_REGS) // 2) // 8 * 8
    # One barrier id per pipeline stage: with a single id per direction, "stage 1 ready" is
    # indistinguishable from "stage 0 ready" and the pipeline collapses to lockstep.
    #
    # ⚠️ **`BAR_KV_*` are vestigial and deliberately left unused.** The KV handshake is an
    # **mbarrier** (`PipelineCpAsync`), not a named barrier -- see the `mbar_kv` note in
    # `SharedStorage` for why named barriers cannot express it at all. Only `BAR_CONS`
    # (a consumers-only rendezvous, 256 threads) is live.
    BAR_CONS = 1                          # consumers-only rendezvous
    # Thread layout for the async copy. Must be a Python constant --
    # `cute.arch.block_dim()` is a runtime value and cannot size a layout.
    # 🔴 **The K/V copy's thread layout must be sized to the PRODUCER, not the CTA.**
    # `CP_COLS` above was already recomputed against 128; this is the other half of the
    # same change, and leaving it at `M // 64 * 128` (= 256) is silently wrong: the
    # `(256 // CP_COLS, CP_COLS)` layout assigns fragments to 256 slices while only 128
    # threads ever run the copy, so **half of every K/V tile is never written** and the
    # GEMM reduces over whatever the previous stage left there. Nothing raises -- see the
    # `pick_cp_cols` note on how this exact class of mistake behaves at `head_dim = 96`.
    thread_num_c = 128
    # Both S operands are stored (row, dim) with dim contiguous, i.e. K-major, so both
    # take ROW_MAJOR. That makes the A and B fragment K-modes agree, which is what
    # `cute.gemm` checks; a COL_MAJOR B gives a flat K mode that does not match A's.
    LA = LayoutEnum.ROW_MAJOR      # Q, P: (M, K) with K contiguous
    LB = LayoutEnum.ROW_MAJOR      # K: (N, K) with K contiguous -> K-major
    MA = LA.sm90_mma_major_mode()
    MB = LB.sm90_mma_major_mode()
    # V's PV GEMM needs `C = P(M,TK) @ V(TK,D)`, i.e. N=D, K=TK, and WGMMA requires the
    # B operand **transposed** -- storing V as (TK, D) row-major and feeding it directly
    # is not merely slower, it is **wrong** (measured rel 1.4e0 versus 1.4e-7).
    #
    # But storing it *physically* transposed, `sV[(c, r)] = mV[(r, c)]`, has two costs:
    # a warp's 32 lanes write 32 **different** smem rows (bank conflicts), and it rules
    # out `cp.async` entirely, which cannot transpose. So V uses the same trick B11a
    # applied to dQ's K: store it **contiguously** as (TK, D) with the
    # `major_mode_size` override, then hand WGMMA a `transpose_view` -- the same bytes
    # reinterpreted, zero data movement. Verified equal to the physical transpose
    # (rel 1.43e-7 both ways).
    MV = LayoutEnum.COL_MAJOR.sm90_mma_major_mode()

    @cute.kernel
    def fwd_ws_kernel(
        # Q: (total_q, q_head_num, head_dim); K/V: (total_k, kv_head_num, head_dim)
        mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor,
        mO: cute.Tensor,                  # (total_q, q_head_num, head_dim), out dtype
        # ⚠️ **`(q_head_num, total_q)` fp32, transposed relative to `mO`** -- that is the
        # layout the backward kernels read (`mLSE[(q_head_idx, row)]`) and the one
        # `msa_fwd_kv` emits, so the three agree and no transpose is needed between them.
        #
        # Always written, never optional in the kernel: gating it would put a bool in the
        # compile key and buy a second ~950 ms compile for a store measured in the noise.
        mLse: cute.Tensor,
        # `(head_dim // 2,)` fp32 RoPE inverse frequencies, for the dynamic-PE path.
        # ⚠️ **fp32 is a contract** -- a bf16 table has already lost ~16 mantissa bits and
        # upcasting only pads zeros; :func:`~focus.reference.msa.intra_block_rope.rotate_intra_block`
        # rejects it on the host. Read straight from gmem (one scalar per register, `kk`-hoisted): 256 B
        # total, so it sits in L1/L2 permanently and needs no smem staging. This is what
        # FlashInfer does -- it keeps only the frequencies, never a cos/sin table.
        mInvFreq: cute.Tensor,
        # `(q_head_num, total_q, PE_DBG_CAP)` int32, **debug only** (`PE_DEBUG`): the
        # per-row ordinal `m` this kernel assigned to each block a token selected, written
        # at index = the token's own slot. Exists so `row_m` can be checked against a
        # host-computed `m` *before* any rotation is wired in -- verifying the counter and
        # the rotation at once would leave a failure ambiguous. Not allocated when off.
        mPeDbg: cute.Tensor,
        # `(kv_head_num, total_q, topk)` fp32 **log-gate**, aligned to `q2k`'s slots: entry
        # `[h, t, m]` biases the logit of every key in the block `q2k[h, t, m]`.
        #
        # 🔴 **Sparse and slot-indexed, not block-indexed.** A dense
        # `(.., .., kv_block_num)` gate is `O(S**2/block_size)`; this mirrors `q2k`'s own
        # layout, so the index is the token's `q2k` slot -- i.e. `row_pe`. Shared across
        # the GQA group for the same reason `q2k` is.
        #
        # ⚠️ Like `mInvFreq`, when `GATE` is off this is a **slice of another tensor** and
        # safety rests entirely on `const_expr(GATE)` compiling the reads away.
        mGate: cute.Tensor,
        mCuQ: cute.Tensor, mCuK: cute.Tensor,     # (seq_num + 1,) int32
        mWorkCoord: cute.Tensor,          # (work_num, 3) int32: (kv_head_idx,
                                          #   seq_idx, tok_lo). Shape-only -- reusable.
        mUnionNum: cute.Tensor,           # (work_num,) int32: the KV loop bound
        mWorkBlk: cute.Tensor,            # (work_num, u_cap) int32, ascending,
                                          #   -1 padded, prefix left-packed
        mWorkBitmask: cute.Tensor,        # (work_num, TOK, bit_word_num) int32 --
                                          #   token t selects union slot u?
        # ⚠️ **A `[1]` int32 tensor holding the number of *valid* work items** -- not
        # `mWorkCoord.shape[0]`, and deliberately **not** a `cutlass.Int32` scalar.
        #
        # The work tensors are allocated to a static upper bound and carry padding rows.
        # Bounding the loop is the *only* safe guard. The hazard is identical to dQ's and
        # just as silent: a padding row aimed at a *real* tile with `union_num == 0` runs
        # the epilogue anyway and **stores** -- here that means writing 0 over a real
        # output (in dQ it zeroed 64 tokens of gradient, max|diff| 1.27e3, nothing
        # raised). The store's `t < seqlen_q` test only saves you when the padding points
        # *past* a sequence, which is an invariant on the builder, not a guarantee here.
        # Pinned by `test_fwd_ignores_padding_work_items`.
        #
        # **It is a tensor so the work tables can have a static shape.** The exact count
        # is a ragged `sum(ceil(seqlen_s / TOK))` living on the device; `cutlass.Int32(x)`
        # would need `x` on the host, forcing the *shape* to be exact too -- and a shape
        # that varies with the data cannot be replayed from a CUDA graph. Within one
        # inference bucket `(total_q, seq_num)` it does vary (measured: 1024 / 1027 / 1025
        # for the same bucket, static cap 1028). **This is the forward, i.e. the
        # inference path, so that argument is load-bearing here rather than hypothetical.**
        # See `build_q_union_work`.
        mValidWorkNum: cute.Tensor,
        sm_scale: cutlass.Float32,
        storage_t: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        cta_num = cute.arch.grid_dim()[0]
        # ⚠️ **Not `block_dim()`** -- that is now `ALL_THREADS`. Every `range(tidx, N,
        # thread_num)` loop below belongs to the consumers, which are still `CONS_THREADS`
        # wide; taking it from `block_dim` would stride past elements.
        thread_num = CONS_THREADS
        # 🔴 **Producer FIRST (`tidx < 128`), exactly like FA4's forward**
        # (`flash_fwd_sm90.py:585`: `if warp_idx < 4:  # Producer`, and the consumer then
        # does `tidx = tidx - 128` at `:614`).
        #
        # ⚠️ I previously put the consumer first, carrying over "consumer must lead" from
        # the backward's WS. **That rule was conditional and I generalised it wrongly**: the
        # backward's illegal instruction came from a producer whose size was *not* a
        # multiple of 128, which split a warpgroup between roles. A producer of exactly 128
        # at the front is fine -- and putting it there is what lets the consumer keep a
        # 0-based `tidx`, so every existing `range(tidx, ..., thread_num)` and every MMA
        # slice in the (unmodified) consumer body stays correct.
        is_producer = tidx < PROD_THREADS
        ptidx = tidx                       # producer is already 0-based
        # ⚠️ **Clamped, not just shifted.** A bare `tidx - 128` is *negative* in the
        # producer, and `tidx` is read before the role split by things that are not pure
        # arithmetic: the `PE_REG` prologue does `mInvFreq[tAcQ[...][1]]`, a **gmem read**
        # at a coordinate derived from `tidx`. A negative slice there is an out-of-bounds
        # read, not a harmless unused value. Clamping makes the producer alias consumer
        # thread 0, whose reads are in range; nothing it computes is ever used.
        tidx = cutlass.max(tidx - PROD_THREADS, 0)   # consumer rebase, mirroring FA4

        scale_log2 = sm_scale * LOG2E   # sm_scale / ln2, for exp2
        # The gate is an **unscaled** logit bias, but `acc_s` holds the raw (pre-scale)
        # logit -- so the gate is divided by `sm_scale` on the way in. See the read site.
        inv_sm_scale = 1.0 / sm_scale

        q_staged = sm90_utils.make_smem_layout_a(LA, (M, TK, D), DT, 1)
        k_staged = q_sm90_utils.make_smem_layout(
            DT, LB, (TK, D), stage=STAGE, major_mode_size=D // (M // 64))
        # V is stored **contiguously** as (TK, D) and transposed by a *view*, not by the
        # store. `major_mode_size` is what makes one swizzled tile legal as a WGMMA
        # operand in the transposed direction; `cutlass.utils.hopper_helpers` does not
        # accept that argument -- only quack's version does. Same idiom as dQ's K
        # (`_cute_rt.py` idiom 16).
        v_staged = q_sm90_utils.make_smem_layout(
            DT, LB, (TK, D), stage=STAGE, major_mode_size=D // (M // 64))

        # **Q's A operand comes from registers when dynamic PE is on** -- the rotation has
        # to happen *before* the QK GEMM, and doing it on the register fragment costs zero
        # smem traffic. With PE off the operand stays in smem, which is strictly cheaper
        # (see the `q_s2r` note below for the measured cost of RMEM).
        qk_mma = sm90_utils.make_trivial_tiled_mma(
            DT, DT, MA, MB, cutlass.Float32,
            atom_layout_mnk=(M // 64, 1, 1), tiler_mn=(64, TK),
            a_source=(cute.nvgpu.warpgroup.OperandSource.RMEM if PE_REG
                      else cute.nvgpu.warpgroup.OperandSource.SMEM))
        # **P comes from registers, not smem** (`a_source=RMEM`). The round trip
        # acc_s -> sP -> WGMMA was 7.9-9.3% of the mainloop, and it also cost 32 KB of
        # smem. This is FA4's default on SM90 (`mma_pv_is_rs=True`,
        # `flash_fwd_sm90.py:57`), not an exotic path.
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            DT, DT, MA, MV, cutlass.Float32,
            atom_layout_mnk=(M // 64, 1, 1), tiler_mn=(64, D),
            a_source=cute.nvgpu.warpgroup.OperandSource.RMEM)

        # 128-bit async global->smem copy. Verified to write a **swizzled** WGMMA tile
        # correctly (rel 1.42e-7 vs the scalar store) -- that was the open risk, since
        # `_cute_rt.py` idiom 16's warning about transposed destinations reads as if
        # swizzle itself were the problem. It is not; only a transposed *store* is, which
        # is why V goes in contiguously and is transposed by a view.
        #
        # The TiledCopy must be built inside the kernel (MLIR context), see idiom 15c.
        cp_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            DT, num_bits_per_copy=128)
        cp_tiled = cute.make_tiled_copy_tv(
            cp_atom,
            cute.make_ordered_layout((thread_num_c // CP_COLS, CP_COLS),
                                     order=(1, 0)),
            cute.make_layout((1, VEC)))
        # 🔴 **Sliced by `ptidx` (the producer-local id), and this belongs to the same
        # change-set as `CP_COLS` and `thread_num_c` above -- all three describe the K/V
        # copy's thread geometry and all three must say "128 producer threads".**
        #
        # ⚠️ **Two individually-correct edits here can be wrong in combination**, and both
        # halves of that were paid for:
        #   * switching to `ptidx` *before* the loads moved into the producer branch made
        #     every consumer thread take a producer slice, so most of K/V never arrived.
        #     (`get_slice(ptidx if is_producer else 0)` is worse still: all 256 copy the
        #     same fragment.) Bisection took four steps -- the pure-rename copy passed
        #     47/47, `CP_COLS` alone passed, `thread_num` alone passed, the three together
        #     failed.
        #   * updating `CP_COLS` and `cp_thr` but leaving `thread_num_c` at 256 left half
        #     of every K/V tile unwritten. **Silently** -- see the `thread_num_c` note.
        #
        # ⇒ If you change one of the three, check the other two. `ptidx` is the raw `tidx`
        # (the producer occupies `[0, 128)`), so it is already 0-based; consumers never
        # execute the branch that uses this slice.
        cp_thr = cp_tiled.get_slice(ptidx)

        smem = utils.SmemAllocator()
        storage = smem.allocate(storage_t)

        # 🔴 **KV pipeline on mbarrier, not named barriers** -- see the `mbar_kv` note.
        # `producer_acquire` does not block on the consumer's *compute*, only on the stage
        # actually being free, which is what lets the producer run `STAGE` blocks ahead.
        kv_pipe = cutlass.pipeline.PipelineCpAsync.create(
            barrier_storage=storage.mbar_kv.data_ptr(),
            num_stages=STAGE,
            producer_group=cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, PROD_THREADS),
            consumer_group=cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, CONS_THREADS),
        )
        sQ = storage.sQ.get_tensor(q_staged.outer, swizzle=q_staged.inner)
        # sK/sVc carry a trailing PIPE mode of extent STAGE. `sVc` is the contiguous
        # tile the loads write; the transposed view is taken per stage in the loop.
        sK = storage.sK.get_tensor(k_staged.outer, swizzle=k_staged.inner)
        sVc = storage.sV.get_tensor(v_staged.outer, swizzle=v_staged.inner)

        thr_qk = qk_mma.get_slice(tidx)
        thr_pv = pv_mma.get_slice(tidx)
        # Index the single smem stage off each fragment: the staged layout leaves a
        # trailing PIPE mode that the accumulator does not have, and `cute.gemm` checks
        # A/B/D mode agreement.
        if cutlass.const_expr(PE_REG):
            # 🔴 **Q's A operand is reloaded from `sQ` into registers on *every* union
            # block, and that is mandatory, not a choice.** WGMMA **consumes** its RMEM A
            # registers: one `cute.gemm` per load is correct, the second reads clobbered
            # values. Isolated in a minimal WGMMA GEMM (max|err| 47) and confirmed here by
            # the error pattern -- a tile with `union_num == 1` came out right at 7.7e-3
            # while `union_num == 2` was wrong at 0.41.
            #
            # ⚠️ **Design doc section 5.1 recorded this as an unresolved *race* ("S>=2048
            # gives 10 different results in 10 runs") and its +2.8-6.2% figure assumed Q
            # was loaded once per work item.** Both are wrong: the answer is deterministic,
            # and the "load once" premise is unavailable. The instability was section
            # 2.24's `cp_async_wait_group` race, fixed in `22f9f5d` -- *after* those probes
            # ran, which is why they were never revisited.
            #
            # For PE the reload is no loss: each block needs a *different* rotation angle
            # anyway, so a fresh copy of the un-rotated Q is exactly what is wanted. It is
            # also numerically better than rotating incrementally -- rotating from pristine
            # is one bf16 rounding per block instead of up to `topk` accumulated ones.
            #
            # ⚠️ Two traps in the load itself, both silent:
            #   1. It needs an `ldmatrix` s2r copy. `make_fragment_A(partition_A(sQ))`
            #      returns a WGMMA *descriptor* under RMEM, not a data tensor (`.load()`
            #      raises "doesn't support load and store"), and `autovec_copy` on an
            #      rmem->rmem pair fails IR verification (256-bit alignment).
            #   2. `make_fragment_A` **allocates a new tensor**, so the copy must target
            #      the fragment, not the rmem tensor passed in -- printing both shows
            #      different addresses.
            q_s2r, _, _ = q_copy_utils.get_smem_load_A(qk_mma, sQ, tidx,
                                                       with_dst_tensor=True)
            tSrQ = thr_qk.make_fragment_A(
                cute.make_rmem_tensor(thr_qk.partition_shape_A((M, D)), DT))
            # Coordinates of the A fragment, so the rotation knows each register's
            # (row, k). Verified that the A fragment's value-mode 1 selects the **same
            # row** as `acc_s`'s `r` (0 disagreements over all 512 (thread, mode) pairs),
            # which is what makes `row_pe[r]` the right angle to apply here.
            tAcQ = thr_qk.partition_A(cute.make_identity_tensor((M, D)))
            rQlive = thr_qk.make_fragment_A(
                cute.make_rmem_tensor(thr_qk.partition_shape_A((M, D)), DT))
            # Value-mode extents of the A fragment `((v0, row, v2), 1, kk)`. Mode 1 is the
            # row (verified to match `acc_s`'s `r`); `kk` walks D in steps that put the
            # rotate_half partner at `kk + NKK_A // 2`.
            NV0_A = cute.size(tSrQ, mode=[0, 0])
            NV2_A = cute.size(tSrQ, mode=[0, 2])
            NKK_A = cute.size(tSrQ, mode=[2])
            # ⚠️ **`inv_freq` is hoisted into registers once per CTA, not read per
            # register per block.** Reading `mInvFreq[d]` inside the rotation loop is a
            # gmem load in the innermost position -- 32 per thread per union block. This is
            # FlashInfer's `local_rope_freq[NUM_MMA_D_QK/2][4]` (`prefill.cuh:2215`): the
            # frequency a lane needs depends only on `(v0, v2, kk)`, all `range_constexpr`,
            # so the array is **statically indexed** and does not spill.
            #
            # ⚠️ This is the distinction design doc section 5.1's probe v3 missed. It
            # measured a register cos/sin table at **+194%** and concluded "register tables
            # spill"; the actual cause was that it indexed by a *runtime* value
            # (`i % (D//2)`). Static indexing is fine -- and it is why no smem table is
            # needed at all.
            NFRQ = NV0_A * NV2_A * (NKK_A // 2)
            rFrq = cute.make_rmem_tensor(cute.make_layout((NFRQ,)), cutlass.Float32)
            # Q3 probe: constant-delta cos/sin, computed once per CTA instead of per block.
            rCos = cute.make_rmem_tensor(cute.make_layout((NFRQ,)), cutlass.Float32)
            rSin = cute.make_rmem_tensor(cute.make_layout((NFRQ,)), cutlass.Float32)
        else:
            tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))[None, None, None, 0]
        # A-operand fragment lives in registers; it is filled from `acc_s` each
        # iteration via `reshape_acc_to_frgA` (the accumulator's C layout reinterpreted
        # as WGMMA's A layout).
        tOrP = thr_pv.make_fragment_A(
            cute.make_rmem_tensor(thr_pv.partition_shape_A((M, TK)), DT))
        # K/V fragments are per-stage, so they are built inside the union loop from
        # `sK[..., st]`. `sVc[..., st]` has no PIPE mode after slicing, hence no
        # trailing `[..., 0]` on its fragment.

        if cutlass.const_expr(PE_REG):
            for v0 in cutlass.range_constexpr(NV0_A):
                for v2 in cutlass.range_constexpr(NV2_A):
                    for kk in cutlass.range_constexpr(NKK_A // 2):
                        fi = (v0 * NV2_A + v2) * (NKK_A // 2) + kk
                        rFrq[fi] = mInvFreq[tAcQ[((v0, 0, v2), 0, kk)][1]]
                        _a = cutlass.Float32(TK) * rFrq[fi]
                        rCos[fi] = cute.math.cos(_a, fastmath=True)
                        rSin[fi] = cute.math.sin(_a, fastmath=True)

        acc_o = cute.make_rmem_tensor(thr_pv.partition_shape_C((M, D)), cutlass.Float32)

        # element -> (row, col), so masking/reductions need no TV-layout algebra
        tScS = thr_qk.partition_C(cute.make_identity_tensor((M, TK)))
        tOcO = thr_pv.partition_C(cute.make_identity_tensor((M, D)))
        n_s = cute.size(tScS)
        # value-mode extents of the ((v0, row, v2), 1, 1) accumulators
        NV0 = cute.size(acc_o, mode=[0, 0])
        NROW = cute.size(acc_o, mode=[0, 1])
        NV2_O = cute.size(acc_o, mode=[0, 2])

        # Softmax state is per ROW, not per element: the accumulator's value mode is
        # (NV0, NROW, NV2) and only the middle index selects the row. A row is one
        # (token, head) pair under the GQA packing, which is exactly the granularity
        # softmax needs -- so packing changes the row *mapping*, not this structure.
        row_max = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Float32)
        row_sum = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Float32)
        corr_s = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Float32)
        # Per-row mask state, hoisted out of the per-element loop -- see the mask section
        # in the mainloop for the measurement that motivated this.
        row_tok = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Int32)
        row_sel = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Boolean)
        # 🔴 **The per-row dynamic-PE ordinal, and the whole reason Q-outer can do PE.**
        #
        # `m` is "this is the `m`-th block *this token* selected, counting back from its
        # own diagonal". Design doc section 5.1 declared Q-outer incompatible because the
        # union destroys "PE ordinal == union slot": one block genuinely has several `m`
        # values across the tile's tokens (measured: only 64.5% / 40.1% / 42.8% of blocks
        # have a unique `m`, up to 6 distinct). That is true -- and it does not matter,
        # because **`m` never has to be materialized per block.** Walk the union
        # descending (which this kernel always does) and count, per row, how many selected
        # blocks have been seen:
        # that counter *is* that token's own ordinal, independent of what any other token
        # in the tile selected.
        #
        # It is free: `row_sel[r]` is already computed in the mask section (section 2.22's
        # hoist), so this adds one register and one increment per row per block, no gmem
        # traffic and no new table.
        row_m = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Int32)
        # `row_m` is the *running count*; `row_pe` is the ordinal of the block currently
        # being processed (i.e. the count before this block's increment). Two registers
        # rather than one because the rotation needs "this block's `m`" while the counter
        # has to keep advancing.
        row_pe = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Int32)
        # The log-gate for the block currently being processed, one scalar per row.
        # Allocated unconditionally (a `(NROW,)` fp32 register file is 2 registers) so the
        # read site needs no `const_expr` around the *declaration*; every **use** is
        # inside `const_expr(GATE)`, so with the gate off nothing reads it and the
        # compiler retires it.
        row_gate = cute.make_rmem_tensor(cute.make_layout((NROW,)), cutlass.Float32)

        # --- persistent work loop -------------------------------------------------
        # Work is assigned by grid-stride round robin (start at `cta`, stride `cta_num`)
        # rather than pulled from an atomic counter. Measured for dQ over the same table:
        # the per-CTA totals land within 1.3-3.8% of the mean even though the per-item
        # cost spans 15.6x, because cost grows monotonically with the index and dealing
        # cards is near-optimal for that shape. Physically reordering heaviest-first
        # measured 0.998-1.004x (design doc section 2.17).
        valid_work_num = mValidWorkNum[0]
        # ============================== PRODUCER ==============================
        # 🔴 Mirrors FA4's forward (`flash_fwd_sm90.py:585-606`): the producer is the FIRST
        # warpgroup and does nothing but load. Our K/V blocks are a **gather over the union**
        # (`mWorkBlk[w, slot]`) rather than a contiguous range, and TMA cannot express that
        # here, so the copy is `cp.async` across all 128 producer threads -- FA4 takes the
        # same branch whenever `use_tma_KV` is false (`:670-672`: "cp_async: all warps load").
        if is_producer:
            # 🔴 Hand the producer's register share to the consumers. Legal here because
            # `setmaxregister` acts on a whole warpgroup and `PROD_THREADS` is exactly 128.
            cute.arch.setmaxregister_decrease(PROD_REGS)
            # 🔴 **The pipeline state is created ONCE, outside the work loop** -- exactly
            # where FA4 puts it (`flash_fwd_sm90.py:676`, before `while
            # work_tile.is_valid_tile`). It is **not** per work item.
            #
            # ⚠️ This is the bug that produced `|O| = 0` and survived six rounds of
            # debugging. `PipelineState` is `(index, phase)`, and the phase bit flips only
            # when `index` wraps past `STAGE`. Re-creating it per work item resets both to
            # `(0, 1)` while the *hardware* mbarriers keep whatever phase the previous work
            # item's `union_num` left them in. They agree only when `union_num % STAGE == 0`
            # -- for every other union size the producer then waits on the phase the
            # consumer already consumed, and the two sides sit on opposite parities forever.
            # It looks correct in a per-work-item arrive/wait audit, which is why counting
            # never found it.
            pstate = cutlass.pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Producer, STAGE)
            for w in cutlass.range(cta, valid_work_num, cta_num, unroll=1):
                kv_head_idx = mWorkCoord[(w, 0)]
                seq_idx = mWorkCoord[(w, 1)]

                bos_k = mCuK[seq_idx]
                seqlen_k = mCuK[seq_idx + 1] - bos_k

                union_num = mUnionNum[w]
                for u in cutlass.range(0, union_num, 1, unroll=1):
                    # Blocks only until this stage is free -- NOT until the consumer has
                    # finished computing, which is the whole point.
                    kv_pipe.producer_acquire(pstate)
                    # 🔴 **`pstate.index`, not `u % STAGE`.** They coincide only while the
                    # state starts at 0 each work item -- i.e. only under the bug above.
                    # The stage a `producer_acquire` reserved is the state's own index, and
                    # writing anywhere else races the consumer.
                    st = pstate.index
                    slot_n = union_num - 1 - u
                    k_lo_n = mWorkBlk[(w, slot_n)] * TK
                    tKs_n = cp_thr.partition_D(sK[None, None, st])
                    tVs_n = cp_thr.partition_D(sVc[None, None, st])
                    tCc_n = cp_thr.partition_S(cute.make_identity_tensor((TK, D)))
                    for mm in cutlass.range_constexpr(cute.size(tKs_n, mode=[1])):
                        for kk in cutlass.range_constexpr(cute.size(tKs_n, mode=[2])):
                            rr = tCc_n[0, mm, kk][0]
                            cc = tCc_n[0, mm, kk][1]
                            inb = (k_lo_n + rr) < seqlen_k
                            dK_n = tKs_n[None, mm, kk]
                            dV_n = tVs_n[None, mm, kk]
                            # OOB rows must be **zeroed**, and `pred` only *skips* the copy --
                            # it leaves whatever the previous occupant of this stage wrote. K's
                            # rows are the reduction dim of Q@K.T, so stale bytes get summed in
                            # and no downstream mask removes them. Zero explicitly instead of
                            # predicating: correctness first, and OOB rows are rare (only the
                            # last block of a sequence).
                            if inb:
                                # `iterator + offset` degrades the compiler's alignment knowledge
                                # to the element size (2B), but a 128b cp.async atom requires 16B.
                                # **Both** the gmem and smem side need it stated explicitly.
                                gpK = cute.make_ptr(
                                    DT, (mK.iterator + mK.layout((bos_k + k_lo_n + rr, kv_head_idx, cc))).toint(),
                                    cute.AddressSpace.gmem, assumed_align=16)
                                gpV = cute.make_ptr(
                                    DT, (mV.iterator + mV.layout((bos_k + k_lo_n + rr, kv_head_idx, cc))).toint(),
                                    cute.AddressSpace.gmem, assumed_align=16)
                                cute.copy(cp_tiled, cute.make_tensor(gpK, dK_n.layout),
                                          cute.make_tensor(dK_n.iterator.align(16), dK_n.layout))
                                cute.copy(cp_tiled, cute.make_tensor(gpV, dV_n.layout),
                                          cute.make_tensor(dV_n.iterator.align(16), dV_n.layout))
                            else:
                                for zz in cutlass.range_constexpr(VEC):
                                    dK_n[zz] = DT(0.0)
                                    dV_n[zz] = DT(0.0)
                    # 🔴 `producer_commit` on a `PipelineCpAsync` issues
                    # `cp.async.mbarrier.arrive.noinc`, which makes the mbarrier flip only
                    # once **this thread's** in-flight cp.async group completes. That is
                    # why there is no `cp_async_wait_group` here: waiting would serialise
                    # the producer and throw away the whole point of the pipeline.
                    #
                    # ⚠️ The commit group must be closed *first* -- `noinc` binds to the
                    # most recently committed group.
                    cute.arch.cp_async_commit_group()
                    kv_pipe.producer_commit(pstate)
                    pstate.advance()
            # 🔴 **`producer_tail` is required, not optional hygiene.** On exit the producer
            # must observe the consumer's outstanding `consumer_release` arrivals; without
            # it the mbarriers are torn down with arrivals still in flight. FA4 calls it
            # after its persistent loop for the same reason (`flash_fwd_sm90.py:919`).
            kv_pipe.producer_tail(pstate)
        # 🔴 **Consumers only.** The producer warpgroup has its own loop below; letting it
        # fall through here would run the whole MMA path on 128 extra threads and corrupt
        # the shared softmax state (measured before this guard: 37/47 forward tests fail,
        # max|diff| 1.62).
        if not is_producer:
            # 🔴 Claim the registers the producer gave up. Capped by the **static**
            # `65536 / 384 = 170` ceiling regardless of what is asked for here -- this call
            # raises the *dynamic* per-warpgroup limit so the compiler is allowed to use the
            # static allowance fully, instead of leaving the PE path to spill.
            cute.arch.setmaxregister_increase(CONS_REGS)
            # 🔴 **Outside the work loop, mirroring the producer.** See the note there: a
            # per-work-item state desynchronises from the hardware mbarrier phase for every
            # `union_num` that is not a multiple of `STAGE`.
            cstate = cutlass.pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Consumer, STAGE)
            for w in cutlass.range(cta, valid_work_num, cta_num, unroll=1):
                kv_head_idx = mWorkCoord[(w, 0)]
                seq_idx = mWorkCoord[(w, 1)]
                tok_lo = mWorkCoord[(w, 2)]   # query tile start, intra-sequence offset

                bos_q, eos_q = mCuQ[seq_idx], mCuQ[seq_idx + 1]
                bos_k, eos_k = mCuK[seq_idx], mCuK[seq_idx + 1]
                seqlen_q, seqlen_k = eos_q - bos_q, eos_k - bos_k
                kv_off = seqlen_k - seqlen_q      # bottom-right causal alignment

                # reset per-work-item state
                # 🔴 **This is the whole of softmax off by one.** `(-inf, 0)` means "no
                # key seen yet"; `(0, 1)` means "one key seen, with logit 0 and therefore
                # weight 1" -- the virtual entry, pre-absorbed into the running state
                # before the KV loop starts. Every later block then rescales against it
                # exactly as it would against a real first block.
                #
                # ⚠️ **`row_max` is in *raw logit* units, not scaled ones.** The mainloop
                # applies `scale_log2` inside the `exp2` (`scale_log2 * s - scale_log2 *
                # m`), so seeding the max with `0.0` is right regardless of `sm_scale` --
                # `sm_scale * 0 == 0`. Seeding the *sum* with 1.0 is likewise exact: at
                # `m_safe == 0` the virtual entry's weight is `exp2(scale_log2 * (0 - 0))
                # == 1`. A non-zero seed max would need the scale folded in and is not
                # what off-by-one means.
                acc_o.fill(0.0)
                for r in cutlass.range_constexpr(NROW):
                    if cutlass.const_expr(SOFTMAX1):
                        row_max[r] = 0.0
                        row_sum[r] = 1.0
                    else:
                        row_max[r] = -cutlass.Float32.inf
                        row_sum[r] = 0.0
                    corr_s[r] = 1.0
                    row_m[r] = 0
                # Q is 2D-packed over the GQA group: rows cover
                #   q[tok_lo : tok_lo + TOK, kv_head_idx * G : (kv_head_idx + 1) * G]
                #
                # **Vectorized**: each thread grabs VEC adjacent elements along D per
                # iteration, cutting the issue count to 1/VEC. FA4 uses a 128-bit copy atom
                # for Q/K/V/dO uniformly (`universal_copy_bits = 128`, `flash_bwd.py:238`).
                #
                # **Why not the ready-made `TiledCopy` (`quack.copy_utils.tiled_copy_2d`).**
                # It requires the **gmem side to be a regular tile** -- FA4 gets one via
                # `cute.local_tile(mQ_cur, ...)`, i.e. contiguous rows. Ours is a **gather**:
                # row `m` maps to `(token tok_lo + m // G, head kv_head_idx * G + m % G)`, so
                # rows are not contiguous in gmem and `local_tile` cannot express it. FA4
                # itself abandons the helper where it needs a gather
                # (`topk_gather_kv.py:255-275`).
                #
                # **This is safe here while the K/V load is not** -- Q sits *outside* the
                # union loop, written once per work item and read-only thereafter; K/V are
                # overwritten *inside* it while the previous iteration's WGMMA may still be
                # reading them. Making dQ's K/V load 8x faster exposed exactly that gap
                # (nondeterministic failures, design doc B11b), so only this half is done.
                cute.arch.barrier(barrier_id=BAR_CONS,
                                  number_of_threads=CONS_THREADS)
                for i in cutlass.range(tidx, M * (D // VEC), thread_num, unroll=1):
                    m = i // (D // VEC)
                    c0 = (i % (D // VEC)) * VEC
                    t = tok_lo + m // G
                    h = kv_head_idx * G + (m % G)
                    keep = t < seqlen_q
                    g = bos_q + t
                    for d in cutlass.range_constexpr(VEC):
                        sQ[(m, c0 + d, 0)] = mQ[(g, h, c0 + d)] if keep else DT(0.0)
                cute.arch.barrier(barrier_id=BAR_CONS,
                                  number_of_threads=CONS_THREADS)
                if cutlass.const_expr(PE_REG):
                    q_s2r(0, rQlive)
                    tSrQ.store(rQlive.load())

                # **Walk only the union**, not every causally visible block -- this is where
                # the speedup comes from, and it is what the dense-mask version did not do.
                #
                # The bound is the **per-work-item** `union_num`, not a global cap:
                #   1. a global `u_cap` would be data-dependent and land in the compile key
                #      (dQ measured 7 compilations in 18 identical-shape calls, ~950 ms each);
                #   2. `work_blk` is sized to the **static** bound `TOK * topk`, whose fill
                #      rate is only 8.6-13.3% on calibrated loads -- looping to the capacity
                #      would idle through ~90% of the slots.
                union_num = mUnionNum[w]

                # --- consumer side of the KV pipeline --------------------------------------
                # 🔴 **The prefetch is gone from here -- it is the producer's whole job now.**
                # The non-WS kernel issued block `u+1`'s copy before block `u`'s GEMMs to
                # overlap DRAM with the Tensor Cores (§2.20: before it, overlap 11%, load 62%
                # of the mainloop at 187 GB/s). WS replaces that hand-rolled two-deep
                # software pipeline with a `STAGE`-deep mbarrier one, and the producer runs
                # ahead as far as free stages allow rather than exactly one block.
                #
                # ⚠️ **`u` is the loop position; `slot` is the index into the union; `st` is
                # the buffer.** All three were the same variable's arithmetic before WS and
                # they are now genuinely distinct:
                #   * `slot` runs **opposite** to `u` -- the union is always walked from the
                #     diagonal backwards, which is what makes a per-row counter equal that
                #     token's own selected-block ordinal `m`, and is what the dynamic-PE
                #     path needs (see the `row_m` note in the mainloop);
                #   * 🔴 `st` is **`cstate.index`, NOT `u % STAGE`**. The pipeline state
                #     persists across work items, so it does not restart at 0 -- see the note
                #     at the state's construction. `u % STAGE` is right only if the state is
                #     rebuilt per work item, which is exactly the bug that cost six rounds.
                #
                # Design doc section 5.1 concluded "changing the order does not solve it", and
                # that is right on its own terms: order alone does not give a *block* a unique
                # `m`. Order **plus a per-row counter** does, because the counter is per token.
                # Descending is safe for B9 -- `9a5c63d` established that its causal test is a
                # direct function of `k_lo`/`tok_lo`/`kv_off` and does **not** depend on
                # `work_blk` being ascending.

                for u in cutlass.range(0, union_num, 1, unroll=1):
                    # No `j >= 0` test: `build_q_union_work` left-packs the union, so every
                    # slot in `[0, union_num)` holds a real block id. Pinned by
                    # `test_q_union_prefix_is_dense`. Nor is there a per-block causal or
                    # in-range test: a block is in the union only because some token in this
                    # tile selected it, and a selectable block is by contract causally
                    # visible to that token and inside the sequence. **The per-element causal
                    # test below is a different thing and still required** -- it is what
                    # gives the forced self-block (MSA's `force_local_blocks=1`) its triangle.
                    # `slot` is where in the union this iteration's block lives; `u` is the
                    # pipeline position. They run **opposite** ways -- the union is walked
                    # descending, see the note above the prologue.
                    slot = union_num - 1 - u
                    j = mWorkBlk[(w, slot)]
                    k_lo = j * TK

                    # 🔴 Wait for the producer to fill this stage -- FA4 does the same
                    # immediately before the GEMMs that read it (`flash_fwd_sm90.py:1293`).
                    # ⚠️ **This must come before `st` is read.** `cstate.index` names the
                    # stage this wait is about; taking `u % STAGE` instead reintroduces the
                    # assumption that the state restarts at 0 every work item.
                    kv_pipe.consumer_wait(cstate, kv_pipe.consumer_try_wait(cstate))
                    st = cstate.index

                    # 🔴 **No `cp_async_wait_group` here any more, and that is the point of
                    # warp specialization.** In the non-WS kernel the consumer *was* the
                    # loader, so it had to drain its own cp.async queue -- and §2.24 records
                    # that `wait_group(STAGE - 1)` was a real race there (racecheck: 32
                    # `invalid memcpy_async synchronization` WAW hazards, stable only by luck),
                    # fixed by the conservative `wait_group(0)`.
                    #
                    # ⚠️ **That whole hazard class is gone, not merely relocated.** The
                    # consumer no longer issues *any* cp.async, so it has no group to drain;
                    # a `wait_group(0)` here would drain an empty queue. The producer's
                    # completion reaches the consumer through
                    # `cp.async.mbarrier.arrive.noinc` (`producer_commit`) and the
                    # `consumer_wait` above -- per stage, which is exactly the granularity
                    # `wait_group` could not express. Keeping the old drain here was one of
                    # the things that made round 4-7 look correct while running lockstep.
                    #
                    # ⚠️ Do not delete the `BAR_CONS` rendezvous below with it. That one is
                    # consumer-internal: `mbarrier_wait` is per thread, and the WGMMA needs
                    # all 256 consumer threads to agree the stage is readable before any of
                    # them issues it.
                    cute.arch.barrier(barrier_id=BAR_CONS,
                                      number_of_threads=CONS_THREADS)

                    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK[None, None, st]))
                    tOrV = thr_pv.make_fragment_B(thr_pv.partition_B(
                        layout_utils.transpose_view(sVc[None, None, st])))

                    # ⚠️ **The per-row state is resolved BEFORE the GEMM**, not after, because
                    # dynamic PE's rotation has to be applied to Q while it is still an *input*.
                    # With PE off this is pure code motion: nothing here reads `acc_s`.
                    #
                    # ⚠️ **Per-row values are hoisted, and this is worth 30%.** The naive form
                    # recomputed everything per accumulator element, but the accumulator is
                    # ((NV0, NROW, NV2), 1, 1) and the **row is a function of mode 1 only** --
                    # so `crd[0]` takes just NROW distinct values while `n_s` is
                    # NROW * NV0 * NV2. With NROW=2 and n_s=64 that is a **32x** redundancy,
                    # and the bitmap read is a **gmem** load (`mWorkBitmask` is never staged
                    # into smem). Measured: the mask block went from 12% of the mainloop before
                    # cp.async to **31.6-38.0%** after, i.e. it became the second largest item
                    # -- see design doc section 2.22.
                    #
                    # `w` and `slot` are loop constants, so `word` is one gmem read per row
                    # rather than one per element.
                    for r in cutlass.range_constexpr(NROW):
                        crd_r = tScS[((0, r, 0), 0, 0)]
                        t_r = tok_lo + crd_r[0] // G
                        row_tok[r] = t_r
                        # ⚠️ **Indexed by `slot`, not `u`.** The bitmap's bit position is the
                        # *union slot*; using the pipeline position `u` would test the wrong
                        # block (the walk is descending) and silently mask the wrong keys.
                        word = mWorkBitmask[(w, crd_r[0] // G, slot >> 5)]
                        row_sel[r] = ((word >> (slot & 31)) & 1) != 0
                        # Dynamic PE's per-row ordinal. ⚠️ **Read `row_m[r]` for *this* block
                        # before incrementing** -- the diagonal block must come out as `m = 0`,
                        # so the counter names the block currently being processed, not the
                        # next one. Walking descending, the first selected block a row meets
                        # *is* its diagonal, which is slot 0 of its own descending `q2k` row.
                        #
                        # The increment is gated on `row_sel[r]`, because a row that does not
                        # select this block must not advance: an unselected block occupies no
                        # position, which is the entire premise of dynamic PE. Mutation-tested
                        # -- counting unconditionally gives 1657 wrong ordinals, incrementing
                        # before the read gives 3581, ascending order gives 3072.
                        # 🔴 **`PE or GATE`, not `PE`.** The two want the same counter for
                        # different reasons -- PE needs the ordinal as a rotation *angle*,
                        # the gate needs it as a sparse *index* -- and neither implies the
                        # other. Writing `PE` here and enabling the gate alone leaves
                        # `row_pe` at whatever the register happened to hold, which reads
                        # gate values from arbitrary slots: wrong, finite, and silent.
                        if cutlass.const_expr(PE or GATE):
                            row_pe[r] = row_m[r]
                            if row_sel[r]:
                                row_m[r] = row_m[r] + 1
                                if cutlass.const_expr(PE_DEBUG):
                                    # one writer per row: a row lives in 4 consecutive lanes
                                    h_d = kv_head_idx * G + (crd_r[0] % G)
                                    if (tidx % 4) == 0 and t_r < seqlen_q:
                                        mPeDbg[(h_d, bos_q + t_r, row_pe[r])] = j
                        # Add LogGate before the running row maximum so lse includes the gate.
                        if cutlass.const_expr(GATE):
                            row_gate[r] = 0.0
                            if row_sel[r] and t_r < seqlen_q:
                                row_gate[r] = (mGate[(kv_head_idx, bos_q + t_r, row_pe[r])]
                                               * inv_sm_scale)

                    # --- dynamic PE: rotate Q by one CONSTANT delta per selected block -------
                    # 🔴 **Incremental, and that is what makes it cheap.** A row's ordinal `m`
                    # advances by exactly one whenever it selects a block, so the *delta* is
                    # always `R(block_size * inv_freq)` -- a constant. `sincos` is therefore
                    # evaluated **once per CTA** (`rCos`/`rSin` above) instead of once per
                    # (block, row, register), and no reload from `sQ` is needed at all.
                    #
                    # Measured against rotating from pristine Q by the absolute angle `m * BS`:
                    # **1.158x -> 1.045x** at S=16384/G=1/topk=8. The three parts of the old
                    # cost were `a_source=RMEM` 1.074x, the per-block `ldmatrix` reload +2.2pt,
                    # and the rotation +6.2pt; incremental removes the last two almost entirely.
                    #
                    # ⚠️ **`rQlive` is the shadow copy, and it is required, not an optimization.**
                    # WGMMA *consumes* its RMEM A registers (idiom 19d), so `tSrQ` cannot carry
                    # state across blocks. `rQlive` holds the running rotated Q and is copied
                    # into `tSrQ` before each GEMM.
                    #
                    # ⚠️ The trade is one bf16 rounding per block instead of one per *use*, so a
                    # token selecting `n` blocks accumulates `n` roundings. Measured on a dense
                    # selection where the last token accumulates 16 deltas: max|err| on those
                    # rows 1.28e-3 against the pristine form's 9.77e-4, both far inside matmul
                    # tolerance. Not free, but not the deciding factor.
                    if cutlass.const_expr(PE_REG):
                        for r in cutlass.range_constexpr(NROW):
                            if row_sel[r] and row_pe[r] > 0:
                                for v0 in cutlass.range_constexpr(NV0_A):
                                    for v2 in cutlass.range_constexpr(NV2_A):
                                        for kk in cutlass.range_constexpr(NKK_A // 2):
                                            i1 = ((v0, r, v2), 0, kk)
                                            i2 = ((v0, r, v2), 0, kk + NKK_A // 2)
                                            fi = (v0 * NV2_A + v2) * (NKK_A // 2) + kk
                                            c = rCos[fi]; sn = rSin[fi]
                                            x1 = cutlass.Float32(rQlive[i1])
                                            x2 = cutlass.Float32(rQlive[i2])
                                            rQlive[i1] = DT(x1 * c - x2 * sn)
                                            rQlive[i2] = DT(x2 * c + x1 * sn)
                        tSrQ.store(rQlive.load())

                    acc_s = cute.make_rmem_tensor(
                        thr_qk.partition_shape_C((M, TK)), cutlass.Float32)
                    NV2 = cute.size(acc_s, mode=[0, 2])
                    acc_s.fill(0.0)
                    cute.nvgpu.warpgroup.fence()
                    cute.gemm(qk_mma, acc_s, tSrQ, tSrK, acc_s)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(0)

                    # bounds + causal + MSA's per-query block selection.
                    #
                    # **Coordinates are (token, head)**: crd[0] is the row along M, not a
                    # token -- `crd[0] // G` is the token. The union is an OR over the GQA
                    # group, so **every token must still be tested individually**; using the
                    # union itself as the predicate would degrade to per-tile retrieval,
                    # which is a semantic error rather than a slowdown.
                    #
                    # The per-token test is a bit lookup at union slot `u`. It replaced a
                    # random-access read of a dense mask, `mSel[(head, bos_q + qg, j)] != 0`,
                    # which forced callers to materialize an `O(S**2 / block_size)` tensor. A
                    # sparse `q2k` cannot be indexed by block id, and linear-scanning its
                    # `topk` entries here would cost ~topk comparisons per accumulator
                    # element, so the slot lookup is precomputed instead.
                    #
                    # `kg <= t + kv_off` is per element. Mutation-tested both ways (design
                    # doc section 2.13): dropping the causal term, and downgrading it to a
                    # block-level test, each fail
                    # `test_dense_selection_matches_causal_reference`.
                    # ⚠️ **Per-row values are hoisted, and this is worth 30%.** The naive
                    # form recomputed everything per accumulator element, but the accumulator
                    # is ((NV0, NROW, NV2), 1, 1) and the **row is a function of mode 1
                    # only** -- so `crd[0]` takes just NROW distinct values while `n_s` is
                    # NROW * NV0 * NV2. With NROW=2 and n_s=64 that is a **32x** redundancy,
                    # and the bitmap read is a **gmem** load (`mWorkBitmask` is never staged
                    # into smem). Measured: the mask block went from 12% of the mainloop
                    # before cp.async to **31.6-38.0%** after, i.e. it became the second
                    # largest item -- see design doc section 2.22.
                    #
                    # `w` and `u` are loop constants, so `word` is one gmem read per row
                    # rather than one per element.

                    # Per element only the cheap column-dependent tests remain. The loop is
                    # over **(a, r, b)** rather than the flat `e`, so the row index `r` is
                    # available directly -- no need to recover it from `crd[0]`, which would
                    # need a mapping this code should not assume. Same nesting the softmax
                    # below already uses.
                    #
                    # The causal test **must** stay per element -- it is what gives the
                    # forced self-block (MSA's `force_local_blocks=1`) its triangle rather
                    # than a full block; mutation-tested (design doc section 2.13).
                    # **B9: is this whole block strictly inside both bounds?** One scalar
                    # test per block, replacing `n_s` per-element ones for the 90.4-97.4% of
                    # blocks that are.
                    #
                    # The block covers keys `[k_lo, k_lo + TK)`; the work item's *smallest*
                    # token is `tok_lo`, so `k_lo + TK - 1 <= tok_lo + kv_off` implies no
                    # element crosses the causal boundary -- and it holds for **every** row,
                    # because a larger `t` only loosens the bound. Measured on calibrated
                    # loads: 90.4% of union blocks qualify at topk=8, 97.4% at topk=32.
                    #
                    # ⚠️ **This needs no `mask_from` and no sorted `work_blk`.** The original
                    # B9 plan was "binary-search the union for the first block needing a mask,
                    # then split the loop"; that is unnecessary -- causal safety is a direct
                    # function of `k_lo`/`tok_lo`/`kv_off`. So the builder is untouched, and
                    # the ascending order of `work_blk` is *not* a precondition (it only makes
                    # the branch contiguous, which helps prediction). That matters for the
                    # dynamic-PE discussion in section 5.1, where descending order was
                    # considered.
                    #
                    # The whole CTA agrees on `blk_safe`, so there is no warp divergence.
                    # Written as two independent `if`s rather than `if/else` -- measured
                    # marginally faster (1.12x vs 1.11x), and both are bitwise identical and
                    # stable 20/20 now that section 2.24's race is fixed.
                    blk_safe = ((k_lo + TK - 1) <= (tok_lo + kv_off)) and \
                               ((k_lo + TK - 1) < seqlen_k)
                    for r in cutlass.range_constexpr(NROW):
                        t = row_tok[r]
                        row_ok = row_sel[r] and (t < seqlen_q)
                        # 🔴 **The log-gate is added HERE, fused into the mask sweep rather
                        # than given its own pass over `acc_s`.** The gate is constant
                        # across the block's keys, so it is a per-row scalar add on
                        # elements that survive the mask; folding it into the loop that is
                        # already touching every element costs no extra traffic.
                        # ⚠️ It must go on **kept** elements only -- adding it to a masked
                        # `-inf` is harmless (`-inf + g == -inf`) but adding it *before*
                        # the mask decides would let a finite gate outlive the mask on the
                        # `blk_safe` path, where whole rows are masked in one go.
                        g_r = row_gate[r] if cutlass.const_expr(GATE) else 0.0
                        if blk_safe:
                            if not row_ok:
                                for a in cutlass.range_constexpr(NV0):
                                    for b in cutlass.range_constexpr(NV2):
                                        acc_s[((a, r, b), 0, 0)] = -cutlass.Float32.inf
                            if cutlass.const_expr(GATE):
                                if row_ok:
                                    for a in cutlass.range_constexpr(NV0):
                                        for b in cutlass.range_constexpr(NV2):
                                            acc_s[((a, r, b), 0, 0)] += g_r
                        if not blk_safe:
                            # The per-element causal test **must** stay here: it is what gives
                            # the forced self-block (MSA's `force_local_blocks=1`) a triangle
                            # rather than a full block. Mutation-tested (section 2.13).
                            for a in cutlass.range_constexpr(NV0):
                                for b in cutlass.range_constexpr(NV2):
                                    crd = tScS[((a, r, b), 0, 0)]
                                    kg = k_lo + crd[1]
                                    ok = (row_ok and (kg < seqlen_k)
                                          and (kg <= t + kv_off))
                                    if not ok:
                                        acc_s[((a, r, b), 0, 0)] = -cutlass.Float32.inf
                                    if cutlass.const_expr(GATE):
                                        if ok:
                                            acc_s[((a, r, b), 0, 0)] += g_r

                    # Online softmax. The accumulator is ((2,2,16),1,1): the row is a
                    # function of value-mode 1 only, so elements sharing a row are those with
                    # equal mode-1 index, and the 4 lanes holding the rest of that row are
                    # consecutive. Reduce over BOTH, then apply once per row.
                    for r in cutlass.range_constexpr(NROW):
                        m_blk = -cutlass.Float32.inf
                        for a in cutlass.range_constexpr(NV0):
                            for b in cutlass.range_constexpr(NV2):
                                m_blk = cutlass.max(m_blk, acc_s[((a, r, b), 0, 0)])
                        m_blk = cute.arch.warp_reduction_max(m_blk, threads_in_group=4)

                        m_prev = row_max[r]
                        m_new = cutlass.max(m_prev, m_blk)
                        m_safe = m_new
                        if m_new == -cutlass.Float32.inf:
                            m_safe = 0.0

                        c = 1.0
                        if m_prev != -cutlass.Float32.inf:
                            c = cute.math.exp2(scale_log2 * (m_prev - m_safe), fastmath=True)

                        s_blk = 0.0
                        for a in cutlass.range_constexpr(NV0):
                            for b in cutlass.range_constexpr(NV2):
                                p = cute.math.exp2(
                                    scale_log2 * acc_s[((a, r, b), 0, 0)]
                                    - scale_log2 * m_safe, fastmath=True)
                                acc_s[((a, r, b), 0, 0)] = p
                                s_blk += p
                        s_blk = cute.arch.warp_reduction_sum(s_blk, threads_in_group=4)

                        row_max[r] = m_new
                        row_sum[r] = row_sum[r] * c + s_blk
                        corr_s[r] = c

                    # Rescale the running output by this row's correction. The PV accumulator
                    # has the same ((2,2,16),1,1) shape over the same rows, so mode-1 index r
                    # selects the same row there.
                    for r in cutlass.range_constexpr(NROW):
                        for a in cutlass.range_constexpr(NV0):
                            for b in cutlass.range_constexpr(NV2_O):
                                acc_o[((a, r, b), 0, 0)] *= corr_s[r]

                    # acc_s (fp32 C layout) -> tOrP (bf16 A layout), both in registers.
                    # `reshape_acc_to_frgA` is the reinterpretation WGMMA's A operand needs;
                    # this replaces a full round trip through smem plus two barriers.
                    tOrP.store(layout_utils.reshape_acc_to_frgA(acc_s).load().to(DT))

                    # Accumulate O across union blocks. `tiled_mma.set(Field.ACCUMULATE, ...)`
                    # is what tells WGMMA to add into the accumulator instead of overwriting
                    # it; without it only the LAST block survives (the symptom is output
                    # equal to the final block's contribution alone). See idiom 7.
                    pv_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                    cute.nvgpu.warpgroup.fence()
                    cute.gemm(pv_mma, acc_o, tOrP, tOrV, acc_o)
                    cute.nvgpu.warpgroup.commit_group()

                    # --- smem-route PE: rotate `sQ` for the NEXT block, overlapping this PV ---
                    # 🔴 **This is safe where `wait_group(1)` was not.** The in-flight PV GEMM
                    # reads `tOrP` (registers) and `sVc`; it does **not** read `sQ`, and this
                    # code does not touch `acc_o`. So the rotation's smem traffic overlaps the
                    # tensor core with no operand hazard -- unlike relaxing the wait itself,
                    # which let the next iteration's `acc_o` rescale race the MMA (19/19
                    # run-to-run mismatches, design doc section 5.2 (h)).
                    cute.nvgpu.warpgroup.wait_group(0)
                    cute.arch.barrier(barrier_id=BAR_CONS,
                                      number_of_threads=CONS_THREADS)
                    # 🔴 **Release the stage HERE, at the very end of the iteration, and
                    # only after `wait_group(0)` + the consumer rendezvous.**
                    #
                    # Three separate requirements pin this position, and each one alone is
                    # enough to make an earlier release wrong:
                    #  1. `sK[st]` / `sVc[st]` are WGMMA **operands**, read directly out of
                    #     smem. `commit_group` only queues the MMA; until `wait_group(0)`
                    #     retires it the producer overwriting that stage is a live race.
                    #  2. `consumer_release` is per thread. Releasing before the `BAR_CONS`
                    #     rendezvous lets a fast thread free the stage while a slow one in
                    #     the same warpgroup has not issued its share of the GEMM.
                    # ⚠️ A third requirement applied while the smem PE route lived here:
                    # its rotation sat between the PV GEMM and this point, deliberately
                    # overlapping the in-flight MMA. That route is retired (see `PE_REG`),
                    # but if anything is ever placed there again, the release must stay
                    # after it.
                    kv_pipe.consumer_release(cstate)
                    cstate.advance()

                # Epilogue: normalize by the row sum, write out. One store per element, no
                # atomics => bitwise reproducible, and bitwise invariant to `cta_num`. The
                # output is scattered by (token, head), same mapping as the Q load.
                #
                # `denom == 0` means the row had no visible selected key at all (every
                # element masked). Emitting 0 matches the reference's
                # `torch.where(any_, softmax, 0)`; dividing would give NaN.
                # `t` / `h` / the bounds test are hoisted per row (`crd[0]` depends only on
                # the accumulator's value-mode 1, the invariant the softmax also relies on).
                # ⚠️ **This measured exactly 1.00x** -- kept only because it reads better, not
                # because it is faster. The mask's identical-looking 32x redundancy was worth
                # 1.36x because those were *gmem reads*; these are ALU ops hidden behind the
                # stores. Same shape, opposite outcome -- see section 2.23.
                for r in cutlass.range_constexpr(NROW):
                    denom = row_sum[r]
                    inv = 1.0 / denom if denom > 0.0 else 0.0
                    crd_r = tOcO[((0, r, 0), 0, 0)]
                    t = tok_lo + crd_r[0] // G
                    h = kv_head_idx * G + (crd_r[0] % G)
                    row_q = bos_q + t
                    keep = t < seqlen_q
                    # ⚠️ **The write is inherently scattered, and that is not fixable
                    # here.** GQA packing maps M's 128 rows to `TOK` tokens x `G` heads, so
                    # one work item writes `TOK` runs of `G * D * 2` bytes, `H * D * 2` apart
                    # (16 runs of 2 KB, 8 KB apart at G=8). Within a warp lanes are 2 columns
                    # apart so each 64 B is coalesced, but across rows it is a scatter.
                    #
                    # Measured: **149 GB/s here versus 415 GB/s** for the identical store
                    # sequence writing contiguous rows -- a **2.8x** gap that is pure
                    # locality, not instruction width. Two things were tried, both exactly
                    # 1.00x: hoisting `t`/`h` per row (integer divides are ALU, hidden behind
                    # the stores) and pairing `(a=0, a=1)` into 4 B writes (the compiler does
                    # not merge two `mO[...]` assignments; a real vector store would need an
                    # `sO` smem buffer we have no room for). See design doc section 2.23.
                    if keep:
                        for a in cutlass.range_constexpr(NV0):
                            for b in cutlass.range_constexpr(NV2_O):
                                mO[(row_q, h, tOcO[((a, r, b), 0, 0)][1])] = (
                                    acc_o[((a, r, b), 0, 0)] * inv).to(mO.element_type)

                    # `lse = m + log(l)`, the form the backward consumes as
                    # `P = exp(s - lse)`. Free here: both terms are already in registers.
                    #
                    # ⚠️ **`row_max` is the max of the *raw* logits, so `sm_scale` must be
                    # applied here.** This kernel keeps the scale inside the `exp2`
                    # (`scale_log2 * s - scale_log2 * m`), whereas `msa_fwd_kv`'s pass 1
                    # scales *before* the max -- the two conventions differ and both are
                    # internally consistent. Dropping the factor is a **silent** error, and
                    # mutation-tested as such: `sm_scale ->  1.0` fails only the 5
                    # `test_lse_matches_logsumexp` cases and leaves every output test passing,
                    # because softmax is invariant to its baseline so `O` stays exactly right.
                    # It would surface only as a wrong `P` in the backward.
                    #
                    # A row with no visible selected key gets `-inf`, which is what makes the
                    # backward's `exp(s - lse)` come out 0 rather than scaling the row by
                    # `exp(s)`. ⚠️ **The `denom > 0` branch is *defensive*, not load-bearing:**
                    # mutating it to `if True` leaves all tests passing, because `row_max` is
                    # `-inf` for such a row and `-inf + log2(0) * LN2` already evaluates to
                    # `-inf`. Kept because that relies on `fastmath` handling `log2(0)` as
                    # `-inf`, which is not contractual, and on `-inf + -inf` never becoming a
                    # NaN -- and the failure would be silent in the same way the paragraph
                    # above describes.
                    #
                    # `tidx % 4 == 0` picks **one writer per row**: a row lives in the 4
                    # consecutive lanes the reductions use (`threads_in_group=4`), all holding
                    # the same reduced value. ⚠️ Also *not* load-bearing -- dropping it leaves
                    # all tests passing, since the 4 lanes write the identical value. Kept
                    # because it is 4x fewer stores of a value they agree on, and because "all
                    # four racing to write the same bytes" is only benign while the reduction
                    # keeps them in lockstep.
                    if keep and (tidx % 4) == 0:
                        lse_r = -cutlass.Float32.inf
                        if denom > 0.0:
                            lse_r = (sm_scale * row_max[r]
                                     + cute.math.log2(denom, fastmath=True) * LN2)
                        mLse[(h, row_q)] = lse_r

    @cute.jit
    def fwd(
        mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
        mLse: cute.Tensor, mInvFreq: cute.Tensor, mPeDbg: cute.Tensor,
        mGate: cute.Tensor,
        mCuQ: cute.Tensor, mCuK: cute.Tensor,
        mWorkCoord: cute.Tensor, mUnionNum: cute.Tensor,
        mWorkBlk: cute.Tensor, mWorkBitmask: cute.Tensor,
        mValidWorkNum: cute.Tensor,
        sm_scale: cutlass.Float32,
        cta_num: cutlass.Int32,
        stream,
    ):
        q_staged = sm90_utils.make_smem_layout_a(LA, (M, TK, D), DT, 1)
        k_staged = q_sm90_utils.make_smem_layout(
            DT, LB, (TK, D), stage=STAGE, major_mode_size=D // (M // 64))
        v_staged = q_sm90_utils.make_smem_layout(
            DT, LB, (TK, D), stage=STAGE, major_mode_size=D // (M // 64))

        @cute.struct
        class SharedStorage:
            # 🔴 mbarrier storage for the KV pipeline: **`2 * STAGE`** Int64 barriers --
            # `PipelineCpAsync.create` lays out `full` at `barrier_storage` and `empty` at
            # `barrier_storage + num_stages` (`cutlass/pipeline/sm90.py:437-450`). Sizing
            # this to a literal instead of `STAGE` would silently overlap the next member
            # whenever `STAGE` grows.
            #
            # ⚠️ **Named barriers cannot express this handshake, which is why the storage
            # exists at all.** `cute.arch.barrier()` is arrive+wait on *both* sides, so the
            # producer can never run ahead and `STAGE` buffering degenerates to lockstep;
            # `barrier_arrive` + `barrier` never reaches its count and the consumer hangs
            # (`|O| == 0.0`). Only mbarrier + phase gives "producer commits and continues,
            # consumer waits per stage". FA4 uses exactly this
            # (`flash_fwd_sm90.py:501 PipelineCpAsync.create`).
            #
            # It must be **first** in the struct: `create` calls `.align(min_align=8)`, and
            # the allocator hands out members in declaration order.
            mbar_kv: cute.struct.MemRange[cutlass.Int64, 2 * STAGE]
            sQ: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(q_staged)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(k_staged)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(v_staged)], 1024]
            # ⚠️ `sCos` / `sSin` / `sRowM` / `sRowRot` used to live here for the smem PE
            # route -- 1.5 KB at D=128/M=128, allocated unconditionally. They went with
            # that route (see `PE_REG`). The register route needs no smem tables at all:
            # its `rCos`/`rSin` are statically-indexed registers.

        # **Persistent because smem caps occupancy at one CTA per SM.**
        # `sQ + STAGE x (sK + sV)` = 32 + 2 x 64 = **160 KB** against 233 KB per SM, so
        # only one CTA fits regardless: launching more than `sm_count` CTAs cannot raise
        # concurrency, it only adds launch overhead. dQ measured
        # `cta_num = sm_count x {2,4,8}` at 1.5-8% *slower* on the same table (design doc
        # section 2.15).
        #
        # ⚠️ **This needs smem > 116 KB, and STAGE=2's 160 KB clears it with less margin
        # than the STAGE=3 era's 224 KB.** Drop below 116 KB (another restaging, a smaller
        # tile) and two CTAs become resident, so the `cta_num` sweep must be redone.
        #
        # `cta_num` is a pure perf knob: the forward is Q-outer with a single writer per
        # output element and no atomics, so it is **bitwise identical** for any
        # `cta_num`. Heads live in the work table, so the grid needs no head axis.
        fwd_ws_kernel(
            mQ, mK, mV, mO, mLse, mInvFreq, mPeDbg, mGate, mCuQ, mCuK,
            mWorkCoord, mUnionNum, mWorkBlk, mWorkBitmask, mValidWorkNum,
            sm_scale, SharedStorage,
        ).launch(
            grid=(cta_num, 1, 1),
            block=(M // 64 * 128 + 128, 1, 1),   # consumers + 1 producer warpgroup
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    return fwd


def bsa_fwd_cute_ws(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q2k: torch.Tensor,
    block_size: int = 128,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
    rope_inv_freqs: Optional[torch.Tensor] = None,
    softmax1: bool = False,
    gate: Optional[torch.Tensor] = None,
    *,
    _m_tile: int = 128,
    _pe_debug_out: Optional[torch.Tensor] = None,
):
    """Varlen block-sparse attention forward (our own CuTe-DSL SM90 kernel).

    Walks only the **union** of each tile's selected blocks, with GQA packed into the
    MMA's M tile — the same schedule as
    ``attention_cute_bwd.msa_bwd_dq_gqa``, over
    the same work table. Q-outer, so the output is bitwise reproducible and independent
    of the grid size.

    Args:
        q: ``[total_q, q_head_num, head_dim]``, fp16/bf16, varlen packed. May be
            non-contiguous (e.g. a slice of a fused QKV tensor) as long as the last
            dimension is contiguous.
        k, v: ``[total_k, kv_head_num, head_dim]``, same dtype and constraint.
        cu_seqlens_q, cu_seqlens_k: ``[seq_num + 1]`` int32.
        q2k: ``[kv_head_num, total_q, topk]`` int32 — the per-token selected block ids,
            **shared across the GQA group** (MSA's ``q2k_indices``). ``-1`` marks an
            empty slot; order is irrelevant. Block ids are **sequence-local**.
            Typically from :func:`~.sparse_index.build_q2k`.

            **Deliberately sparse, not a dense mask.** A dense
            ``[.., .., kv_block_num]`` mask costs ``O(S**2 / block_size)`` — 1 GB of
            int32 at S=131072 versus 16 MB here — and upstream MSA's contract is already
            ``q2k_indices``, so requiring a dense mask would force callers to
            ``scatter_`` their top-k output into an ``O(S**2)`` tensor first.
            ``kv_head_num`` must match ``k.shape[1]``; a per-query-head selection is
            rejected rather than silently misread.
        block_size: KV block size, also the KV tile.
        sm_scale: defaults to ``head_dim ** -0.5``.
        return_lse: Also return ``lse``, ``[q_head_num, total_q]`` fp32
            ``= m + log(l)`` over the *scaled* logits. Same layout as
            ``attention_cute_fwd_kv.msa_fwd_kv``'s and as what the backward
            kernels index (``mLSE[(q_head_idx, row)]``). Rows that saw no visible
            selected key are ``-inf``, which makes the backward's ``exp(s - lse)``
            zero rather than NaN. ⚠️ Under ``softmax1`` such a row is ``0.0`` instead
            (the virtual entry is always visible), with the same consequence.

            ⚠️ The kernel writes ``lse`` **unconditionally** -- this flag only decides
            whether it is returned. Making the store conditional would put a bool in the
            compile key and cost a second ~950 ms compile to save one fp32 store per row.
            So the buffer is allocated either way; only the ``[q_head_num, total_q]``
            fp32 allocation is paid when the flag is off, and callers wanting the value
            later can ask for it without a recompile.
        rope_inv_freqs: ``[head_dim // 2]`` **fp32** RoPE inverse frequencies. ``None``
            (default) disables dynamic position encoding entirely.

            When given, a key's effective position becomes its **selected-block ordinal**
            rather than its absolute index (see :mod:`.intra_block_rope`).

            🔴 **``q``/``k`` must ALREADY carry the intra-block rotation.** This kernel
            applies exactly one of the angle's three terms -- the inter-block
            ``R(m * block_size)`` -- and nothing else. The other two, ``(ik % BS)`` on Q
            and ``(t % BS)`` on K, are the caller's responsibility;
            :func:`~focus.reference.msa.intra_block_rope.rotate_intra_block` is what applies them and
            :class:`~.blocksparse_attn_interface.BSACuteAttentionFunction` is the layer
            that owns them on the production path.

            ⚠️ **This boundary is deliberate: the kernel wrapper does inter-block only.**
            The intra-block terms are plain elementwise work on ``q``/``k`` -- not part of
            attention -- and K's term depends on neither the query nor the selection, so a
            serving stack applies it once and reuses it across layers and decode steps.
            Doing it here instead would also mean re-deriving the positions per pass
            (a device sync) and paying the traffic twice per training step: measured
            **3.16 ms** for q+k at S=16384/H=32/D=128, once **72% of what was first
            reported as dynamic PE's cost**.

            ⚠️ **Nothing detects a caller that forgot** -- un-rotated inputs give a valid
            rotation of the wrong relative amount, silently. The contract holds by
            construction (one production caller), not by a check.

            ⚠️ Requires each token's own diagonal block at ``q2k`` slot 0 (MSA's
            ``force_local_blocks=1``); *this* is checked rather than assumed, because
            violating it shifts positions **silently**.
        softmax1: **softmax off by one** -- add a constant ``1`` to the softmax
            denominator, i.e. one extra virtual logit of value ``0`` that carries no
            ``V``. The attention weights then sum to *less* than one, so a row with
            nothing worth attending to can decay towards ``0`` instead of being forced
            to spend its full mass on its best available key ("attention sink" /
            "quiet attention", Miller 2023). ``False`` (default) is ordinary softmax.

            Concretely ``lse = log(1 + sum_j exp(s_j))`` rather than
            ``log(sum_j exp(s_j))``, and ``out = sum_j exp(s_j - lse) V_j``.

            ⚠️ **The returned ``lse`` follows the flag**, so it is no longer a plain
            log-sum-exp over the selected keys -- anything consuming it as one (an
            indexer's auxiliary signal, a log-gate) sees the augmented value. That is
            what makes the backward work unchanged; it is not a detail to paper over.

            ⚠️ **A row that selects nothing now returns 0 output with ``lse = 0``**, not
            ``-inf``: the virtual entry is always visible, so no row is ever fully
            masked. ``exp(s - lse)`` from such a row is still 0 for every real key, which
            is the property the backward needs.

            ⚠️ It is in the **compile key** -- flipping it costs one ~1.3 s compile, not
            a branch at runtime.
        gate: **log-gate**, ``[kv_head_num, total_q, topk]`` fp32 or ``None`` (default,
            disabled). ``gate[h, t, m]`` is added to the logit of every key in the block
            ``q2k[h, t, m]``, before the softmax.

            🔴 **This is what makes the selection trainable end to end.** The indexer's
            block score enters attention as an additive log-domain bias, so
            ``d loss / d gate`` reaches the indexer and no one has to differentiate the
            discrete top-k. A gate of ``g`` multiplies the block's unnormalized weights by
            ``exp(g)``.

            🔴 **Slot-aligned to ``q2k``, not indexed by block id.** Its last axis is
            ``q2k``'s ``topk`` axis and must be the same length -- a dense
            ``[.., .., kv_block_num]`` gate would be ``O(S**2/block_size)`` (1 GB of fp32
            at S=131072 against 16 MB here), and a sparse tensor cannot be indexed by
            block id anyway. The kernel recovers the slot from its per-row ordinal
            counter, the same one dynamic PE uses.

            ⚠️ **Consequently the gate requires ``q2k`` rows to be block-id
            descending** -- that is what makes "slot ``m``" and "the block being
            processed" correspond, so the counter names the right slot. Violating it puts
            every gate value on the wrong block, *silently*, so it is checked
            (:func:`~focus.protocol.selection.check_q2k_descending`).

            ⚠️ It does **not** require the diagonal at slot 0. That half of the index
            protocol is dynamic PE's alone: PE reads the ordinal as an absolute *angle*,
            so its origin is load-bearing, while the gate only uses it as a lookup index.
            Measured both ways -- with the diagonal never selected the gate still matches
            the reference to 2.1e-03, whereas permuting a row's slots (carrying the gate
            along, so the pairing is unchanged) moves the output by rel 4.96e-01.

            ⚠️ Shared across the GQA group (``kv_head_num``, not ``q_head_num``), because
            ``q2k`` is -- the slots it indexes are ``q2k``'s.

            ⚠️ Entries at unselected or causally-invisible positions are **unobservable**:
            the mask overrides them, and they receive no gradient.

    Keyword-only, underscore-prefixed: **not part of the public contract.** They exist for
    tests and A/B probes, are free to change, and none of them is a tuning knob a caller
    should reach for.

    Args:
        _m_tile: MMA M tile. Must be a multiple of 64 (WGMMA's M) and divisible by the GQA
            group size, since M holds ``_m_tile / q_head_per_kv`` tokens x
            ``q_head_per_kv`` heads.

            ⚠️ **Only 64 and 128 are usable, and they are bitwise identical** (measured,
            max|diff| 0.000e+00) -- so there is nothing to gain by changing it. 256 is
            *accepted by the validation above* but did not finish compiling in **13
            minutes** (64/128 take ~1.3 s each), which is expected:
            ``CONS_THREADS = _m_tile // 64 * 128`` makes a 640-thread CTA, dropping the
            static ceiling to ``65536/640 = 102`` registers per thread.
            ⚠️ The backward has **no** counterpart -- ``bsa_bwd_fused_ws``'s ``tile_q=64``
            is mandatory -- so exposing this publicly would advertise a symmetry that does
            not exist. That is why it moved behind ``*`` with an underscore.
        _pe_debug_out: A caller-supplied ``[q_head_num, total_q, topk]`` int32 buffer. When
            given, the kernel writes the per-row dynamic-PE ordinal ``m`` it assigned to
            each block a token selected, at index = that token's own ``q2k`` slot; the
            caller should pre-fill it with ``-1`` so unwritten slots are detectable.

            🔴 **This is the instrument for the claim design doc section 5.1 called
            impossible for Q-outer** -- that a Q-outer kernel can recover each token's own
            selected-block ordinal despite the union destroying "ordinal == union slot".
            It exists so the *counter* can be validated before any rotation is wired in;
            checking counter and rotation together would leave a failure ambiguous. Used by
            ``test_pe_row_counter_equals_own_q2k_slot``, which is mutation-verified
            (three mutations give 3581 / 1657 / 3072 wrong ordinals).

            ⚠️ It **compiles a different kernel** (it forces the PE code path on so the
            counter exists), so it validates the counter's logic, not the exact binary a
            no-PE production call runs.
            ⚠️ It does **not** change the return arity -- fill the buffer, read it after.
            An earlier version returned a third value instead, which made a debug flag
            alter the public signature and bypassed ``return_lse``.

    Returns:
        ``out``, same shape and dtype as ``q`` -- or ``(out, lse)`` when ``return_lse``.

    Note:
        The KV loop always walks each tile's union **from the diagonal backwards**. There
        used to be a ``union_desc`` flag selecting the order; it was removed because it
        measured **0.9941-0.9998 (desc/asc, 8/8 never slower)** while costing a second
        ~1.3 s compile, and because dynamic PE requires descending anyway. See
        :func:`_build_ws`'s note. ⚠️ Consequence: the non-PE forward is **no longer
        bitwise identical to the pre-PE-era kernel** -- the rescale order differs. The traversal order is part of numerical reproducibility.
    """
    total_q, q_head_num, head_dim = q.shape
    kv_head_num = k.shape[1]
    if q_head_num % kv_head_num != 0:
        raise ValueError(
            f"q_head_num ({q_head_num}) must be divisible by kv_head_num "
            f"({kv_head_num})")
    q_head_per_kv = q_head_num // kv_head_num
    if _m_tile % 64:
        raise ValueError(
            f"_m_tile must be a multiple of 64 (WGMMA's M); got {_m_tile}")
    if _m_tile % q_head_per_kv:
        raise ValueError(
            f"_m_tile ({_m_tile}) must be divisible by the GQA group size "
            f"q_head_per_kv ({q_head_per_kv}) -- M holds _m_tile/q_head_per_kv tokens x "
            f"q_head_per_kv heads")
    if q2k.shape[0] != kv_head_num:
        raise ValueError(
            f"q2k.shape[0] must be kv_head_num={kv_head_num} (per KV head, shared "
            f"within the GQA group); got {q2k.shape[0]}")
    if q2k.shape[1] != total_q:
        raise ValueError(
            f"q2k.shape[1] must be total_q={total_q}; got {q2k.shape[1]}")
    if sm_scale is None:
        sm_scale = head_dim ** -0.5

    # The PE-ordinal debug buffer is requested by *passing* it, so there is no separate
    # flag and no change in return arity. Validated eagerly: the kernel writes into it
    # with no bounds check, so a wrong shape would corrupt memory silently.
    pe_debug = _pe_debug_out is not None
    if pe_debug:
        want = (q_head_num, total_q, q2k.shape[2])
        if tuple(_pe_debug_out.shape) != want:
            raise ValueError(
                f"_pe_debug_out must have shape {want} (q_head_num, total_q, topk); "
                f"got {tuple(_pe_debug_out.shape)}")
        if _pe_debug_out.dtype != torch.int32:
            raise ValueError(
                f"_pe_debug_out must be int32; got {_pe_debug_out.dtype}")
        if _pe_debug_out.device != q.device:
            raise ValueError(
                f"_pe_debug_out must be on {q.device}; got {_pe_debug_out.device}")

    # The log-gate is likewise requested by *passing* it. Validated eagerly: the kernel
    # indexes it with the per-row ordinal and no bounds check, so a short slot axis reads
    # out of bounds silently.
    use_gate = gate is not None
    if use_gate:
        want_g = (kv_head_num, total_q, q2k.shape[2])
        if tuple(gate.shape) != want_g:
            raise ValueError(
                f"gate must have shape {want_g} (kv_head_num, total_q, topk) -- its last "
                f"axis is q2k's slot axis, not a block axis, and it is shared across the "
                f"GQA group; got {tuple(gate.shape)}")
        if gate.dtype != torch.float32:
            raise ValueError(
                f"gate must be fp32: it is added to a logit that the kernel keeps in "
                f"fp32, and a bf16 gate would quantize the bias to ~3 decimal digits "
                f"before it ever reaches the softmax; got {gate.dtype}")
        if gate.device != q.device:
            raise ValueError(f"gate must be on {q.device}; got {gate.device}")
        # 🔴 **The gate needs `descending` and NOT the diagonal -- the two invariants are
        # separable, and only one of them is the gate's.**
        #
        # What the gate requires is a *bijection* between "slot m of this token's row" and
        # "the block the kernel is currently processing", so that `row_pe` names the right
        # slot. The descending order is what establishes that (the counter advances in
        # lockstep with the descending union walk). Where the row *starts* is irrelevant to
        # a lookup -- unlike dynamic PE, for which slot 0 must be the diagonal because the
        # ordinal is an absolute *angle*, so an origin shift moves every position.
        #
        # ⚠️ **Both measured, not reasoned:** with the diagonal deliberately never selected
        # (0 of 2048 rows have it at slot 0) gated attention still matches the reference to
        # 2.1e-03, i.e. inside bf16 matmul tolerance; whereas reversing each row's live
        # prefix -- *carrying the gate along, so the (block, gate) pairing is unchanged* --
        # moves the output by rel 4.96e-01.
        #
        # ⇒ only `check_q2k_descending` is run here. Requiring the diagonal too would
        # refuse selections the gate handles correctly, and would wrongly advertise the
        # gate as a dynamic-PE-shaped feature.
        if checks_enabled():
            check_q2k_descending(q2k)

    if rope_inv_freqs is not None:
        if head_dim % 2:
            raise ValueError(
                f"dynamic PE needs an even head_dim for rotate_half; got {head_dim}")
        if rope_inv_freqs.dtype != torch.float32:
            raise ValueError(
                f"rope_inv_freqs must be fp32 -- a bf16/fp16 table has already lost ~16 "
                f"mantissa bits and upcasting only pads zeros; got "
                f"{rope_inv_freqs.dtype}")
        # TODO: the check below could be expensive, it should only appear on debug builds.
        # TODO: check if there are any similar expensive operations in the production path.
        # ⚠️ **Opt-in, off by default** -- measured at 11.5-24.5% of this forward (a
        # Python loop over sequences plus a `.tolist()` sync). The invariant holds by
        # construction, so the check is a contract guard for development, not a runtime
        # one; `tests/kernels/msa/conftest.py` turns it on for the whole suite.
        # 🔴 A violation is **silent** -- every position shifts -- so do not delete it.
        if checks_enabled():
            check_diagonal_selected_q2k(q2k, cu_seqlens_q, cu_seqlens_k, block_size)

    tok_num_per_tile = _m_tile // q_head_per_kv
    q2k = q2k.to(torch.int32) if q2k.dtype != torch.int32 else q2k
    # `valid_work_num` is a **device** `[1]` int32 -- never read back to the host. See
    # the `mValidWorkNum` note in the kernel signature.
    (work_coord, union_num, work_blk, work_bitmask,
     valid_work_num) = build_q_union_work(q2k, tok_num_per_tile, cu_seqlens_q)

    # Non-contiguous q/k/v are supported (layouts are marked dynamic), but the 16-byte
    # alignment promised to the compiler must actually hold, so canonicalize anything
    # that violates it. A merely-strided-but-aligned tensor passes through untouched --
    # that is the point.
    q, k, v = (align_for_kernel(t) for t in (q, k, v))
    out = torch.zeros(q.shape, device=q.device, dtype=q.dtype)
    # ⚠️ **Pre-filled with `-inf`, not zeros.** The kernel writes one `lse` per (token,
    # head) covered by a work item, and the work table covers `[0, seqlen)` of every
    # sequence x every KV head, so every row *inside* `cu_seqlens_q` is written. Rows
    # beyond `cu_seqlens_q[-1]` are not, and `-inf` is the value that means "saw no key" --
    # the same sentinel the epilogue stores for an all-masked row, and what makes a
    # downstream `exp(s - lse)` zero rather than 1. Zeros would read as a *valid* `lse`.
    lse = torch.full((q_head_num, total_q), float("-inf"),
                     device=q.device, dtype=torch.float32)
    if work_coord.shape[0] == 0:
        return (out, lse) if return_lse else out

    # `cta_num` uses the **static upper bound** (`work_coord.shape[0]`), not the exact
    # count. That is safe *and* sync-free: the output is bitwise identical for any
    # `cta_num`, and the loop bound is read from `mValidWorkNum` on the device, so extra
    # CTAs simply find nothing to do.
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    cta_num = min(sm_count, work_coord.shape[0])

    dtype_str = {torch.bfloat16: "bfloat16", torch.float16: "float16"}[q.dtype]
    # ⚠️ **The key must contain the builder's arguments and nothing else.** Everything
    # passed as a `cutlass.Int32`/`Float32` is a *runtime* scalar, and `to_cute` marks
    # layouts dynamic so strides are runtime parameters too -- shapes and counts do
    # **not** affect codegen. Putting them in the key silently recompiles at ~950 ms a
    # time; the previous forward keyed on `total_q`, `total_k`, `seq_num`, `work_num` and
    # `cta_num`, so every new batch shape paid for a fresh compile. `broadcast_dims`
    # stays because it selects which dims are marked broadcast, which *is* baked in.
    apply_pe = rope_inv_freqs is not None
    # ⚠️ The traversal order is **no longer in the key** -- the union is always walked
    # descending, so there is one variant instead of two (`_build_ws`'s note has the
    # measurement that justified dropping it).
    key = (_m_tile, block_size, head_dim, dtype_str, q_head_per_kv,
           apply_pe, pe_debug, softmax1, use_gate,
           broadcast_dims(q), broadcast_dims(k), broadcast_dims(v))

    args = [to_cute(t) for t in (q, k, v, out)]
    args += [to_cute(lse, assumed_align=4)]
    # `inv_freq` is a `[head_dim // 2]` fp32 table. When PE is off the kernel still needs
    # *an* argument there -- a uniform signature is what lets it skip `Optional` handling --
    # so it gets a **slice of a tensor we already have** rather than a fresh allocation.
    #
    # 🔴 **Safety rests entirely on `const_expr(PE)` compiling the reads away.** If a read
    # of `mInvFreq` ever moves outside `const_expr`, this silently feeds it `lse`'s bytes
    # as frequencies -- *harder* to diagnose than reading zeros, because the values look
    # plausible. Same for `mPeDbg` below.
    # ⚠️ This relies on `lse` being allocated **unconditionally** (`return_lse` only
    # decides whether it is *returned* -- see its docstring). If that ever becomes
    # conditional, this substitution breaks.
    # Four properties have to match and do: dtype (it becomes the cute tensor's type),
    # rank, `leading_dim`, and `broadcast_dims` -- which is in the compile key. Verified
    # bitwise-identical output with the cache at an unchanged entry count.
    inv_freq = rope_inv_freqs if apply_pe else lse.view(-1)[:1]
    args += [to_cute(inv_freq, assumed_align=4, leading_dim=0)]
    # Debug-only scratch (see the `mPeDbg` note in the kernel signature); never written
    # because `PE_DEBUG` gates the store, so an existing `[.., .., ..]` int32 slice serves.
    # ⚠️ When requested, the buffer is the **caller's** -- the kernel writes into it in
    # place, so the return arity never depends on a debug flag.
    # 🔴 **Aliasing, stated explicitly: with debug off this IS `q2k`'s memory.** An
    # unconditional *write* to `mPeDbg` would corrupt the selection.
    pe_dbg = _pe_debug_out if pe_debug else q2k[:1, :1, :1]
    args += [to_cute(pe_dbg, assumed_align=4)]
    # Same placeholder trick as `inv_freq` / `pe_dbg`: with `GATE` off every read sits
    # inside `const_expr(False)` and is compiled away, so an existing fp32 3-D slice
    # serves and nothing is allocated. `lse` is fp32 and allocated unconditionally, which
    # is what makes it usable here; a *write* to `mGate` would corrupt it, and there is
    # none.
    gate_arg = gate if use_gate else lse[:1, :1].unsqueeze(-1)
    args += [to_cute(gate_arg, assumed_align=4)]
    args += [to_cute(t, assumed_align=4, leading_dim=0)
             for t in (cu_seqlens_q.int(), cu_seqlens_k.int())]
    args += [to_cute(work_coord, assumed_align=4),
             to_cute(union_num, assumed_align=4, leading_dim=0),
             to_cute(work_blk, assumed_align=4),
             to_cute(work_bitmask, assumed_align=4),
             to_cute(valid_work_num, assumed_align=4, leading_dim=0)]
    scalars = [cutlass.Float32(sm_scale), cutlass.Int32(cta_num)]
    stream = env_stream()

    fwd = _KERNEL_CACHE.get(key)
    if fwd is None:
        fwd = compile_kernel(
            _build_ws(_m_tile, block_size, head_dim, dtype_str, q_head_per_kv,
                   pe=apply_pe or pe_debug,
                   pe_debug=pe_debug,
                   softmax1=softmax1, gate=use_gate),
            *args, *scalars, stream)
        _KERNEL_CACHE[key] = fwd
    # tvm-ffi injects the ambient stream, so it is compiled in but not passed here.
    fwd(*args, *scalars)
    return (out, lse) if return_lse else out

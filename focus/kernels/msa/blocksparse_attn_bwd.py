"""Fused backward with **warp specialization**: dQ + dK + dV, 1 producer + 2 consumer WGs.

🔴 **Why: the non-WS fused kernel is out of cheap optimizations.** Five consecutive rounds
aimed at instruction count / memory all landed in the noise :
Q/dO double buffering 1.002x, `dp_first` 1.0055x, the PE rotation thread remap 0.9980x, the
`PE_VEC` sweep 0.9894-0.9997x, `sRows` double buffering ~0. The reason is always the same:
**occupancy is 12.5%** (8 of 64 warp slots, with *both* registers and smem pinning it to
1 CTA/SM), so intra-CTA ILP is the only latency-hiding mechanism and it is already spent.

Warp specialization is the one lever that changes that: a producer warpgroup runs the loads
**concurrently with** the consumers' MMAs instead of interleaved with them.

⚠️ **We cannot copy FA4's shape, and the reason is load-bearing.** FA4's producer issues
only **TMA** (`flash_bwd_sm90.py:919-936`), a single-thread instruction driven by a
host-built descriptor -- so one warp suffices and its warpgroup needs just **24 registers**
(`:429-447`). Our Q/dO load is a **row gather** driven by `sRows`, and on this stack:

* ``cute.gather`` is unavailable (design doc section 3);
* TMA ``tile::gather4`` is **documented but unimplemented** -- `helpers.py:617` has the
  docstring and MLIR has the enum, but the Op class does not exist (design doc 2.7c);
* MSA's ``gather4`` PTX is **SM100-only** (design doc 2.10).

⇒ the producer must use ``cp.async``, which **every thread issues for itself**. Measured
(same bytes moved): shrinking the gather from 256
threads to 128 / 64 / 32 costs **1.34x / 2.09x / 3.60x**. So the producer is a full
**warpgroup**, not a warp -- and that is what makes the register budget tight.

**Register budget.** SM90 allows the per-warpgroup limits to sum to at most 512 (FA4 uses
504 for its 3-warpgroup config). With 2 consumers that is ``producer + 2 * consumer <= 512``,
so a 240-register consumer leaves 32 for the producer. ⚠️ Measured on the non-WS kernel: the
consumer wants **248** with PE and 239 without, and deleting the gather from it changed
nothing (**247**) -- the 248 is dominated by the *five accumulators* (192), not by addressing.
So the consumer has to be squeezed with ``setmaxregister``; both counts are parameters here
precisely because that trade has to be swept rather than guessed.

**What the producer owns:** K/V load, Q/dO gather, the `sRows`/`sPe` staging, **and the PE
rotation**. That last one is the second reason for this file: PE costs **1.30x** in the
non-WS kernel and five attempts failed to shave it, because the cost is *having an extra
read-modify-write pass over `sQ` at all*, not how that pass is written. Moving the pass to
the producer takes it off the consumer's critical path entirely.

**Synchronization** is named barriers, not `PipelineCpAsync`: `cp.async` completion is
tracked per issuing thread (`cp_async_wait_group`), so the producer waits for its own copies
and then *arrives* at a barrier the consumers *wait* on. Same shape as FA4's
`dQFullWG0`/`dQEmptyWG0` pair (`flash_bwd_sm90.py:1617-1629`).

⚠️ **Every CTA-wide `cute.arch.barrier()` inherited from the non-WS kernel had to become a
consumer-only named barrier** -- a 384-thread rendezvous inside the consumer branch
deadlocks, since the producer is not there.

🔴 **Correctness gate for every edit here: the 20x mutation test, not racecheck.** Design doc
5.2 (h) is the precedent -- racecheck reported 0 hazards while the mutation test failed 19/19.


"""
from typing import Optional

import torch

from ..common._cute_rt import (
    align_for_kernel,
    broadcast_dims,
    compile_kernel,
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
from .sparse_index import (
    build_block_doc_map,
    build_k2q_csr,
    build_kv_mha_work,
    build_token_block_base,
)

_FUSED_WS_CACHE = {}


def _build_bwd_fused_ws(tile_kv: int, head_dim: int, tile_q: int, dtype_str: str,
                        pe: bool = False, consumer_regs: int = 232,
                        producer_regs: int = 40, producer_threads: int = 128,
                        warp_split: bool = True, gate: bool = False):
    """Build the fused dQ+dK+dV kernel. See the module docstring for the why and the
    measurements; this docstring covers only what the code needs.

    Args:
        tile_kv: KV tile ``TK``, also the selection's block size.
        head_dim: Head dimension ``D``.
        tile_q: Rows per **inner** owner iteration (the GEMM's M). ⚠️ **Must be 64** --
            it is what makes five accumulators fit in 255 registers, and it no longer
            affects the work-item count (that is what the KV-outer all-owner work list
            buys). 128 will not compile.
        dtype_str: ``"bfloat16"`` or ``"float16"``.
        pe: Dynamic position encoding. Rotates ``sQ`` in place by each owner row's own
            ``m * block_size`` angle before the GEMMs, and rotates ``dQ`` **back** by
            ``-m * block_size`` in the epilogue (see the rotation notes in the body).

    Returns:
        A ``@cute.jit`` callable to hand to :func:`compile_kernel`.
    """
    # 🔴 **`warp_split=True` gives the dQ store its own warpgroup, and it is CORRECT.**
    # Roles: `consumer [0, 256) | gather [256, 256 + PROD) | store (trailing 128)`,
    # against `warp_split=False`'s sequential store inside the gather warpgroup.
    # Worth **1.25-1.29x** (round 10, `69cd800`), which is why it is the default.
    #
    # ⚠️ **The comment that used to sit here said the opposite** -- "NOT correct yet",
    # "gated off by default", "faster but wrong", "do not flip the default" -- while the
    # signature already said `True`. It was stale by ten rounds and would have led an
    # auditor to conclude production runs a known-broken kernel. Re-verified on the exact
    # four configurations it named as failing:
    #
    #   config              dQ rel (True vs False)   dQ jitter over 5 runs
    #   [4096] H16/4 D=128        2.58e-06                4.88e-04
    #   [2048] H8/8  D=96         0                       0
    #   [2048] H8/8  D=64         0                       0
    #   [2048] H8/2  D=96         0                       0
    #
    # i.e. atomicAdd-jitter scale, not the 1.7e-2 it claimed, and **not varying** the way
    # the race did. Correctness at the time of the fix was 6/6 across D=64/96/128 x
    # G=1/4/8 x varlen, with **racecheck reporting 0 hazards** in our kernels.
    #
    # ---- the race, kept as history because the diagnosis is the valuable part ----
    #
    # For nine rounds this path was genuinely broken: dQ wrong (rel ~1.7e-2) while
    # **dK/dV stayed correct in every case** -- which localised the fault to the dQ
    # handoff, since they never read `sDQ`/`sDQRows`. The measured failure pattern ruled
    # out every structural hypothesis (not G-dependent: G=1/4/8 on both sides; not simply
    # D-dependent: D=128 failed too on a larger case; not `work_num > cta_num`; not the
    # rotate_half pairing -- every failure was with PE *off*; not a missing WG0-internal
    # barrier -- adding one changed nothing).
    #
    # 🔴 **Root cause (round 10): the K/V load's `BAR_PROD` was not gated by `is_gather`.**
    # That barrier counts `GATHER_THREADS = 128`, but once the store became its own
    # warpgroup **256 threads reached it** -> deadlock/corruption. One `if is_gather:`
    # fixed all five previously-failing cases at once. See the guarded block below.
    #
    # 🔴 **Two diagnostic rules earned here, both worth keeping:**
    #   * **varying error = race, fixed error = formula.** 6 runs of one input gave rel
    #     1.34e-2..1.71e-2 (varying) where the sequential store was 6/6 bit-identical;
    #     racecheck reported ~65k write-write hazards per address against zero.
    #   * **reasoning lost 6-0 on this kernel.** What worked was *bisection* (emptying the
    #     store warpgroup's loop body still hung => the fault is in the handshake, not the
    #     body) and *counters* (ncu proving the two halves were not overlapping). Adding
    #     more barriers never once helped.
    #
    # ⚠️ Note `warp_split=True` also *raises* dynamic PE's cost (1.23-1.24 -> 1.29-1.35):
    # the rotation lives in the gather half, which shrinks from all producer threads to
    # 128. Speed and the PE target pull against each other here (rounds 10-11).
    PE = pe
    # 🔴 **Log-gate.** Two things, and only the second is new work:
    #
    # 1. the gate must be added back when `P` is **recomputed** here. The forward folded
    #    it into the logit, so `lse` already accounts for it -- recomputing `S` without it
    #    gives `P = exp(s - lse)` against an `lse` that assumed `s + g`, i.e. every
    #    probability off by `exp(-g)`. Silent and large.
    # 2. `dgate[t, m] = sum over that block's keys of dS[.., t]` -- a **column** sum of the
    #    `(TK, TQ)` accumulator, which is exactly the orientation this kernel already has.
    #
    # 🔴 **The slot index `m` is `sPe`, already staged per owner row for dynamic PE.** So
    # `GATE` turns the `sPe` staging on independently of `PE`, the same way the forward's
    # `row_pe` counter serves both.
    #
    # ⚠️ `dS` itself is **unchanged** (`dS = P*(dP - delta)`, verified in fp64 against
    # autograd), so dQ/dK/dV need no new terms -- only the recomputed `P` does.
    GATE = gate
    # 🔴 `producer + 2 * consumer <= 512` on SM90 (FA4 uses 504 for its 3-WG config,
    # `flash_bwd_sm90.py:429`). Both are swept, not guessed -- the non-WS consumer wants
    # 248 and deleting its gather changed nothing (247), so the squeeze is real.
    # 🔴 **`producer_regs` adapts to the number of producer warpgroups**, the way FA4 picks
    # 24 vs 32 by configuration (`flash_bwd_sm90.py:429-447`). With a dedicated store
    # warpgroup there are two producer WGs, so `2*40 + 2*232 = 544 > 512` -- the default 40
    # only fits when there is one. 24 is what FA4 gives its (TMA-only) producer.
    # Extra threads beyond `CONS + PROD`: the dedicated store warpgroup when split.
    # ⚠️ Defined here, before the register-budget assert reads it.
    EXTRA_STORE_WG = 128 if warp_split else 0
    PROD_REGS = producer_regs if not warp_split else min(producer_regs, 24)
    # 🔴 **`consumer_regs` is capped by the dynamic budget, which depends on how many
    # producer warpgroups exist.** SM90 allows `sum(per-WG limits) <= 512`, so with 3
    # producer WGs (gather 256 + store 128) the consumers can hold at most
    # `(512 - 3*24) / 2 = 220`. Hardcoding 232 made the assert below fire at
    # `producer_threads=256`. Capping keeps every configuration launchable and lets the
    # sweep find the best gather width -- the PE rotation's cost scales directly with it.
    _nwg_p = (producer_threads + (128 if warp_split else 0)) // 128
    # ⚠️ **Must be a multiple of 8** -- `nvvm.setmaxregister` rejects anything else
    # ("new register size" verification error). The raw cap at 3 producer WGs is 220, which
    # is not 8-aligned; 216 is.
    CONS_REGS = min(consumer_regs, ((512 - _nwg_p * PROD_REGS) // 2) // 8 * 8)
    # 🔴 The producer is a full **warpgroup**, not a warp: `cp.async` is issued per thread,
    # and the probe measured 32 threads at **3.60x** the 256-thread gather (128 -> 1.34x).
    # FA4 gets away with one warp only because TMA is a single-thread instruction.
    # 🔴 **The binding constraint is the STATIC register budget, and it is pure
    # arithmetic that should have been checked before writing any of this**: SM90 has a
    # 64K register file per SM, so a CTA of `T` threads gets `65536 / T` per thread
    # *at compile time*. `setmaxregister` only redistributes that; it cannot enlarge it.
    #
    #   384 threads -> 168/thread   (measured: 33.8 M spill sectors, 7% slower than no WS)
    #   320 threads -> 204/thread
    #   288 threads -> 227/thread
    #   256 threads -> 256/thread
    #
    # Our consumer wants ~248 (five accumulators = 192 of it), so 384 threads was never
    # going to work. ⚠️ FA4 runs 384 threads happily because its consumer is far leaner --
    # copying its thread split without checking our own register demand was the mistake.
    #
    # Trading against the gather probe (`probe_ws_cpasync_bw.py`, cost vs 256 threads):
    # 128 threads 1.34x, 64 threads 2.09x, 32 threads 3.60x.
    # 🔴 **Consumers occupy threads 0..255, the producer is the TAIL.** This ordering is
    # not cosmetic: WGMMA executes per whole 128-thread warpgroup, so a producer at the
    # *front* that is not a multiple of 128 splits a warpgroup between the two roles and
    # the MMA becomes illegal -- measured `CUDA error: an illegal instruction was
    # encountered` with a 64-thread leading producer, which I first (wrongly) blamed
    # entirely on `setmaxregister`'s warpgroup granularity.
    #
    # With the consumers first, the producer may be any size, which is what unlocks the
    # register budget: static per-thread registers are `65536 / total_threads`, and the
    # consumer needs ~248 for its five accumulators.
    #
    #   producer 128 -> 384 threads -> 170/thread  🔴 spill 33.8 M
    #   producer  64 -> 320 threads -> 204/thread
    #   producer  32 -> 288 threads -> 227/thread
    #
    # Against the gather cost (`probe_ws_cpasync_bw.py`, vs a 256-thread gather):
    # 128 -> 1.34x, 64 -> 2.09x, 32 -> 3.60x.
    #
    # ⚠️ **128 is not a tuning knob -- narrower is simply worse.** `gather=64` measured a
    # *lower* PE ratio (1.216 vs 1.293) but is **38 ms slower in BOTH the PE and the noPE
    # case** (106.75/138.00 -> 144.83/176.11): it degrades the noPE denominator by 36% while
    # PE's absolute increment barely moves. A ratio that improves only because its
    # denominator got worse is not an improvement.
    CONS_THREADS = 256          # 2 warpgroups, matching the MMA atom layouts
    PROD_THREADS = producer_threads
    # ⚠️ **`BAR_FULL` / `BAR_EMPTY` involve the consumers + the GATHER half only.** The
    # store half has its own handshake (`BAR_DQF`/`BAR_DQE`); counting it here would make
    # the two pipelines mutually blocking again.
    # 🔴 **When split, the store gets its OWN warpgroup** -- halving one warpgroup measured
    # worse (`barrier` stall 16.09 -> 17.20, 64.58 -> 70.73 ms): the two halves sit in
    # different `if` branches of one warpgroup, so they serialise, and a `bar.sync` inside
    # either stalls the whole warpgroup's issue. ⇒ **a barrier-using role's minimum unit is a
    # warpgroup, not a warp.** (FA4's warp 0 / warp 1 share a warpgroup only because they
    # use mbarrier + TMA -- an async proxy -- instead of `bar.sync`.)
    #
    # ⚠️ `GATHER_THREADS` keeps its old value and `PROD_THREADS` keeps its old *definition
    # site*: a previous attempt moved these two lines earlier so `PROD_THREADS` could read
    # `STORE_THREADS`, and the unsplit path deadlocked even though all three constants were
    # arithmetically identical. Cause never found -- so the extra warpgroup is carried by a
    # separate name (`EXTRA_STORE_WG`) and nothing is reordered.
    GATHER_THREADS = producer_threads
    STORE_THREADS = 128 if warp_split else producer_threads
    ALL_THREADS = CONS_THREADS + GATHER_THREADS
    # ⚠️ The `<= 512` rule is the *dynamic* redistribution limit; the *static* budget
    # (`65536 / total_threads`) is the one that actually bit us. Both must hold.
    if (PROD_THREADS + EXTRA_STORE_WG) % 128 == 0:
        _nwg_prod = (PROD_THREADS + EXTRA_STORE_WG) // 128
        assert _nwg_prod * PROD_REGS + 2 * CONS_REGS <= 512, (
            f"dynamic register budget: {_nwg_prod}*{PROD_REGS} + 2*{CONS_REGS} = "
            f"{_nwg_prod * PROD_REGS + 2 * CONS_REGS} > 512")
    # 🔴 The static budget is the one that actually bit us (33.8 M spill at 384 threads).
    _static_regs = 65536 // (256 + producer_threads)
    # ⚠️ **256 compiles but deadlocks.** Tried as a way at the PE target (the rotation's cost
    # scales with the gather width): it needs `consumer_regs` capped to the 8-aligned 216 and
    # a 640-thread block with 3 producer warpgroups, and then hangs for a reason not chased --
    # 128 already met the speed target, so this was not on the critical path.
    assert producer_threads in (32, 64, 128), (
        f"producer_threads must be 32/64/128; got {producer_threads}")
    # Named barrier ids. ⚠️ 0 is `bar.sync 0`, which `cute.arch.barrier()` (no id) uses and
    # which counts *all* threads in the CTA -- unusable here, see `BAR_CONS`.
    BAR_CONS = 1      # consumers-only rendezvous (replaces every CTA-wide barrier)
    BAR_FULL = 2      # producer -> consumers, **one id per buffer**: 2 and 3
    BAR_EMPTY = 4     # consumers -> producer, one id per buffer: 4 and 5
    BAR_PROD = 6      # producer-internal (sRows visible to its own gather)
    # 🔴 dQ handoff, mirroring FA4's `dQEmptyWG0` / `dQFullWG0` pair
    # (`flash_bwd_sm90.py:1617-1629`): the consumer only writes `acc_dq` to smem, and the
    # PRODUCER does the scatter. Participants = warpgroup 0 (128) + the producer.
    # ⚠️ **One id per buffer**, same reason as `BAR_FULL`/`BAR_EMPTY`: with a single id per
    # direction, "buffer 1 is ready" is indistinguishable from "buffer 0 is ready".
    BAR_DQF = 10      # consumer WG0 -> store half: sDQ[buf] holds this tile's dQ (10, 11)
    BAR_DQE = 12      # store half -> consumer WG0: sDQ[buf] consumed (12, 13)
    BAR_WG0 = 9       # ⚠️ consumer WG0 only (128) -- `BAR_CONS` counts 256 and would hang
    # 🔴 **Split the producer like FA4** (`flash_bwd_sm90.py:766-791`: warp 0 loads,
    # warp 1 stores dQaccum). With both roles on the same threads they serialise --
    # measured **0.48-0.55x**, since each tile is `TQ*D = 8192` atomicAdds.
    # ⚠️ The split is 64/64, not FA4's 96/32, because a **96**-thread gather has no valid
    # `pick_cp_cols` layout at all (16/8/4/2/1 all fail its divisibility conditions).
    # ⚠️ **Only the store half participates in the dQ handshake.** If the gather threads
    # waited on `BAR_DQF` too they would block on the consumer's dQ every tile, which is
    # exactly the serialisation this change removes.
    DQ_BAR_THREADS = 128 + STORE_THREADS

    DT = {"bfloat16": cutlass.BFloat16, "float16": cutlass.Float16}[dtype_str]
    TK, D, TQ = tile_kv, head_dim, tile_q
    VEC_K = 8 if head_dim % 8 == 0 else 1
    thread_num_ck = tile_kv // 64 * 128
    # 🔴 **`tile_kv=64` makes every MMA `atom_layout=(1,1,1)`, which hands BOTH warpgroups
    # the same accumulator coordinates.** That is the exact trap already documented for
    # `dq_mma` (whose `M = TQ = 64` always hit it): the epilogue then atomicAdds every value
    # twice. Measured here as dK/dV rel **1.00** while dQ stayed correct -- dQ was already
    # guarded by `if ctidx < 128`, dK/dV were not.
    #
    # ⇒ At `tile_kv = 64` the dK/dV epilogues need the same warpgroup-0-only guard. Doing
    # that halves the useful MMA width, which is why this is a real trade and not a fix.
    WG_DUP_ACC = (tile_kv // 64) == 1
    # 🔴 The copy layouts belong to the **producer**, so they are sized for its 128 threads,
    # not the 256 the non-WS kernel used. ⚠️ `pick_cp_cols` has three divisibility
    # conditions and the answer genuinely changes with the thread count -- this is the same
    # search that silently mis-partitioned D=96 once (idiom 15f).
    CP_COLS_K = pick_cp_cols(head_dim // VEC_K, GATHER_THREADS, tile_q) if head_dim % 8 == 0 else None
    assert CP_COLS_K is not None, (
        f"no valid cp.async thread layout for head_dim={head_dim}, tile_q={tile_q}, "
        f"producer_threads={PROD_THREADS}")
    CP_COLS_KV = pick_cp_cols(head_dim // VEC_K, GATHER_THREADS, tile_kv) if head_dim % 8 == 0 else None
    assert CP_COLS_KV is not None, (
        f"no valid cp.async thread layout for K/V: head_dim={head_dim}, tile_kv={tile_kv}")
    LA = LayoutEnum.ROW_MAJOR      # K / V / dS as A: (M, K) with K contiguous
    LB = LayoutEnum.ROW_MAJOR      # Q / dO as B: (N, K) with K contiguous -> K-major
    LQT = LayoutEnum.COL_MAJOR     # Q as B for dK: (N=D, K=TQ) -> MN-major
    MA, MB, MQT = (LA.sm90_mma_major_mode(), LB.sm90_mma_major_mode(),
                   LQT.sm90_mma_major_mode())

    @cute.kernel
    def bwd_fused_ws_kernel(
        # Q/dO: (total_q, q_head_num, head_dim); K/V: (total_k, kv_head_num, head_dim)
        mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mDO: cute.Tensor,
        mDK: cute.Tensor,                 # (total_k, kv_head_num, head_dim) fp32
        mDV: cute.Tensor,                 # (total_k, kv_head_num, head_dim) fp32
        mDQ: cute.Tensor,                 # (total_q, q_head_num, head_dim) fp32 accum
        mLSE: cute.Tensor,                # (q_head_num, total_q) fp32
        mDelta: cute.Tensor,              # (q_head_num, total_q) fp32
        mWork: cute.Tensor,               # (work_num, 4) int32: (q_head_idx,
                                          #   kv_block_idx, csr_lo, owner_num)
        mQIdx: cute.Tensor,               # (kv_head_num, nnz) int32 CSR payload
        mPe: cute.Tensor,                 # (kv_head_num, nnz) int32 PE ordinal `m`
        mInvFreq: cute.Tensor,            # (head_dim // 2,) fp32
        # (kv_head_num, total_q, topk) fp32 log-gate, slot-aligned to `q2k` -- read when
        # `GATE`. ⚠️ Like `mInvFreq`, off-path safety rests on `const_expr` eliding the
        # reads; the argument is then a slice of another tensor.
        mGate: cute.Tensor,
        # (kv_head_num, total_q, topk) fp32 **output**, `atomicAdd`-accumulated. Caller
        # zeroes it. ⚠️ Written only when `GATE`; the placeholder must never be written.
        mDGate: cute.Tensor,
        mCuQ: cute.Tensor, mCuK: cute.Tensor,     # (seq_num + 1,) int32
        mKvBlockSeqIdx: cute.Tensor, mKvBlockLocalIdx: cute.Tensor,
        sm_scale: cutlass.Float32,
        q_head_per_kv: cutlass.Int32,
        work_num: cutlass.Int32,
        total_q: cutlass.Int32,
        storage_t: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        cta_num = cute.arch.grid_dim()[0]
        # ⚠️ **Not `block_dim()`** -- that is now 384. The MMA partitioning and the copy
        # layouts below were all sized for the 256 consumer threads, and the producer's
        # gather for its own 128. Deriving either from `block_dim` silently mis-partitions.
        thread_num = CONS_THREADS

        LOG2E = 1.4426950408889634
        scale_log2 = sm_scale * LOG2E

        s_staged = sm90_utils.make_smem_layout_a(LA, (TK, TQ, D), DT, 1)
        # 🔴 **One Q tile, both orientations.** `major_mode_size` makes this single
        # swizzled tile a legal WGMMA B operand **both** K-major (for `S = K @ Q.T`) and
        # MN-major (for `dK = dS @ Q`, via `transpose_view`). That removes `sQt`, which was
        # a *third* copy of Q stored transposed -- same trick as dQ's K/K.T (idiom 16).
        q_staged = q_sm90_utils.make_smem_layout(
            DT, LB, (TQ, D), stage=None, major_mode_size=D // (TK // 64))
        ds_staged = sm90_utils.make_smem_layout_a(LA, (TK, D, TQ), DT, 1)
        # dS in the OTHER orientation, for dQ's A operand. Same bytes as `sP` (aliased) --
        # `P` is dead after dV's GEMM, which is what the barrier between them protects.
        dst_staged = sm90_utils.make_smem_layout_a(
            LA, (TQ, max(D, TK), TK), DT, 1)

        # Both (TK, TQ) GEMMs share one MMA config: S = K @ Q.T and dP.T = V @ dO.T
        # have the same shape
        sdp_mma = sm90_utils.make_trivial_tiled_mma(
            DT, DT, MA, MB, cutlass.Float32,
            atom_layout_mnk=(TK // 64, 1, 1), tiler_mn=(64, TQ))
        # dQ = dS.T @ K: M = TQ (tokens), N = D, K = TK (keys). A is dS.T (TQ, TK) --
        # which is why `sDSt` has to exist as real storage, see the module docstring.
        # 🔴 **`M = TQ = 64` is one warpgroup's worth, but the CTA has two -- and with
        # `atom_layout_mnk=(1, 1, 1)` the second warpgroup gets the SAME accumulator
        # coordinates as the first.** Probed directly: `partition_C` hands tid 0 and tid 128
        # both row 0, tid 127 and tid 255 both row 55. So a naive epilogue atomicAdds every
        # value **twice** (measured: dQ non-zero but rel 1.00, i.e. 2x off after the
        # reference's normalisation).
        #
        # The other MMAs here have `M = TK = 128` and split on M, so they never hit this.
        # Splitting dQ on N instead (`atom_layout=(1, 2, 1)`) fixed D=128 but broke D=64/96
        # (`failed to partition input`), so the fix lives in the **epilogue**: keep
        # `(1, 1, 1)` and let only the first warpgroup store. See `n_q` / `WG0_ONLY` below.
        dq_mma = sm90_utils.make_trivial_tiled_mma(
            DT, DT, MA, MQT, cutlass.Float32,
            atom_layout_mnk=(1, 1, 1), tiler_mn=(64, D))
        # dV = P @ dO: same shape as dK = dS @ Q, so the same MMA config serves both --
        # A is (TK, TQ), B is (TQ, D) fed MN-major through a transposed view.
        dv_mma = sm90_utils.make_trivial_tiled_mma(
            DT, DT, MA, MQT, cutlass.Float32,
            atom_layout_mnk=(TK // 64, 1, 1), tiler_mn=(64, D))
        dk_mma = sm90_utils.make_trivial_tiled_mma(
            DT, DT, MA, MQT, cutlass.Float32,
            atom_layout_mnk=(TK // 64, 1, 1), tiler_mn=(64, D))

        cp_atom_k = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            DT, num_bits_per_copy=128)
        # Q/dO gather (TQ rows) and K/V load (TK rows) need separate layouts: the row
        # count differs, and `pick_cp_cols` constrains `tile_rows % (threads // cols)`.
        cp_tiled_k = cute.make_tiled_copy_tv(
            cp_atom_k,
            cute.make_ordered_layout((GATHER_THREADS // CP_COLS_K, CP_COLS_K),
                                     order=(1, 0)),
            cute.make_layout((1, VEC_K)))
        cp_tiled_kv = cute.make_tiled_copy_tv(
            cp_atom_k,
            cute.make_ordered_layout((GATHER_THREADS // CP_COLS_KV, CP_COLS_KV),
                                     order=(1, 0)),
            cute.make_layout((1, VEC_K)))
        # ⚠️ Producer threads are 0..127 already, so `tidx` is the right slice index here.
        # 🔴 **Producer-local thread id.** The producer now sits in the TAIL
        # (`CONS_THREADS ..`) while its copy layouts are built for `0 .. PROD_THREADS-1`.
        # Feeding the raw `tidx` mis-partitions the copy -- silently, since every
        # coordinate stays in range for *some* thread.
        ptidx = tidx - CONS_THREADS
        # Producer roles: the low half gathers, the high half scatters dQ. Each indexes
        # from 0; `gtidx` is clamped because the store threads still flow through the copy
        # slice expression at trace time.
        # 🔴 **Without the split, `is_store` must be true for EVERYONE too.** Using
        # `not is_gather` as the store guard makes the roles mutually exclusive, which
        # deadlocks the unsplit path: nobody enters the store blocks and the consumer waits
        # on `BAR_DQF` forever (measured: 100% GPU, zero output).
        # 🔴 Roles when split: `consumer [0,256) | gather [256,256+PROD) | store [tail 128)`.
        # The store is the LAST warpgroup, so the gather keeps `ptidx` unchanged and the
        # unsplit path is bit-identical to before (`is_gather`/`is_store` both `True`,
        # `stidx == ptidx`).
        is_gather = ptidx < GATHER_THREADS if cutlass.const_expr(warp_split) else True
        is_store = (tidx >= CONS_THREADS + PROD_THREADS
                    if cutlass.const_expr(warp_split) else True)
        stidx = (tidx - CONS_THREADS - PROD_THREADS
                 if cutlass.const_expr(warp_split) else ptidx)
        gtidx = ptidx if is_gather else cutlass.Int32(0)
        cp_thr_k = cp_tiled_k.get_slice(gtidx)
        cp_thr_kv = cp_tiled_kv.get_slice(gtidx)

        smem = utils.SmemAllocator()
        st = smem.allocate(storage_t)
        sK = st.sK.get_tensor(s_staged.outer, swizzle=s_staged.inner)
        sV = st.sV.get_tensor(s_staged.outer, swizzle=s_staged.inner)
        # 🔴 Two independent tensors per buffer rather than a staged layout: the WGMMA
        # fragments below are built once, outside the loop, from a *specific* tensor -- a
        # runtime stage index cannot be threaded through them. So the whole inner body is
        # instantiated twice (`_body(0)` / `_body(1)`) and the DSL folds the choice at
        # compile time. ⚠️ That doubles the compiled body; measured compile time is what to
        # watch if a third stage is ever wanted.
        sQ_b = (st.sQ.get_tensor(q_staged.outer, swizzle=q_staged.inner),
                st.sQ1.get_tensor(q_staged.outer, swizzle=q_staged.inner))
        sDO_b = (st.sDO.get_tensor(q_staged.outer, swizzle=q_staged.inner),
                 st.sDO1.get_tensor(q_staged.outer, swizzle=q_staged.inner))
        sDS = st.sDS.get_tensor(ds_staged.outer, swizzle=ds_staged.inner)
        sP = st.sP.get_tensor(ds_staged.outer, swizzle=ds_staged.inner)
        # ⚠️ **`sDSt` has its own storage, deliberately.** It *could* alias `sP` (dead once
        # dV's GEMM retires) and the first version did exactly that, saving 16 KB. But the
        # alias needs a `barrier()` between dV's GEMM and the `dS` store, and `barrier` was
        # this kernel's **largest** stall: 5.82 against `long_scoreboard`'s 3.10, with 7
        # barriers per inner tile. smem was never the binding resource (133 of 227 KB), so
        # spending 16 KB to drop one barrier is the right way round.
        #
        # Measured: **1.011-1.025x, median 1.019x**; stall 5.82 -> 5.59, 69.46 -> 68.12 ms.
        # ⚠️ Modest, and worth knowing why: a `barrier()` costs the *tail* of the warps
        # arriving late, not a fixed slot, so removing 1 of 7 does not give 1/7.
        #
        # ❌ Also tried: double-buffering `sRows` to drop the barrier *before* its store
        # (+256 B). Correct, but **1.018x -- no gain over this alone**, so it was dropped
        # during profiling. The remaining 4 barriers are genuine data
        # dependencies: `sP` write -> dV GEMM, `sDS`/`sDSt` write -> dK/dQ GEMM, `sRows`
        # write -> read, and end-of-iteration before `sQ`/`sDO` are overwritten.
        sDSt = st.sDSt.get_tensor(dst_staged.outer, swizzle=dst_staged.inner)
        # This pack's row ids (global token ids), staged into smem for indirect
        # addressing
        # Both entries alias the single buffer: the indexing below stays uniform with the
        # rest of the kernel, while the storage is shared (see the struct note).
        _sDQ = st.sDQ.get_tensor(cute.make_layout((TQ, D)))
        _sDQR = st.sDQRows.get_tensor(cute.make_layout(TQ))
        sDQ_b = (_sDQ, _sDQ)
        sDQRows_b = (_sDQR, _sDQR)
        sRows_b = (st.sRows.get_tensor(cute.make_layout(TQ)),
                   st.sRows1.get_tensor(cute.make_layout(TQ)))
        sPe_b = (st.sPe.get_tensor(cute.make_layout(TQ)),
                 st.sPe1.get_tensor(cute.make_layout(TQ)))

        # 🔴 **Consumer-local thread id.** The MMA atom layouts expect 0..255; feeding the
        # raw 128..383 would partition the accumulators wrongly -- and silently, since every
        # coordinate would still be in range for *some* thread.
        # Consumers are 0..255 already, so no remap is needed for the MMA slices.
        ctidx = tidx
        thr_sdp = sdp_mma.get_slice(ctidx)
        thr_dk = dk_mma.get_slice(ctidx)
        thr_dv = dv_mma.get_slice(ctidx)
        thr_dq = dq_mma.get_slice(ctidx)
        tSrK = thr_sdp.make_fragment_A(thr_sdp.partition_A(sK))[None, None, None, 0]
        tPrV = thr_sdp.make_fragment_A(thr_sdp.partition_A(sV))[None, None, None, 0]
        # ⚠️ One fragment set per buffer -- a WGMMA fragment is bound to a concrete tensor
        # at build time, so a runtime stage index cannot be threaded through it.
        tSrQ_b = tuple(thr_sdp.make_fragment_B(thr_sdp.partition_B(x)) for x in sQ_b)
        tPrO_b = tuple(thr_sdp.make_fragment_B(thr_sdp.partition_B(x)) for x in sDO_b)
        tKrS = thr_dk.make_fragment_A(thr_dk.partition_A(sDS))[None, None, None, 0]
        tVrP = thr_dv.make_fragment_A(thr_dv.partition_A(sP))[None, None, None, 0]
        # dV's B operand is dO in the **other** orientation -- transposed view of the same
        # bytes, exactly like dK's Q (idiom 16).
        tVrO_b = tuple(thr_dv.make_fragment_B(thr_dv.partition_B(
            layout_utils.transpose_view(x))) for x in sDO_b)
        tKrQ_b = tuple(thr_dk.make_fragment_B(thr_dk.partition_B(
            layout_utils.transpose_view(x))) for x in sQ_b)

        acc_dk = cute.make_rmem_tensor(thr_dk.partition_shape_C((TK, D)),
                                       cutlass.Float32)
        # 🔴 The second output accumulator -- this is what merging costs, and why
        # `tile_q = 64` is mandatory: `acc_s 32 + acc_dp 32 + acc_dk 64 + acc_dv 64 = 192`
        # reg/thread. At `tile_q = 128` it would be 256, over SM90's 255 limit.
        acc_dv = cute.make_rmem_tensor(thr_dv.partition_shape_C((TK, D)),
                                       cutlass.Float32)
        # 🔴 **The fifth accumulator, and it only fits because `acc_dp` dies first.**
        # acc_s 32 + acc_dp 32 + acc_dv 64 + acc_dk 64 + acc_dq 32 = 224 naively, +36 for
        # addressing = 260 > 255. `acc_dp` is dead once `dS` is formed, so the compiler
        # reuses its registers -- measured 242, zero spill. ⚠️ Unlike dV/dK, `acc_dq` does
        # **not** live across the inner loop: it is atomicAdd-ed out per tile, because a
        # token's dQ gets contributions from KV blocks handled by *other* work items.
        # 🔴 **`acc_dq` is allocated inside the consumer branch, not here.** Hoisted, it is
        # live across the whole kernel for *both* warpgroups even though only warpgroup 0
        # ever stores it (`atom_layout=(1,1,1)` gives both the same coordinates). With
        # 384 threads the compiler's static budget is 65536/384 = **168 reg/thread**, and
        # `setmaxregister_increase` can only redistribute what was reserved -- it cannot
        # conjure more. Measured spill: **33.8 M sectors**, which is what made the first
        # pipelined WS version 7% slower despite occupancy going 12.5% -> 18.75%.
        acc_dq = cute.make_rmem_tensor(thr_dq.partition_shape_C((TQ, D)),
                                       cutlass.Float32)
        tQcQ = thr_dq.partition_C(cute.make_identity_tensor((TQ, D)))
        n_q = cute.size(tQcQ)
        tScS = thr_sdp.partition_C(cute.make_identity_tensor((TK, TQ)))
        tOcO = thr_dk.partition_C(cute.make_identity_tensor((TK, D)))
        n_s = cute.size(tScS)
        # Value-mode extents; the mask loop iterates (a, r, b) to hoist per-column work.
        NV0 = cute.size(tScS, mode=[0, 0])
        NROW = cute.size(tScS, mode=[0, 1])
        NV2 = cute.size(tScS, mode=[0, 2])
        n_o = cute.size(tOcO)

        # ============================ role dispatch ============================
        # 🔴 warpgroup 0 (threads 0..127) is the **producer**; 1 and 2 are consumers.
        # ⚠️ `make_warp_uniform` is required -- branching on a non-uniform value inside a
        # warp is undefined for the warpgroup-wide instructions below (FA4 does the same,
        # `flash_bwd_sm90.py:679`).
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # The store warpgroup lives past the gather, so "not a consumer" still selects it.
        is_producer = warp_idx >= (CONS_THREADS // 32)
        if is_producer:
            # 🔴 **`setmaxregister` needs WARPGROUP granularity (128 threads).** With a
            # 64-thread producer it is half a warpgroup and the instruction is illegal --
            # measured `CUDA error: an illegal instruction was encountered`. So at
            # `PROD_THREADS < 128` we skip the redistribution entirely and rely on the
            # static budget alone (320 threads -> 204/thread, vs 168 at 384).
            # ⚠️ `setmaxregister` acts on a whole warpgroup, so it is only legal when the
            # producer is a multiple of 128. Below that the static budget
            # (`65536 / ALL_THREADS`) is all we get -- which is fine, because a smaller
            # producer *raises* that budget, which is the whole point of shrinking it.
            if cutlass.const_expr(PROD_THREADS % 128 == 0):
                cute.arch.setmaxregister_decrease(PROD_REGS)
            # ---------------------------- PRODUCER ----------------------------
            # Owns: K/V load, `sRows`/`sPe` staging, Q/dO gather, and (with PE) the
            # rotation. The consumers never touch gmem for operands.
            for w in cutlass.range(cta, work_num, cta_num, unroll=1):
                q_head_idx = mWork[(w, 0)]
                kv_head_idx = q_head_idx // q_head_per_kv
                kv_block_idx = mWork[(w, 1)]
                csr_lo = mWork[(w, 2)]
                owner_num = mWork[(w, 3)]

                # `bos_q` cancels algebraically in the causal test, so the simplified form
                # is used directly (see packed dV's note)
                seq_idx = mKvBlockSeqIdx[kv_block_idx]
                kv_block_local_idx = mKvBlockLocalIdx[kv_block_idx]
                eos_q = mCuQ[seq_idx + 1]
                bos_k, eos_k = mCuK[seq_idx], mCuK[seq_idx + 1]
                seqlen_k = eos_k - bos_k
                causal_hi = seqlen_k - eos_q     # kg <= row + causal_hi
                k_lo = kv_block_local_idx * TK
                # 🔴 **Gather half only.** The K/V load and its `BAR_PROD` (which counts
                # `GATHER_THREADS`) sit in the producer branch, so once the store becomes its
                # own warpgroup **256 threads reach a barrier counting 128** -> deadlock.
                # Found by bisection: emptying the store loop body still hung, which pointed at
                # the handshake rather than the body.
                if is_gather:
                    tKs = cp_thr_kv.partition_D(sK[None, None, 0])
                    tVs = cp_thr_kv.partition_D(sV[None, None, 0])
                    tKc = cp_thr_kv.partition_S(cute.make_identity_tensor((TK, D)))
                    for mm in cutlass.range_constexpr(cute.size(tKs, mode=[1])):
                        for kk in cutlass.range_constexpr(cute.size(tKs, mode=[2])):
                            rr = tKc[0, mm, kk][0]
                            cc = tKc[0, mm, kk][1]
                            inb = (k_lo + rr) < seqlen_k
                            dKd = tKs[None, mm, kk]
                            dVd = tVs[None, mm, kk]
                            if inb:
                                gpK = cute.make_ptr(
                                    DT, (mK.iterator + mK.layout((bos_k + k_lo + rr, kv_head_idx, cc))).toint(),
                                    cute.AddressSpace.gmem, assumed_align=16)
                                gpV = cute.make_ptr(
                                    DT, (mV.iterator + mV.layout((bos_k + k_lo + rr, kv_head_idx, cc))).toint(),
                                    cute.AddressSpace.gmem, assumed_align=16)
                                cute.copy(cp_tiled_kv, cute.make_tensor(gpK, dKd.layout),
                                          cute.make_tensor(dKd.iterator.align(16), dKd.layout))
                                cute.copy(cp_tiled_kv, cute.make_tensor(gpV, dVd.layout),
                                          cute.make_tensor(dVd.iterator.align(16), dVd.layout))
                            else:
                                for zz in cutlass.range_constexpr(VEC_K):
                                    dKd[zz] = DT(0.0)
                                    dVd[zz] = DT(0.0)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    # 🔴 **Producer-only.** A bare `cute.arch.barrier()` here is `bar.sync 0`,
                    # which waits for **all 384** threads -- the consumers are not here, so it
                    # deadlocks. (It did: first run hung at 100% GPU with no output.) The store
                    # only has to be visible to the producer's own subsequent work; making it
                    # visible to the consumers is `BAR_FULL`'s job.
                    cute.arch.barrier(barrier_id=BAR_PROD,
                                      number_of_threads=GATHER_THREADS)
                # ⚠️ K/V has **no** `BAR_EMPTY` handshake: it is written once per work
                # item, before the first tile's `BAR_FULL`, and the consumers' last read of
                # it (dQ's `transpose_view(sK)`) is ordered by that same tile's barriers.
                tile_num = (owner_num + TQ - 1) // TQ
                # 🔴 **Software pipeline: the producer runs one tile ahead.**
                # Without this the two sides strictly alternate and WS is a pure loss --
                # measured `barrier` stall 16.49 vs the non-WS kernel's 4.66, and the kernel
                # came out 14-18% *slower* than no WS at all.
                #
                # ⚠️ **The two buffer variants are emitted inline, not via a helper.** The
                # DSL rejects closure capture inside staged control flow
                # (`error[SCOPE_CLOSURE_CAPTURE]`), and these bodies reference dozens of
                # enclosing names -- passing them all as arguments is worse than duplication.
                #
                # Barrier ids are **per buffer** (`BAR_FULL + buf`, `BAR_EMPTY + buf`): with
                # one id per direction, "buffer 1 ready" is indistinguishable from "buffer 0
                # ready" and the pipeline collapses back to lockstep.
                # 🔴 Gather half only: `BAR_FULL`/`BAR_EMPTY` count
                # `CONS_THREADS + GATHER_THREADS`.
                if tile_num > 0 and is_gather:
                    ot = cutlass.Int32(0)
                    ot_lo = ot * TQ
                    for r in cutlass.range(gtidx, TQ, GATHER_THREADS, unroll=1):
                        oi = ot_lo + r
                        sRows_b[0][r] = (mQIdx[(kv_head_idx, csr_lo + oi)] if oi < owner_num
                                    else cutlass.Int32(-1))
                        if cutlass.const_expr(PE or GATE):
                            # 🔴 **The PE ordinal comes free with the CSR.** `build_k2q_csr`
                            # computed `m` from the slot index of the *descending* `q2k` row and
                            # carried it through the transpose -- exactly the reason `k2q_pe`
                            # exists (design doc 5.1). No counter, no rescan.
                            sPe_b[0][r] = (mPe[(kv_head_idx, csr_lo + oi)] if oi < owner_num
                                      else cutlass.Int32(0))
                    # `sRows_b[0]` must be visible to the gather below, which is *within* the
                    # producer -- so this is a producer-only rendezvous.
                    cute.arch.barrier(barrier_id=BAR_PROD,
                                      number_of_threads=GATHER_THREADS)
                    tQs = cp_thr_k.partition_D(sQ_b[0])
                    tOs = cp_thr_k.partition_D(sDO_b[0])
                    tQc = cp_thr_k.partition_S(cute.make_identity_tensor((TQ, D)))
                    for mm in cutlass.range_constexpr(cute.size(tQs, mode=[1])):
                        for kk in cutlass.range_constexpr(cute.size(tQs, mode=[2])):
                            rr = tQc[0, mm, kk][0]
                            cc = tQc[0, mm, kk][1]
                            row_a = sRows_b[0][rr]
                            ok_a = row_a >= 0
                            dQd = tQs[None, mm, kk]
                            dOd = tOs[None, mm, kk]
                            if ok_a:
                                gpQ = cute.make_ptr(
                                    DT, (mQ.iterator + mQ.layout((row_a, q_head_idx, cc))).toint(),
                                    cute.AddressSpace.gmem, assumed_align=16)
                                gpO = cute.make_ptr(
                                    DT, (mDO.iterator + mDO.layout((row_a, q_head_idx, cc))).toint(),
                                    cute.AddressSpace.gmem, assumed_align=16)
                                cute.copy(cp_tiled_k, cute.make_tensor(gpQ, dQd.layout),
                                          cute.make_tensor(dQd.iterator.align(16), dQd.layout))
                                cute.copy(cp_tiled_k, cute.make_tensor(gpO, dOd.layout),
                                          cute.make_tensor(dOd.iterator.align(16), dOd.layout))
                            else:
                                for zz in cutlass.range_constexpr(VEC_K):
                                    dQd[zz] = DT(0.0)
                                    dOd[zz] = DT(0.0)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    if cutlass.const_expr(PE):
                        cute.arch.barrier(barrier_id=BAR_PROD,
                                          number_of_threads=GATHER_THREADS)
                        # 🔴 **Producer-wide rendezvous, and it is a correctness fix, not hygiene.**
                        # `cp_async_wait_group(0)` tracks completion **per issuing thread**, but the copy
                        # above is tiled by `cp_tiled_k` (`CP_COLS_K` columns per thread) while the rotation
                        # below is tiled as `i = gtidx + j * GATHER_THREADS` -- *different* mappings, so a
                        # thread's read-modify-write of `sQ` touches entries **another** thread copied. Its
                        # own wait says nothing about those.
                        # ⚠️ It is **PE-only** because only PE reads `sQ` inside the producer; without it the
                        # consumers' `BAR_FULL` is the first read and already orders everything.
                        # Found by `compute-sanitizer --tool racecheck`: 108 hazards before, 0 after, and it
                        # is what made `dq` non-reproducible (19/19 repeats differing, spread 6.2e-01, at
                        # fp16/D=32/Lq=515). ⚠️ **D=128 had 66 hazards while `dq` stayed bitwise stable** --
                        # i.e. most shapes were correct *by luck*, which is exactly the §2.24 pattern: run
                        # racecheck before theorising, because the symptom's absence proves nothing.
                        # ⚠️ Producer-sized: 128 threads, not the non-WS kernel's 256.
                        RPT = TQ * (D // 2) // GATHER_THREADS     # compile-time constant
                        for j in cutlass.range_constexpr(RPT):
                            i = gtidx + j * GATHER_THREADS
                            r = i // (D // 2)
                            c = i % (D // 2)
                            m_r = sPe_b[0][r]
                            ang = cutlass.Float32(m_r) * cutlass.Float32(TK) * mInvFreq[c]
                            cs = cute.math.cos(ang, fastmath=True)
                            sn = cute.math.sin(ang, fastmath=True)
                            x1 = cutlass.Float32(sQ_b[0][(r, c)])
                            x2 = cutlass.Float32(sQ_b[0][(r, c + D // 2)])
                            sQ_b[0][(r, c)] = DT(x1 * cs - x2 * sn)
                            sQ_b[0][(r, c + D // 2)] = DT(x2 * cs + x1 * sn)
                    # (no barrier here: `BAR_FULL` below already orders the rotation
                    # against every consumer read, and a bare one would deadlock)
                    cute.arch.barrier_arrive(barrier_id=BAR_FULL,
                                             number_of_threads=ALL_THREADS)
                for ot2 in cutlass.range(1, tile_num, 1, unroll=1):
                    if ot2 % 2 == 1:
                        # 🔴 **dQ scatter for the PREVIOUS tile, interleaved with this
                        # fill.** The scatter that used to sit on the MMA warps now runs here
                        # (design doc 2.23 measured it at 19-21% of the kernel), and this is
                        # also what takes `acc_dq` out of the consumer's register budget --
                        # FA4's ceiling arithmetic gives 240 and our consumer wanted ~248.
                        #
                        # ⚠️ **Interleaved, not appended.** Draining all the handoffs *after*
                        # the fills deadlocks: `sDQ` is one buffer, so the consumer's tile 1
                        # waits for the producer to consume tile 0 while the producer is still
                        # filling. FA4 sidesteps this by giving the store its own warp; inline
                        # is the smaller change.
                        #
                        # `sRows` parity must match the tile stored: tile `t` used buffer
                        # `t & 1`, and here `t = ot2 - 1`.
                        # 🔴 **Store half only.** `BAR_DQF`/`BAR_DQE` count `128 + STORE_THREADS`,
                        # so the gather threads must not enter -- they would block on a barrier
                        # they are not counted in, which is a deadlock.
                        if is_store:
                            cute.arch.barrier(barrier_id=BAR_DQF,
                                              number_of_threads=DQ_BAR_THREADS)
                            for i3 in cutlass.range(stidx, TQ * D, STORE_THREADS, unroll=1):
                                r3 = i3 // D
                                c3 = i3 - r3 * D
                                row3 = sDQRows_b[0][r3]
                                if row3 >= 0:
                                    cute.arch.atomic_add(
                                        mDQ.iterator + mDQ.layout((row3, q_head_idx, c3)),
                                        sDQ_b[0][(r3, c3)])
                            cute.arch.barrier_arrive(barrier_id=BAR_DQE,
                                                     number_of_threads=DQ_BAR_THREADS)
                        # 🔴 **`ot2 >= 2` guard, and its absence deadlocks.** With 2 buffers
                        # the one about to be filled was last *used* at `ot2 - 2`, so there is
                        # a release to collect only from `ot2 = 2` on. Waiting at `ot2 = 1`
                        # blocks on a buffer no consumer has ever touched -- measured as a
                        # 12-minute hang at 100% GPU with no output.
                        if ot2 >= 2 and is_gather:
                            cute.arch.barrier(barrier_id=BAR_EMPTY + 1,
                                              number_of_threads=ALL_THREADS)
                        ot = ot2
                        # 🔴 Gather half only: these fill `sQ`/`sDO`/`sRows` and signal `BAR_FULL`,
                        # which counts `CONS_THREADS + GATHER_THREADS`.
                        if is_gather:
                            ot_lo = ot * TQ
                            for r in cutlass.range(gtidx, TQ, GATHER_THREADS, unroll=1):
                                oi = ot_lo + r
                                sRows_b[1][r] = (mQIdx[(kv_head_idx, csr_lo + oi)] if oi < owner_num
                                            else cutlass.Int32(-1))
                                if cutlass.const_expr(PE or GATE):
                                    # 🔴 **The PE ordinal comes free with the CSR.** `build_k2q_csr`
                                    # computed `m` from the slot index of the *descending* `q2k` row and
                                    # carried it through the transpose -- exactly the reason `k2q_pe`
                                    # exists (design doc 5.1). No counter, no rescan.
                                    sPe_b[1][r] = (mPe[(kv_head_idx, csr_lo + oi)] if oi < owner_num
                                              else cutlass.Int32(0))
                            # `sRows_b[1]` must be visible to the gather below, which is *within* the
                            # producer -- so this is a producer-only rendezvous.
                            cute.arch.barrier(barrier_id=BAR_PROD,
                                              number_of_threads=GATHER_THREADS)
                            tQs = cp_thr_k.partition_D(sQ_b[1])
                            tOs = cp_thr_k.partition_D(sDO_b[1])
                            tQc = cp_thr_k.partition_S(cute.make_identity_tensor((TQ, D)))
                            for mm in cutlass.range_constexpr(cute.size(tQs, mode=[1])):
                                for kk in cutlass.range_constexpr(cute.size(tQs, mode=[2])):
                                    rr = tQc[0, mm, kk][0]
                                    cc = tQc[0, mm, kk][1]
                                    row_a = sRows_b[1][rr]
                                    ok_a = row_a >= 0
                                    dQd = tQs[None, mm, kk]
                                    dOd = tOs[None, mm, kk]
                                    if ok_a:
                                        gpQ = cute.make_ptr(
                                            DT, (mQ.iterator + mQ.layout((row_a, q_head_idx, cc))).toint(),
                                            cute.AddressSpace.gmem, assumed_align=16)
                                        gpO = cute.make_ptr(
                                            DT, (mDO.iterator + mDO.layout((row_a, q_head_idx, cc))).toint(),
                                            cute.AddressSpace.gmem, assumed_align=16)
                                        cute.copy(cp_tiled_k, cute.make_tensor(gpQ, dQd.layout),
                                                  cute.make_tensor(dQd.iterator.align(16), dQd.layout))
                                        cute.copy(cp_tiled_k, cute.make_tensor(gpO, dOd.layout),
                                                  cute.make_tensor(dOd.iterator.align(16), dOd.layout))
                                    else:
                                        for zz in cutlass.range_constexpr(VEC_K):
                                            dQd[zz] = DT(0.0)
                                            dOd[zz] = DT(0.0)
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(0)
                            if cutlass.const_expr(PE):
                                cute.arch.barrier(barrier_id=BAR_PROD,
                                                  number_of_threads=GATHER_THREADS)
                                # 🔴 **Producer-wide rendezvous, and it is a correctness fix, not hygiene.**
                        # `cp_async_wait_group(0)` tracks completion **per issuing thread**, but the copy
                        # above is tiled by `cp_tiled_k` (`CP_COLS_K` columns per thread) while the rotation
                        # below is tiled as `i = gtidx + j * GATHER_THREADS` -- *different* mappings, so a
                        # thread's read-modify-write of `sQ` touches entries **another** thread copied. Its
                        # own wait says nothing about those.
                        # ⚠️ It is **PE-only** because only PE reads `sQ` inside the producer; without it the
                        # consumers' `BAR_FULL` is the first read and already orders everything.
                        # Found by `compute-sanitizer --tool racecheck`: 108 hazards before, 0 after, and it
                        # is what made `dq` non-reproducible (19/19 repeats differing, spread 6.2e-01, at
                        # fp16/D=32/Lq=515). ⚠️ **D=128 had 66 hazards while `dq` stayed bitwise stable** --
                        # i.e. most shapes were correct *by luck*, which is exactly the §2.24 pattern: run
                        # racecheck before theorising, because the symptom's absence proves nothing.
                        # ⚠️ Producer-sized: 128 threads, not the non-WS kernel's 256.
                                RPT = TQ * (D // 2) // GATHER_THREADS     # compile-time constant
                                for j in cutlass.range_constexpr(RPT):
                                    i = gtidx + j * GATHER_THREADS
                                    r = i // (D // 2)
                                    c = i % (D // 2)
                                    m_r = sPe_b[1][r]
                                    ang = cutlass.Float32(m_r) * cutlass.Float32(TK) * mInvFreq[c]
                                    cs = cute.math.cos(ang, fastmath=True)
                                    sn = cute.math.sin(ang, fastmath=True)
                                    x1 = cutlass.Float32(sQ_b[1][(r, c)])
                                    x2 = cutlass.Float32(sQ_b[1][(r, c + D // 2)])
                                    sQ_b[1][(r, c)] = DT(x1 * cs - x2 * sn)
                                    sQ_b[1][(r, c + D // 2)] = DT(x2 * cs + x1 * sn)
                            # (no barrier here: `BAR_FULL` below already orders the rotation
                            # against every consumer read, and a bare one would deadlock)
                            cute.arch.barrier_arrive(barrier_id=BAR_FULL + 1,
                                                     number_of_threads=ALL_THREADS)
                    else:
                        # 🔴 **dQ scatter for the PREVIOUS tile, interleaved with this
                        # fill.** The scatter that used to sit on the MMA warps now runs here
                        # (design doc 2.23 measured it at 19-21% of the kernel), and this is
                        # also what takes `acc_dq` out of the consumer's register budget --
                        # FA4's ceiling arithmetic gives 240 and our consumer wanted ~248.
                        #
                        # ⚠️ **Interleaved, not appended.** Draining all the handoffs *after*
                        # the fills deadlocks: `sDQ` is one buffer, so the consumer's tile 1
                        # waits for the producer to consume tile 0 while the producer is still
                        # filling. FA4 sidesteps this by giving the store its own warp; inline
                        # is the smaller change.
                        #
                        # `sRows` parity must match the tile stored: tile `t` used buffer
                        # `t & 1`, and here `t = ot2 - 1`.
                        # 🔴 **Store half only.** `BAR_DQF`/`BAR_DQE` count `128 + STORE_THREADS`,
                        # so the gather threads must not enter -- they would block on a barrier
                        # they are not counted in, which is a deadlock.
                        if is_store:
                            cute.arch.barrier(barrier_id=BAR_DQF,
                                              number_of_threads=DQ_BAR_THREADS)
                            for i3 in cutlass.range(stidx, TQ * D, STORE_THREADS, unroll=1):
                                r3 = i3 // D
                                c3 = i3 - r3 * D
                                row3 = sDQRows_b[1][r3]
                                if row3 >= 0:
                                    cute.arch.atomic_add(
                                        mDQ.iterator + mDQ.layout((row3, q_head_idx, c3)),
                                        sDQ_b[1][(r3, c3)])
                            cute.arch.barrier_arrive(barrier_id=BAR_DQE,
                                                     number_of_threads=DQ_BAR_THREADS)
                        # (even `ot2` here is always >= 2, so no guard is needed)
                        if is_gather:
                            cute.arch.barrier(barrier_id=BAR_EMPTY,
                                              number_of_threads=ALL_THREADS)
                        ot = ot2
                        # 🔴 Gather half only: these fill `sQ`/`sDO`/`sRows` and signal `BAR_FULL`,
                        # which counts `CONS_THREADS + GATHER_THREADS`.
                        if is_gather:
                            ot_lo = ot * TQ
                            for r in cutlass.range(gtidx, TQ, GATHER_THREADS, unroll=1):
                                oi = ot_lo + r
                                sRows_b[0][r] = (mQIdx[(kv_head_idx, csr_lo + oi)] if oi < owner_num
                                            else cutlass.Int32(-1))
                                if cutlass.const_expr(PE or GATE):
                                    # 🔴 **The PE ordinal comes free with the CSR.** `build_k2q_csr`
                                    # computed `m` from the slot index of the *descending* `q2k` row and
                                    # carried it through the transpose -- exactly the reason `k2q_pe`
                                    # exists (design doc 5.1). No counter, no rescan.
                                    sPe_b[0][r] = (mPe[(kv_head_idx, csr_lo + oi)] if oi < owner_num
                                              else cutlass.Int32(0))
                            # `sRows_b[0]` must be visible to the gather below, which is *within* the
                            # producer -- so this is a producer-only rendezvous.
                            cute.arch.barrier(barrier_id=BAR_PROD,
                                              number_of_threads=GATHER_THREADS)
                            tQs = cp_thr_k.partition_D(sQ_b[0])
                            tOs = cp_thr_k.partition_D(sDO_b[0])
                            tQc = cp_thr_k.partition_S(cute.make_identity_tensor((TQ, D)))
                            for mm in cutlass.range_constexpr(cute.size(tQs, mode=[1])):
                                for kk in cutlass.range_constexpr(cute.size(tQs, mode=[2])):
                                    rr = tQc[0, mm, kk][0]
                                    cc = tQc[0, mm, kk][1]
                                    row_a = sRows_b[0][rr]
                                    ok_a = row_a >= 0
                                    dQd = tQs[None, mm, kk]
                                    dOd = tOs[None, mm, kk]
                                    if ok_a:
                                        gpQ = cute.make_ptr(
                                            DT, (mQ.iterator + mQ.layout((row_a, q_head_idx, cc))).toint(),
                                            cute.AddressSpace.gmem, assumed_align=16)
                                        gpO = cute.make_ptr(
                                            DT, (mDO.iterator + mDO.layout((row_a, q_head_idx, cc))).toint(),
                                            cute.AddressSpace.gmem, assumed_align=16)
                                        cute.copy(cp_tiled_k, cute.make_tensor(gpQ, dQd.layout),
                                                  cute.make_tensor(dQd.iterator.align(16), dQd.layout))
                                        cute.copy(cp_tiled_k, cute.make_tensor(gpO, dOd.layout),
                                                  cute.make_tensor(dOd.iterator.align(16), dOd.layout))
                                    else:
                                        for zz in cutlass.range_constexpr(VEC_K):
                                            dQd[zz] = DT(0.0)
                                            dOd[zz] = DT(0.0)
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(0)
                            if cutlass.const_expr(PE):
                                cute.arch.barrier(barrier_id=BAR_PROD,
                                                  number_of_threads=GATHER_THREADS)
                                # 🔴 **Producer-wide rendezvous, and it is a correctness fix, not hygiene.**
                        # `cp_async_wait_group(0)` tracks completion **per issuing thread**, but the copy
                        # above is tiled by `cp_tiled_k` (`CP_COLS_K` columns per thread) while the rotation
                        # below is tiled as `i = gtidx + j * GATHER_THREADS` -- *different* mappings, so a
                        # thread's read-modify-write of `sQ` touches entries **another** thread copied. Its
                        # own wait says nothing about those.
                        # ⚠️ It is **PE-only** because only PE reads `sQ` inside the producer; without it the
                        # consumers' `BAR_FULL` is the first read and already orders everything.
                        # Found by `compute-sanitizer --tool racecheck`: 108 hazards before, 0 after, and it
                        # is what made `dq` non-reproducible (19/19 repeats differing, spread 6.2e-01, at
                        # fp16/D=32/Lq=515). ⚠️ **D=128 had 66 hazards while `dq` stayed bitwise stable** --
                        # i.e. most shapes were correct *by luck*, which is exactly the §2.24 pattern: run
                        # racecheck before theorising, because the symptom's absence proves nothing.
                        # ⚠️ Producer-sized: 128 threads, not the non-WS kernel's 256.
                                RPT = TQ * (D // 2) // GATHER_THREADS     # compile-time constant
                                for j in cutlass.range_constexpr(RPT):
                                    i = gtidx + j * GATHER_THREADS
                                    r = i // (D // 2)
                                    c = i % (D // 2)
                                    m_r = sPe_b[0][r]
                                    ang = cutlass.Float32(m_r) * cutlass.Float32(TK) * mInvFreq[c]
                                    cs = cute.math.cos(ang, fastmath=True)
                                    sn = cute.math.sin(ang, fastmath=True)
                                    x1 = cutlass.Float32(sQ_b[0][(r, c)])
                                    x2 = cutlass.Float32(sQ_b[0][(r, c + D // 2)])
                                    sQ_b[0][(r, c)] = DT(x1 * cs - x2 * sn)
                                    sQ_b[0][(r, c + D // 2)] = DT(x2 * cs + x1 * sn)
                            # (no barrier here: `BAR_FULL` below already orders the rotation
                            # against every consumer read, and a bare one would deadlock)
                            cute.arch.barrier_arrive(barrier_id=BAR_FULL,
                                                     number_of_threads=ALL_THREADS)
                # 🔴 **The LAST tile's dQ, which the interleaved loop never stores.**
                # The loop stores `ot2 - 1`, so tile `tile_num - 1` is still pending. Omitting
                # this loses one tile of dQ per work item -- and it would look like a small
                # numerical error, not a missing store, so it is easy to misread.
                if tile_num > 0:
                    # 🔴 **Store half only.** `BAR_DQF`/`BAR_DQE` count `128 + STORE_THREADS`,
                    # so the gather threads must not enter -- they would block on a barrier
                    # they are not counted in, which is a deadlock.
                    if is_store:
                        # ⚠️ The tail tile's buffer is `(tile_num-1) & 1`, chosen at runtime,
                        # so the barrier id must follow it -- a fixed `BAR_DQF` here would
                        # wait on the wrong buffer whenever `tile_num` is even.
                        if (tile_num - 1) % 2 == 0:
                            cute.arch.barrier(barrier_id=BAR_DQF,
                                              number_of_threads=DQ_BAR_THREADS)
                        else:
                            cute.arch.barrier(barrier_id=BAR_DQF,
                                              number_of_threads=DQ_BAR_THREADS)
                        if (tile_num - 1) % 2 == 0:
                            for i4 in cutlass.range(stidx, TQ * D, STORE_THREADS, unroll=1):
                                r4 = i4 // D
                                c4 = i4 - r4 * D
                                row4 = sDQRows_b[0][r4]
                                if row4 >= 0:
                                    cute.arch.atomic_add(
                                        mDQ.iterator + mDQ.layout((row4, q_head_idx, c4)),
                                        sDQ_b[0][(r4, c4)])
                        else:
                            for i4 in cutlass.range(stidx, TQ * D, STORE_THREADS, unroll=1):
                                r4 = i4 // D
                                c4 = i4 - r4 * D
                                row4 = sDQRows_b[1][r4]
                                if row4 >= 0:
                                    cute.arch.atomic_add(
                                        mDQ.iterator + mDQ.layout((row4, q_head_idx, c4)),
                                        sDQ_b[1][(r4, c4)])
                        # ⚠️ **No `BAR_DQE` arrive here.** The consumer waits on it only for
                        # tiles 1..tile_num-1, i.e. `tile_num - 1` times, and the loop above has
                        # already arrived exactly that many times. One more would leak into the
                        # next work item.

                # 🔴 **Drain the trailing `BAR_EMPTY` arrivals. Omitting this deadlocks a
                # LATER work item, not this one** -- which is exactly why it reproduced only
                # once `work_num > cta_num` (S>=4096) and passed every small case.
                #
                # A named barrier counts arrivals. The consumers arrive `tile_num` times;
                # the producer waits only `tile_num - 2` (the first two buffers had no prior
                # user). The 2 leftovers stay pending and desynchronise the next work item.
                # ⚠️ **Arrive/wait counts must balance per WORK ITEM, not per tile** -- this
                # is the third deadlock of this family here (the other two: the missing
                # `ot2 >= 2` guard, and CTA-wide `barrier()` calls left in the producer).
                # ⚠️ Gather half only -- `BAR_EMPTY` counts `CONS_THREADS + GATHER_THREADS`.
                if is_gather:
                    if tile_num >= 2:
                        cute.arch.barrier(barrier_id=BAR_EMPTY + (tile_num % 2),
                                          number_of_threads=ALL_THREADS)
                        cute.arch.barrier(barrier_id=BAR_EMPTY + ((tile_num + 1) % 2),
                                          number_of_threads=ALL_THREADS)
                    elif tile_num == 1:
                        cute.arch.barrier(barrier_id=BAR_EMPTY,
                                          number_of_threads=ALL_THREADS)
        else:
            if cutlass.const_expr(PROD_THREADS % 128 == 0):
                cute.arch.setmaxregister_increase(CONS_REGS)
            # ---------------------------- CONSUMERS ---------------------------
            for w in cutlass.range(cta, work_num, cta_num, unroll=1):
                q_head_idx = mWork[(w, 0)]
                kv_head_idx = q_head_idx // q_head_per_kv
                kv_block_idx = mWork[(w, 1)]
                csr_lo = mWork[(w, 2)]
                owner_num = mWork[(w, 3)]

                # `bos_q` cancels algebraically in the causal test, so the simplified form
                # is used directly (see packed dV's note)
                seq_idx = mKvBlockSeqIdx[kv_block_idx]
                kv_block_local_idx = mKvBlockLocalIdx[kv_block_idx]
                eos_q = mCuQ[seq_idx + 1]
                bos_k, eos_k = mCuK[seq_idx], mCuK[seq_idx + 1]
                seqlen_k = eos_k - bos_k
                causal_hi = seqlen_k - eos_q     # kg <= row + causal_hi
                k_lo = kv_block_local_idx * TK
                acc_dk.fill(0.0)
                acc_dv.fill(0.0)
                tile_num = (owner_num + TQ - 1) // TQ
                for ot in cutlass.range(0, tile_num, 1, unroll=1):
                    if ot % 2 == 0:
                        cute.arch.barrier(barrier_id=BAR_FULL,
                                          number_of_threads=ALL_THREADS)
                        # S = K @ Q.T  ->  P
                        acc_s = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TK, TQ)), cutlass.Float32)
                        acc_s.fill(0.0)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(sdp_mma, acc_s, tSrK, tSrQ_b[0], acc_s)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)

                        # dP.T = V @ dO.T, laid out like acc_s so dS is formed elementwise below.
                        # ⚠️ This looks serialized against `S` above (independent GEMMs separated by
                        # a `wait_group(0)`), and it is not worth "fixing" -- measured, see note 3
                        # on the rotation above.
                        acc_dp = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TK, TQ)), cutlass.Float32)
                        acc_dp.fill(0.0)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(sdp_mma, acc_dp, tPrV, tPrO_b[0], acc_dp)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)

                        # dS = P * (dP - delta).
                        # mask = KV bounds + valid row + causal. **No selection mask** -- every
                        # row in a pack is an owner. `lse`/`delta` are read by row id.
                        #
                        # ⚠️ Same as in dV: with the selection mask gone, causal is the **only**
                        # mask, and it is what shapes the forced self-block into a triangle.
                        # Per element, not per block. Mutation-tested: `ok = True` here fails
                        # 11 tests (design doc section 2.13).
                        # ⚠️ **Redundancy is in the COLUMN here too** (accumulator is
                        # (TK, TQ) = (key, token), so `sRows_b[0]`/`mLSE`/`mDelta` are indexed by
                        # `crd[1]`). Dumped extents (NV0=2, NROW=2, NV2=16): one thread's columns
                        # take 32 distinct values against n_s=64, so the reads are **2x**
                        # redundant -- not 32x like dQ's row reads. dK hoists **three** gmem reads
                        # per column (`sRows_b[0]`, `mLSE`, `mDelta`) where dV hoists two.
                        # 🔴 **The merge point: this one pass produces BOTH `P` (for dV) and `dS`
                        # (for dK).** The unmerged pair each recomputed `S = K @ Q.T`; here it is
                        # computed once and `acc_s` is reused in place, `S -> P -> dS`. `acc_dp`
                        # cannot be folded away -- `dS = P*(dP-delta)` needs it live next to `P`.
                        #
                        # `P` goes to smem first (dV's A operand), then `acc_s` is overwritten with
                        # `dS`. Doing it in one (a, b, r) sweep keeps the hoisted column reads
                        # (`sRows_b[0]`/`mLSE`/`mDelta`) shared between the two -- **that is the second
                        # saving of merging**, on top of the GEMM.
                        for a in cutlass.range_constexpr(NV0):
                            for b in cutlass.range_constexpr(NV2):
                                col = tScS[((a, 0, b), 0, 0)][1]
                                row_c = sRows_b[0][col]
                                ok_c = row_c >= 0
                                # Clamp the address rather than branch -- a padding row (-1) must
                                # not index `mLSE`/`mDelta`.
                                row_s = row_c if ok_c else cutlass.Int32(0)
                                lse_c = mLSE[(q_head_idx, row_s)] * LOG2E
                                delta_c = mDelta[(q_head_idx, row_s)]
                                # 🔴 The gate for this column's (token, block), hoisted
                                # per column exactly as `lse_c`/`delta_c` are -- per
                                # element it would be 2x redundant here (the accumulator
                                # is (key, token), so the column is a function of (a, b)
                                # only).
                                # 🔴 **The slot index is `sPe_b[0][col]` -- the dynamic-PE
                                # ordinal, which `build_k2q_csr` already carried through
                                # the transpose.** That is the whole reason the gate can be
                                # stored sparse: it is indexed by "which `q2k` slot did
                                # *this* token use for *this* block", and the CSR knows.
                                g_col = cutlass.Float32(0.0)
                                if cutlass.const_expr(GATE):
                                    if ok_c:
                                        g_col = (mGate[(kv_head_idx, row_s,
                                                        sPe_b[0][col])] * LOG2E)
                                for r in cutlass.range_constexpr(NROW):
                                    e = ((a, r, b), 0, 0)
                                    crd = tScS[e]
                                    kg = k_lo + crd[0]
                                    # causal stays per element (mutation-tested: `ok = True`
                                    # fails 11/13 tests, design doc 2.13)
                                    ok = ok_c and (kg < seqlen_k) and (kg <= row_c + causal_hi)
                                    if ok:
                                        # 🔴 **The gate must be added back when `P` is
                                        # recomputed.** The forward folded it into the
                                        # logit, so `lse` already accounts for it -- an
                                        # un-gated `S` here gives `exp(s - lse)` against an
                                        # `lse` that assumed `s + g`, i.e. every
                                        # probability wrong by `exp(-g)`. Silent and large.
                                        # ⚠️ `g_col` is already in the `exp2` domain
                                        # (pre-multiplied by LOG2E at the read), matching
                                        # `lse_c`; the forward instead divides by
                                        # `sm_scale` because its addend lands on the *raw*
                                        # logit. Two different domains, same bias.
                                        ex = scale_log2 * acc_s[e] - lse_c
                                        if cutlass.const_expr(GATE):
                                            ex = ex + g_col
                                        p = cute.math.exp2(ex, fastmath=True)
                                        sP[(crd[0], crd[1], 0)] = p.to(DT)
                                        acc_s[e] = p * (acc_dp[e] - delta_c)
                                    else:
                                        sP[(crd[0], crd[1], 0)] = DT(0.0)
                                        acc_s[e] = 0.0
                        cute.arch.barrier(barrier_id=BAR_CONS, number_of_threads=CONS_THREADS)

                        # dV = P @ dO -- issued **before** dS overwrites sP's role, and before the
                        # dS store, so the two output GEMMs do not contend for the same smem tile.
                        dv_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(dv_mma, acc_dv, tVrP, tVrO_b[0], acc_dv)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        # (no barrier needed here: `sDSt` no longer aliases `sP`)

                        # `dS` in both orientations: `sDS` (TK, TQ) for dK's A operand, `sDSt`
                        # (TQ, TK) for dQ's. ⚠️ `sDSt` aliases `sP`, so this **must** come after
                        # dV's GEMM + barrier above -- writing it earlier would corrupt `P`.
                        for e in cutlass.range_constexpr(n_s):
                            crd = tScS[e]
                            ds_e = acc_s[e].to(DT)
                            sDS[(crd[0], crd[1], 0)] = ds_e
                            sDSt[(crd[1], crd[0], 0)] = ds_e
                        cute.arch.barrier(barrier_id=BAR_CONS, number_of_threads=CONS_THREADS)

                        # 🔴 **dgate[t, m] = sum over this block's keys of dS[., t]** -- the
                        # gate's gradient, and the whole point of the log-gate.
                        #
                        # 🔴 **Read back from `sDS` rather than reduced out of `acc_s`, and
                        # that is a deliberate trade.** The accumulator is (key, token):
                        # one thread holds only `NROW = 2` of a column's `TK = 128` keys,
                        # so an in-register reduction needs a cross-warp one (the 128 keys
                        # of a column are spread over both warpgroups). `sDS` is **already
                        # materialised in exactly this orientation** for dK's A operand, so
                        # a column sum is a strided smem read and no new barrier, no
                        # shuffle and no extra storage are needed.
                        # ⚠️ The cost is that the values are bf16 -- but that is the same
                        # `sDS` dK itself consumes, so dgate carries no rounding dK does
                        # not already have. Accumulated in fp32.
                        #
                        # 🔴 **atomicAdd is required, not defensive**: the gate is shared
                        # across the GQA group, so the `G` work items that differ only in
                        # `q_head_idx` all target the *same* `dgate[h, t, m]` and must sum.
                        # ⇒ dgate is **not bitwise reproducible** at G > 1, for the same
                        # reason dQ is not.
                        #
                        # ⚠️ **One thread per token column (`ctidx < TQ`), which is inside
                        # warpgroup 0** -- so this is immune to the `WG_DUP_ACC` double-store
                        # trap at `tile_kv = 64` without needing its guard: the work is
                        # indexed by column, not by accumulator coordinate.
                        # ⚠️ **The `row_g >= 0` test is defensive, not load-bearing** --
                        # mutation-verified: clamping the padding row to 0 and dropping
                        # the guard leaves all 11 gate tests passing, because `sDS` is
                        # already 0 at a padding column (the `ok` branch zeroed it), so
                        # the atomicAdd contributes nothing. Kept because "adds zero" is a
                        # property of the *other* loop, and a future change there would
                        # make this scatter to `dgate[.., -1, ..]`.
                        if cutlass.const_expr(GATE):
                            if ctidx < TQ:
                                row_g = sRows_b[0][ctidx]
                                if row_g >= 0:
                                    acc_g = cutlass.Float32(0.0)
                                    for kk in cutlass.range_constexpr(TK):
                                        acc_g += cutlass.Float32(sDS[(kk, ctidx, 0)])
                                    cute.arch.atomic_add(
                                        mDGate.iterator + mDGate.layout(
                                            (kv_head_idx, row_g, sPe_b[0][ctidx])),
                                        acc_g)

                        # dK = dS @ Q (the accumulator is already (TK, TQ), so dS needs no
                        # transpose here). Accumulate across the group in registers
                        # (`Field.ACCUMULATE`, `_cute_rt.py` idiom 7) -- without it WGMMA
                        # overwrites and only the last head's contribution survives.
                        dk_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(dk_mma, acc_dk, tKrS, tKrQ_b[0], acc_dk)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)

                        # 🔴 dQ = dS.T @ K -- the third gradient, and the reason `S` is computed
                        # once instead of three times. Both operands are already in smem.
                        #
                        # 🔴 **Only warpgroup 0 runs this whole block (FA4's `dQ_single_wg`,
                        # `flash_bwd_sm90.py:138-143`).** `atom_layout=(1,1,1)` gives both
                        # warpgroups the *same* accumulator coordinates, so WG1's `acc_dq`
                        # was pure waste -- 32 registers held live for a result it never
                        # stores. Previously only the *store* was guarded, which kept the
                        # GEMM and the accumulator alive in both.
                        #
                        # ⚠️ Why this matters more than 32 registers sounds: FA4 gets the
                        # **same 168 reg/thread** we do at 384 threads (measured), and still
                        # spills **zero** -- because `setmaxregister` can only lend registers
                        # at *runtime*, so the compiled code itself must fit in 168. Anything
                        # the compiler holds live beyond that spills before the loan arrives.
                        if ctidx < 128:
                            tQrS = thr_dq.make_fragment_A(thr_dq.partition_A(sDSt))[None, None, None, 0]
                            tQrK = thr_dq.make_fragment_B(thr_dq.partition_B(
                                layout_utils.transpose_view(sK[None, None, 0])))
                            acc_dq.fill(0.0)
                            cute.nvgpu.warpgroup.fence()
                            cute.gemm(dq_mma, acc_dq, tQrS, tQrK, acc_dq)
                            cute.nvgpu.warpgroup.commit_group()
                            cute.nvgpu.warpgroup.wait_group(0)

                        # Scatter dQ out immediately. ⚠️ **atomicAdd, and unavoidably so** -- a
                        # token's dQ sums over KV blocks that belong to *other* work items, so this
                        # item only holds a partial sum. That is what makes dQ non-deterministic in
                        # this schedule, the trade this module accepts (module docstring).
                        # `sm_scale` is dQ's chain-rule factor, same as dK's.
                        # ⚠️ **Only warpgroup 0 stores.** With `atom_layout=(1, 1, 1)` both
                        # warpgroups hold the same accumulator coordinates (see the `dq_mma` note),
                        # so letting all 256 threads atomicAdd would double every contribution.
                        # 🔴 **With PE, dQ must be rotated BACK by `-m * block_size`.** The forward
                        # computes `S = (R Q) . K`, so `dQ = R^T (dS . K)` and `R^T = R(-angle)`.
                        # Verified against autograd in float64: `rot(dQ_unrot, -m)` matches to
                        # **0.0**, while `+m` is off by 6.88 and no rotation at all by 7.76 -- i.e.
                        # **getting the sign wrong is silent and large**, the same trap design doc
                        # 5.2 (b) records for the forward's K rotation.
                        #
                        # ⚠️ dK and dV need **no** such correction: `dK = dS.T @ Q'` legitimately
                        # uses the rotated Q (that *is* the derivative w.r.t. K), and dV never
                        # touches Q.
                        #
                        # ✅ **The rotate_half partner is in the SAME thread, at a constant index
                        # offset -- no shuffle.** Dumped `partition_C` for this MMA: tid 0 holds
                        # `(row, col)` = (0,0) (0,1) (8,0) (8,1) (0,8) ... 64 elements covering rows
                        # {0, 8} and 32 column values, and for **every** element with `c < D/2` the
                        # partner `(r, c + D/2)` is also present, exactly `n_q // 2 = 32` slots
                        # later. So `e <-> e + 32` pairs them.
                        # 🔴 **dQ leaves the consumer here: R2S into `sDQ`, then the
                        # PRODUCER scatters it.** Copied from FA4
                        # (`flash_bwd_sm90.py:1615-1629`), and the arithmetic is why:
                        # `producer 168 -> 24` frees `144 * 128 = 18432` registers, which
                        # spread over 256 consumers is `+72`, i.e. a **240 ceiling** --
                        # exactly what FA4 requests (256/224, mean 240). Our consumer wanted
                        # ~248 and the excess *is* `acc_dq`; handing dQ to smem removes it.
                        #
                        # It also moves the **scatter** off the MMA warps: design doc 2.23
                        # measured the scattered store at 19-21% of this kernel.
                        #
                        # ⚠️ `sm_scale` and the PE back-rotation stay HERE, not in the store
                        # warp: the rotate_half partner is `e + n_q/2` **within one thread's
                        # fragment** (verified by dumping `partition_C`) -- a property of the
                        # accumulator layout that is lost once values are linearised to smem.
                        if ctidx < 128:
                            # ⚠️ Tile 0 must NOT wait: nobody has arrived at `BAR_DQE` yet.
                            # Counts then balance exactly -- consumer waits `tile_num - 1`
                            # times, and the producer arrives after every store *except* the
                            # last. Getting this off by one leaks a pending arrival into the
                            # next work item, which is the deadlock that cost a whole round
                            # earlier (see the `BAR_EMPTY` drain note).
                            if ot > 0:
                                cute.arch.barrier(barrier_id=BAR_DQE,
                                                  number_of_threads=DQ_BAR_THREADS)
                            # Row ids travel with the data (see `sDQRows`).
                            if ctidx < TQ:
                                sDQRows_b[0][ctidx] = sRows_b[0][ctidx]
                            for e in cutlass.range_constexpr(n_q):
                                crd = tQcQ[e]
                                val = acc_dq[e]
                                if cutlass.const_expr(PE):
                                    cq = crd[1]
                                    lo_half = cq < (D // 2)
                                    ci = cq if lo_half else cq - D // 2
                                    ang = (cutlass.Float32(sPe_b[0][crd[0]])
                                           * cutlass.Float32(TK) * mInvFreq[ci])
                                    cs = cute.math.cos(ang, fastmath=True)
                                    sn = cute.math.sin(ang, fastmath=True)
                                    e2 = (e + n_q // 2) % n_q
                                    other = acc_dq[e2]
                                    val = (val * cs + other * sn if lo_half
                                           else val * cs - other * sn)
                                sDQ_b[0][(crd[0], crd[1])] = val * sm_scale
                            # 🔴 **A real barrier across WG0 first, then signal the store.**
                            # `barrier_arrive` only registers arrival -- it does NOT block --
                            # so without this the 128 threads of WG0 are unsynchronised among
                            # themselves and the store half can read `sDQ`/`sDQRows` while
                            # some of WG0's warps have not written their share.
                            # ⚠️ Measured as a **varying** error (dQ rel 1.34e-2 .. 1.71e-2
                            # across 6 runs of the same input), which is what distinguishes a
                            # race from a wrong formula -- a wrong formula repeats exactly.
                            cute.arch.barrier(barrier_id=BAR_WG0,
                                              number_of_threads=128)
                            cute.arch.fence_view_async_shared()
                            cute.arch.barrier_arrive(barrier_id=BAR_DQF,
                                                     number_of_threads=DQ_BAR_THREADS)
                        # Release. ⚠️ Must follow dK/dQ's `wait_group(0)` -- they read `sQ`
                        # through a transposed view. It does: the body ends with them.
                        cute.arch.barrier_arrive(barrier_id=BAR_EMPTY,
                                                 number_of_threads=ALL_THREADS)
                    else:
                        cute.arch.barrier(barrier_id=BAR_FULL + 1,
                                          number_of_threads=ALL_THREADS)
                        # S = K @ Q.T  ->  P
                        acc_s = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TK, TQ)), cutlass.Float32)
                        acc_s.fill(0.0)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(sdp_mma, acc_s, tSrK, tSrQ_b[1], acc_s)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)

                        # dP.T = V @ dO.T, laid out like acc_s so dS is formed elementwise below.
                        # ⚠️ This looks serialized against `S` above (independent GEMMs separated by
                        # a `wait_group(0)`), and it is not worth "fixing" -- measured, see note 3
                        # on the rotation above.
                        acc_dp = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TK, TQ)), cutlass.Float32)
                        acc_dp.fill(0.0)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(sdp_mma, acc_dp, tPrV, tPrO_b[1], acc_dp)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)

                        # dS = P * (dP - delta).
                        # mask = KV bounds + valid row + causal. **No selection mask** -- every
                        # row in a pack is an owner. `lse`/`delta` are read by row id.
                        #
                        # ⚠️ Same as in dV: with the selection mask gone, causal is the **only**
                        # mask, and it is what shapes the forced self-block into a triangle.
                        # Per element, not per block. Mutation-tested: `ok = True` here fails
                        # 11 tests (design doc section 2.13).
                        # ⚠️ **Redundancy is in the COLUMN here too** (accumulator is
                        # (TK, TQ) = (key, token), so `sRows_b[1]`/`mLSE`/`mDelta` are indexed by
                        # `crd[1]`). Dumped extents (NV0=2, NROW=2, NV2=16): one thread's columns
                        # take 32 distinct values against n_s=64, so the reads are **2x**
                        # redundant -- not 32x like dQ's row reads. dK hoists **three** gmem reads
                        # per column (`sRows_b[1]`, `mLSE`, `mDelta`) where dV hoists two.
                        # 🔴 **The merge point: this one pass produces BOTH `P` (for dV) and `dS`
                        # (for dK).** The unmerged pair each recomputed `S = K @ Q.T`; here it is
                        # computed once and `acc_s` is reused in place, `S -> P -> dS`. `acc_dp`
                        # cannot be folded away -- `dS = P*(dP-delta)` needs it live next to `P`.
                        #
                        # `P` goes to smem first (dV's A operand), then `acc_s` is overwritten with
                        # `dS`. Doing it in one (a, b, r) sweep keeps the hoisted column reads
                        # (`sRows_b[1]`/`mLSE`/`mDelta`) shared between the two -- **that is the second
                        # saving of merging**, on top of the GEMM.
                        for a in cutlass.range_constexpr(NV0):
                            for b in cutlass.range_constexpr(NV2):
                                col = tScS[((a, 0, b), 0, 0)][1]
                                row_c = sRows_b[1][col]
                                ok_c = row_c >= 0
                                # Clamp the address rather than branch -- a padding row (-1) must
                                # not index `mLSE`/`mDelta`.
                                row_s = row_c if ok_c else cutlass.Int32(0)
                                lse_c = mLSE[(q_head_idx, row_s)] * LOG2E
                                delta_c = mDelta[(q_head_idx, row_s)]
                                # 🔴 The gate for this column's (token, block), hoisted
                                # per column exactly as `lse_c`/`delta_c` are -- per
                                # element it would be 2x redundant here (the accumulator
                                # is (key, token), so the column is a function of (a, b)
                                # only).
                                # 🔴 **The slot index is `sPe_b[1][col]` -- the dynamic-PE
                                # ordinal, which `build_k2q_csr` already carried through
                                # the transpose.** That is the whole reason the gate can be
                                # stored sparse: it is indexed by "which `q2k` slot did
                                # *this* token use for *this* block", and the CSR knows.
                                g_col = cutlass.Float32(0.0)
                                if cutlass.const_expr(GATE):
                                    if ok_c:
                                        g_col = (mGate[(kv_head_idx, row_s,
                                                        sPe_b[1][col])] * LOG2E)
                                for r in cutlass.range_constexpr(NROW):
                                    e = ((a, r, b), 0, 0)
                                    crd = tScS[e]
                                    kg = k_lo + crd[0]
                                    # causal stays per element (mutation-tested: `ok = True`
                                    # fails 11/13 tests, design doc 2.13)
                                    ok = ok_c and (kg < seqlen_k) and (kg <= row_c + causal_hi)
                                    if ok:
                                        # 🔴 **The gate must be added back when `P` is
                                        # recomputed.** The forward folded it into the
                                        # logit, so `lse` already accounts for it -- an
                                        # un-gated `S` here gives `exp(s - lse)` against an
                                        # `lse` that assumed `s + g`, i.e. every
                                        # probability wrong by `exp(-g)`. Silent and large.
                                        # ⚠️ `g_col` is already in the `exp2` domain
                                        # (pre-multiplied by LOG2E at the read), matching
                                        # `lse_c`; the forward instead divides by
                                        # `sm_scale` because its addend lands on the *raw*
                                        # logit. Two different domains, same bias.
                                        ex = scale_log2 * acc_s[e] - lse_c
                                        if cutlass.const_expr(GATE):
                                            ex = ex + g_col
                                        p = cute.math.exp2(ex, fastmath=True)
                                        sP[(crd[0], crd[1], 0)] = p.to(DT)
                                        acc_s[e] = p * (acc_dp[e] - delta_c)
                                    else:
                                        sP[(crd[0], crd[1], 0)] = DT(0.0)
                                        acc_s[e] = 0.0
                        cute.arch.barrier(barrier_id=BAR_CONS, number_of_threads=CONS_THREADS)

                        # dV = P @ dO -- issued **before** dS overwrites sP's role, and before the
                        # dS store, so the two output GEMMs do not contend for the same smem tile.
                        dv_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(dv_mma, acc_dv, tVrP, tVrO_b[1], acc_dv)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        # (no barrier needed here: `sDSt` no longer aliases `sP`)

                        # `dS` in both orientations: `sDS` (TK, TQ) for dK's A operand, `sDSt`
                        # (TQ, TK) for dQ's. ⚠️ `sDSt` aliases `sP`, so this **must** come after
                        # dV's GEMM + barrier above -- writing it earlier would corrupt `P`.
                        for e in cutlass.range_constexpr(n_s):
                            crd = tScS[e]
                            ds_e = acc_s[e].to(DT)
                            sDS[(crd[0], crd[1], 0)] = ds_e
                            sDSt[(crd[1], crd[0], 0)] = ds_e
                        cute.arch.barrier(barrier_id=BAR_CONS, number_of_threads=CONS_THREADS)

                        # 🔴 **dgate[t, m] = sum over this block's keys of dS[., t]** -- the
                        # gate's gradient, and the whole point of the log-gate.
                        #
                        # 🔴 **Read back from `sDS` rather than reduced out of `acc_s`, and
                        # that is a deliberate trade.** The accumulator is (key, token):
                        # one thread holds only `NROW = 2` of a column's `TK = 128` keys,
                        # so an in-register reduction needs a cross-warp one (the 128 keys
                        # of a column are spread over both warpgroups). `sDS` is **already
                        # materialised in exactly this orientation** for dK's A operand, so
                        # a column sum is a strided smem read and no new barrier, no
                        # shuffle and no extra storage are needed.
                        # ⚠️ The cost is that the values are bf16 -- but that is the same
                        # `sDS` dK itself consumes, so dgate carries no rounding dK does
                        # not already have. Accumulated in fp32.
                        #
                        # 🔴 **atomicAdd is required, not defensive**: the gate is shared
                        # across the GQA group, so the `G` work items that differ only in
                        # `q_head_idx` all target the *same* `dgate[h, t, m]` and must sum.
                        # ⇒ dgate is **not bitwise reproducible** at G > 1, for the same
                        # reason dQ is not.
                        #
                        # ⚠️ **One thread per token column (`ctidx < TQ`), which is inside
                        # warpgroup 0** -- so this is immune to the `WG_DUP_ACC` double-store
                        # trap at `tile_kv = 64` without needing its guard: the work is
                        # indexed by column, not by accumulator coordinate.
                        # ⚠️ **The `row_g >= 0` test is defensive, not load-bearing** --
                        # mutation-verified: clamping the padding row to 0 and dropping
                        # the guard leaves all 11 gate tests passing, because `sDS` is
                        # already 0 at a padding column (the `ok` branch zeroed it), so
                        # the atomicAdd contributes nothing. Kept because "adds zero" is a
                        # property of the *other* loop, and a future change there would
                        # make this scatter to `dgate[.., -1, ..]`.
                        if cutlass.const_expr(GATE):
                            if ctidx < TQ:
                                row_g = sRows_b[1][ctidx]
                                if row_g >= 0:
                                    acc_g = cutlass.Float32(0.0)
                                    for kk in cutlass.range_constexpr(TK):
                                        acc_g += cutlass.Float32(sDS[(kk, ctidx, 0)])
                                    cute.arch.atomic_add(
                                        mDGate.iterator + mDGate.layout(
                                            (kv_head_idx, row_g, sPe_b[1][ctidx])),
                                        acc_g)

                        # dK = dS @ Q (the accumulator is already (TK, TQ), so dS needs no
                        # transpose here). Accumulate across the group in registers
                        # (`Field.ACCUMULATE`, `_cute_rt.py` idiom 7) -- without it WGMMA
                        # overwrites and only the last head's contribution survives.
                        dk_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                        cute.nvgpu.warpgroup.fence()
                        cute.gemm(dk_mma, acc_dk, tKrS, tKrQ_b[1], acc_dk)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)

                        # 🔴 dQ = dS.T @ K -- the third gradient, and the reason `S` is computed
                        # once instead of three times. Both operands are already in smem.
                        #
                        # 🔴 **Only warpgroup 0 runs this whole block (FA4's `dQ_single_wg`,
                        # `flash_bwd_sm90.py:138-143`).** `atom_layout=(1,1,1)` gives both
                        # warpgroups the *same* accumulator coordinates, so WG1's `acc_dq`
                        # was pure waste -- 32 registers held live for a result it never
                        # stores. Previously only the *store* was guarded, which kept the
                        # GEMM and the accumulator alive in both.
                        #
                        # ⚠️ Why this matters more than 32 registers sounds: FA4 gets the
                        # **same 168 reg/thread** we do at 384 threads (measured), and still
                        # spills **zero** -- because `setmaxregister` can only lend registers
                        # at *runtime*, so the compiled code itself must fit in 168. Anything
                        # the compiler holds live beyond that spills before the loan arrives.
                        if ctidx < 128:
                            tQrS = thr_dq.make_fragment_A(thr_dq.partition_A(sDSt))[None, None, None, 0]
                            tQrK = thr_dq.make_fragment_B(thr_dq.partition_B(
                                layout_utils.transpose_view(sK[None, None, 0])))
                            acc_dq.fill(0.0)
                            cute.nvgpu.warpgroup.fence()
                            cute.gemm(dq_mma, acc_dq, tQrS, tQrK, acc_dq)
                            cute.nvgpu.warpgroup.commit_group()
                            cute.nvgpu.warpgroup.wait_group(0)

                        # Scatter dQ out immediately. ⚠️ **atomicAdd, and unavoidably so** -- a
                        # token's dQ sums over KV blocks that belong to *other* work items, so this
                        # item only holds a partial sum. That is what makes dQ non-deterministic in
                        # this schedule, the trade this module accepts (module docstring).
                        # `sm_scale` is dQ's chain-rule factor, same as dK's.
                        # ⚠️ **Only warpgroup 0 stores.** With `atom_layout=(1, 1, 1)` both
                        # warpgroups hold the same accumulator coordinates (see the `dq_mma` note),
                        # so letting all 256 threads atomicAdd would double every contribution.
                        # 🔴 **With PE, dQ must be rotated BACK by `-m * block_size`.** The forward
                        # computes `S = (R Q) . K`, so `dQ = R^T (dS . K)` and `R^T = R(-angle)`.
                        # Verified against autograd in float64: `rot(dQ_unrot, -m)` matches to
                        # **0.0**, while `+m` is off by 6.88 and no rotation at all by 7.76 -- i.e.
                        # **getting the sign wrong is silent and large**, the same trap design doc
                        # 5.2 (b) records for the forward's K rotation.
                        #
                        # ⚠️ dK and dV need **no** such correction: `dK = dS.T @ Q'` legitimately
                        # uses the rotated Q (that *is* the derivative w.r.t. K), and dV never
                        # touches Q.
                        #
                        # ✅ **The rotate_half partner is in the SAME thread, at a constant index
                        # offset -- no shuffle.** Dumped `partition_C` for this MMA: tid 0 holds
                        # `(row, col)` = (0,0) (0,1) (8,0) (8,1) (0,8) ... 64 elements covering rows
                        # {0, 8} and 32 column values, and for **every** element with `c < D/2` the
                        # partner `(r, c + D/2)` is also present, exactly `n_q // 2 = 32` slots
                        # later. So `e <-> e + 32` pairs them.
                        # 🔴 **dQ leaves the consumer here: R2S into `sDQ`, then the
                        # PRODUCER scatters it.** Copied from FA4
                        # (`flash_bwd_sm90.py:1615-1629`), and the arithmetic is why:
                        # `producer 168 -> 24` frees `144 * 128 = 18432` registers, which
                        # spread over 256 consumers is `+72`, i.e. a **240 ceiling** --
                        # exactly what FA4 requests (256/224, mean 240). Our consumer wanted
                        # ~248 and the excess *is* `acc_dq`; handing dQ to smem removes it.
                        #
                        # It also moves the **scatter** off the MMA warps: design doc 2.23
                        # measured the scattered store at 19-21% of this kernel.
                        #
                        # ⚠️ `sm_scale` and the PE back-rotation stay HERE, not in the store
                        # warp: the rotate_half partner is `e + n_q/2` **within one thread's
                        # fragment** (verified by dumping `partition_C`) -- a property of the
                        # accumulator layout that is lost once values are linearised to smem.
                        if ctidx < 128:
                            # ⚠️ Tile 0 must NOT wait: nobody has arrived at `BAR_DQE` yet.
                            # Counts then balance exactly -- consumer waits `tile_num - 1`
                            # times, and the producer arrives after every store *except* the
                            # last. Getting this off by one leaks a pending arrival into the
                            # next work item, which is the deadlock that cost a whole round
                            # earlier (see the `BAR_EMPTY` drain note).
                            if ot > 0:
                                cute.arch.barrier(barrier_id=BAR_DQE,
                                                  number_of_threads=DQ_BAR_THREADS)
                            # Row ids travel with the data (see `sDQRows`).
                            if ctidx < TQ:
                                sDQRows_b[1][ctidx] = sRows_b[1][ctidx]
                            for e in cutlass.range_constexpr(n_q):
                                crd = tQcQ[e]
                                val = acc_dq[e]
                                if cutlass.const_expr(PE):
                                    cq = crd[1]
                                    lo_half = cq < (D // 2)
                                    ci = cq if lo_half else cq - D // 2
                                    ang = (cutlass.Float32(sPe_b[1][crd[0]])
                                           * cutlass.Float32(TK) * mInvFreq[ci])
                                    cs = cute.math.cos(ang, fastmath=True)
                                    sn = cute.math.sin(ang, fastmath=True)
                                    e2 = (e + n_q // 2) % n_q
                                    other = acc_dq[e2]
                                    val = (val * cs + other * sn if lo_half
                                           else val * cs - other * sn)
                                sDQ_b[1][(crd[0], crd[1])] = val * sm_scale
                            # 🔴 **A real barrier across WG0 first, then signal the store.**
                            # `barrier_arrive` only registers arrival -- it does NOT block --
                            # so without this the 128 threads of WG0 are unsynchronised among
                            # themselves and the store half can read `sDQ`/`sDQRows` while
                            # some of WG0's warps have not written their share.
                            # ⚠️ Measured as a **varying** error (dQ rel 1.34e-2 .. 1.71e-2
                            # across 6 runs of the same input), which is what distinguishes a
                            # race from a wrong formula -- a wrong formula repeats exactly.
                            cute.arch.barrier(barrier_id=BAR_WG0,
                                              number_of_threads=128)
                            cute.arch.fence_view_async_shared()
                            cute.arch.barrier_arrive(barrier_id=BAR_DQF,
                                                     number_of_threads=DQ_BAR_THREADS)
                        cute.arch.barrier_arrive(barrier_id=BAR_EMPTY + 1,
                                                 number_of_threads=ALL_THREADS)
                # ⚠️ **At `tile_kv = 64` both warpgroups hold identical accumulator
                # coordinates** (`atom_layout=(1,1,1)`), so only warpgroup 0 may store --
                # otherwise every contribution lands twice. Measured without the guard:
                # dK/dV rel **1.00** (exactly 2x after the reference's normalisation) while
                # dQ stayed correct, because dQ was already guarded. At `tile_kv = 128` the
                # layout splits on M and all 256 threads hold distinct coordinates, so the
                # guard must NOT be applied there -- half the rows would be dropped.
                if (not cutlass.const_expr(WG_DUP_ACC)) or ctidx < 128:
                    for e in cutlass.range_constexpr(n_o):
                        crd = tOcO[e]
                        kg = k_lo + crd[0]
                        if kg < seqlen_k:
                            cute.arch.atomic_add(
                                mDK.iterator + mDK.layout((bos_k + kg, kv_head_idx, crd[1])),
                                acc_dk[e] * sm_scale)
                            cute.arch.atomic_add(
                                mDV.iterator + mDV.layout((bos_k + kg, kv_head_idx, crd[1])),
                                acc_dv[e])
                cute.arch.barrier(barrier_id=BAR_CONS,
                                  number_of_threads=CONS_THREADS)

    @cute.jit
    def bwd_fused_ws_fn(
        mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mDO: cute.Tensor,
        mDK: cute.Tensor, mDV: cute.Tensor, mDQ: cute.Tensor,
        mLSE: cute.Tensor, mDelta: cute.Tensor,
        mWork: cute.Tensor, mQIdx: cute.Tensor,
        mPe: cute.Tensor, mInvFreq: cute.Tensor,
        mGate: cute.Tensor, mDGate: cute.Tensor,
        mCuQ: cute.Tensor, mCuK: cute.Tensor,
        mKvBlockSeqIdx: cute.Tensor, mKvBlockLocalIdx: cute.Tensor,
        sm_scale: cutlass.Float32, q_head_per_kv: cutlass.Int32,
        work_num: cutlass.Int32, total_q: cutlass.Int32,
        cta_num: cutlass.Int32,
        stream,
    ):
        s_staged = sm90_utils.make_smem_layout_a(LA, (TK, TQ, D), DT, 1)
        # 🔴 **One Q tile, both orientations.** `major_mode_size` makes this single
        # swizzled tile a legal WGMMA B operand **both** K-major (for `S = K @ Q.T`) and
        # MN-major (for `dK = dS @ Q`, via `transpose_view`). That removes `sQt`, which was
        # a *third* copy of Q stored transposed -- same trick as dQ's K/K.T (idiom 16).
        q_staged = q_sm90_utils.make_smem_layout(
            DT, LB, (TQ, D), stage=None, major_mode_size=D // (TK // 64))
        ds_staged = sm90_utils.make_smem_layout_a(LA, (TK, D, TQ), DT, 1)
        # dS in the OTHER orientation, for dQ's A operand. Same bytes as `sP` (aliased) --
        # `P` is dead after dV's GEMM, which is what the barrier between them protects.
        dst_staged = sm90_utils.make_smem_layout_a(
            LA, (TQ, max(D, TK), TK), DT, 1)

        @cute.struct
        class SharedStorage:
            sK: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(s_staged)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(s_staged)], 1024]
            # 🔴 **Double buffered.** This is the entire point of warp specialization:
            # with one buffer the producer and consumers strictly alternate (measured
            # `barrier` stall **16.49** vs the non-WS kernel's 4.66 -- worse than no WS at
            # all). Two buffers let the producer gather tile `i+1` while the consumers MMA
            # tile `i`. Costs 2 x 16 KB, and smem was never the constraint (145 of 227 KB).
            sQ: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(q_staged)], 1024]
            sQ1: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(q_staged)], 1024]
            sDO: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(q_staged)], 1024]
            sDO1: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(q_staged)], 1024]
            sDS: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(ds_staged)], 1024]
            sP: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(ds_staged)], 1024]
            sDSt: cute.struct.Align[cute.struct.MemRange[DT, cute.cosize(dst_staged)], 1024]
            # 🔴 dQ staging, fp32. This is what takes `acc_dq` out of the consumer's
            # register budget -- the whole point of this round. TQ*D*4 = 32 KB at D=128.
            # 🔴 **Double buffered, matching `sQ`/`sDO`.** With one `sDQ` the lifetimes do
            # not line up: the consumer is a full tile ahead of the store half, so the tile
            # it writes and the tile being read are different tiles sharing one buffer.
            # Measured with a single buffer: dK/dV correct but dQ rel 1.3-1.8e-2 **varying
            # run to run** (a race, not a formula error -- the sequential version is 6/6
            # bit-identical), and racecheck reported ~65k write-write hazards per address
            # against the sequential version's zero (its 1 hazard is inside PyTorch's own
            # reduce_kernel, not ours).
            # ⚠️ **ONE buffer, deliberately.** Double buffering it needs another 32 KB
            # (fp32, `TQ*D`) and smem then hits **247808 vs the 232448 limit** -- measured,
            # the launch fails outright. fp32 is not negotiable either: this is the input to
            # an `atomicAdd` accumulation.
            #
            # ⇒ the consumer and the store half alternate strictly per tile. The store still
            # runs concurrently with the **gather** half, which is where the win is; it just
            # is not pipelined against the consumer as well.
            sDQ: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TQ * D], 1024]
            # 🔴 **The store half needs its own row ids, not `sRows_b[buf]`.** Once the
            # gather and store halves run in parallel they are no longer in lockstep: the
            # gather can be two tiles ahead, and tile `t+2` reuses buffer `t % 2` -- exactly
            # the one the store is still reading. `BAR_EMPTY` does not protect it, because
            # that barrier is between the *consumer* and the gather; "the consumer released
            # the buffer" and "the store finished reading its row ids" are different events.
            # Measured without this: dK/dV correct, **dQ rel 1.3** -- the error localises to
            # the store half precisely because dK/dV never touch these ids.
            # This copy shares `sDQ`'s lifetime, so the existing `BAR_DQF`/`BAR_DQE`
            # handshake already covers it and no new barrier is needed.
            sDQRows: cute.struct.MemRange[cutlass.Int32, TQ]
            sRows: cute.struct.MemRange[cutlass.Int32, TQ]
            sRows1: cute.struct.MemRange[cutlass.Int32, TQ]
            sPe: cute.struct.MemRange[cutlass.Int32, TQ]
            sPe1: cute.struct.MemRange[cutlass.Int32, TQ]

        # grid.y is gone (B10) -- see the note in `_build_dv_packed`'s launch.
        bwd_fused_ws_kernel(
            mQ, mK, mV, mDO, mDK, mDV, mDQ, mLSE, mDelta, mWork, mQIdx, mPe, mInvFreq,
            mGate, mDGate, mCuQ, mCuK,
            mKvBlockSeqIdx, mKvBlockLocalIdx, sm_scale, q_head_per_kv, work_num, total_q, SharedStorage,
        ).launch(
            grid=(cta_num, 1, 1),
            block=(PROD_THREADS + CONS_THREADS + EXTRA_STORE_WG, 1, 1),
            smem=SharedStorage.size_in_bytes(), stream=stream,
            # 🔴 **Required, and its absence is silent.** Without it the compiler sizes the
            # register allocation for 384 threads by dividing the 64K file evenly --
            # measured **168 reg/thread and 7.98 M spill sectors**, while `setmaxregister`
            # cannot hand out space that was never reserved. `min_blocks_per_mp=1` says one
            # CTA per SM is enough, which is what lets a warpgroup exceed the even split.
            # FA4 passes it on every kernel (`flash_bwd_sm90.py:627`).
            min_blocks_per_mp=1,
            # 🔴 **`max_number_threads` (nvvm.maxntid) is what actually sets the static
            # register budget.** Without it ptxas assumes the worst case and hands out
            # **168 reg/thread regardless of the real block size** -- measured identical at
            # 384 and at 320 threads, with spill going 33.8 M -> 286 M as the accumulators
            # grew relative to the budget. Declaring the true launch geometry lets it use
            # `65536 / threads` (320 -> 204).
            max_number_threads=[PROD_THREADS + CONS_THREADS + EXTRA_STORE_WG, 1, 1],
        )

    return bwd_fused_ws_fn




def bsa_bwd_fused_ws(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q2k: torch.Tensor,
    block_size: int = 128,
    sm_scale: Optional[float] = None,
    inv_freq: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    *,
    _tile_q: int = 64,
    _producer_threads: int = 128,
    _warp_split: bool = True,
):
    """dQ, dK **and** dV from one kernel. See the module docstring for the design.

    Replaces ``msa_bwd_dq_gqa`` + ``msa_bwd_dv_packed`` + ``msa_bwd_dk_packed`` (or
    ``msa_bwd_dkv`` + ``msa_bwd_dq_gqa``) with a single launch.

    ⚠️ **dQ is not bitwise reproducible here** (KV-outer + ``atomicAdd``), unlike
    ``msa_bwd_dq_gqa``. That is the deliberate trade this module makes.

    Args:
        q: ``[total_q, q_head_num, head_dim]``, fp16/bf16, varlen packed.
        k: ``[total_k, kv_head_num, head_dim]``, same dtype.
        v: ``[total_k, kv_head_num, head_dim]``, same dtype.
        do: ``[total_q, q_head_num, head_dim]`` output gradient.
        lse: ``[q_head_num, total_q]`` fp32 from the forward.
        delta: ``[q_head_num, total_q]`` fp32 from
            :func:`~.blocksparse_attn_bwd_preprocess.bsa_bwd_preprocess`.
        cu_seqlens_q: ``[seq_num + 1]`` int32.
        cu_seqlens_k: ``[seq_num + 1]`` int32.
        q2k: ``[kv_head_num, total_q, topk]`` int32 block ids, ``-1`` padded.
        block_size: KV block size (must equal ``tile_kv``).
        sm_scale: defaults to ``head_dim ** -0.5``.
        inv_freq: ``[head_dim // 2]`` fp32. Passing it enables **dynamic position
            encoding**: ``Q`` is rotated by each owner's own ``m * block_size`` and ``dQ``
            is rotated back by ``-m * block_size``.

            🔴 **``q``/``k`` must ALREADY carry the intra-block rotation**, same contract
            as :func:`~.blocksparse_attn_fwd.bsa_fwd_cute_ws`: the angle splits three ways
            and **only** ``m * block_size`` is this kernel's (design doc 5.2 (b)). The
            other two terms belong to the caller --
            :func:`~focus.reference.msa.intra_block_rope.rotate_intra_block` applies them and
            :class:`~.blocksparse_attn_interface.BSACuteAttentionFunction` owns them on
            the production path.

            ⚠️ **Consequently ``dq``/``dk`` are gradients w.r.t. the ROTATED ``q``/``k``.**
            Whoever applied the intra-block rotation must un-rotate them
            (:func:`~focus.reference.msa.intra_block_rope.rotate_intra_block_bwd`) to get gradients w.r.t.
            the raw tensors. This kernel wrapper does neither half, which is the point:
            when it did both, the two could drift apart, and doing one without the other
            is **silent and large** -- dV stayed correct (3.65e-3) while dQ/dK were off by
            0.94/0.87, reading like "the rotation is broken" rather than "half is missing".

    Keyword-only, underscore-prefixed: **not part of the public contract.** All three
    were positional parameters that read as tuning knobs; none of them is one. They stay
    reachable for probes, with the measured reason each value is what it is.

    Args:
        _tile_q: **Inner** owner-tile size. 🔴 **64 is a register-budget constraint, not a
            preference**: ``acc_s 32 + acc_dp 32 + acc_dk 64 + acc_dv 64 = 192``
            reg/thread, and at 128 it becomes 256 -- over SM90's 255 ceiling (see the
            ``acc_dv`` note in the builder). This is also *why* the work table covers a
            whole ``(q_head, block)`` rather than ``tile_q`` owners: it decouples the
            register cost from the work-item count, which is what made merging dK+dV
            possible at all.
        _producer_threads: Gather-warpgroup width. 128 is measured, and the alternatives
            were tried and rejected:
            ⚠️ **256 does not work** -- it needs ``consumer_regs <= (512 - 3*24)/2 = 220``,
            which ``nvvm.setmaxregister`` rejects for not being a multiple of 8 (216 is
            legal), and with that fixed it **compiled but deadlocked** (round 10).
            ⚠️ **64 is the ratio trap.** It lowers dynamic PE's *ratio* to 1.216 but is
            **38 ms slower in absolute terms** for both PE on and off -- the ratio improves
            only because its denominator got worse; compare absolute times as well.
        _warp_split: Give the dQ store its **own warpgroup** (roles become
            ``consumer [0,256) | gather [256, 256+PROD) | store 128``) instead of having
            the gather warpgroup store sequentially. Worth **1.25-1.29x**, hence the
            default; see the long note at the top of :func:`_build_bwd_fused_ws` for the
            nine-round race that this used to trigger and the one-line root cause.
            ⚠️ It also *raises* dynamic PE's cost (1.23-1.24 -> 1.29-1.35), because the
            rotation lives in the gather half and that half shrinks to 128 threads. Speed
            and the PE target pull against each other here.

    Returns:
        ``(dq, dk, dv)``. ``dq`` is ``[total_q, q_head_num, head_dim]``, ``dk``/``dv`` are
        ``[total_k, kv_head_num, head_dim]``, all in ``k``'s dtype. ⚠️ With ``inv_freq``
        these are gradients w.r.t. the **rotated** ``q``/``k`` -- see above.
    """
    total_q, q_head_num, head_dim = q.shape
    total_k, kv_head_num = k.shape[0], k.shape[1]
    q_head_per_kv = q_head_num // kv_head_num
    if q2k.shape[0] != kv_head_num:
        raise ValueError(
            f"q2k.shape[0] must be kv_head_num={kv_head_num}; got {q2k.shape[0]}")
    if q2k.shape[1] != total_q:
        raise ValueError(
            f"q2k.shape[1] must be total_q={total_q}; got {q2k.shape[1]}")
    if sm_scale is None:
        sm_scale = head_dim ** -0.5
    q2k = q2k.to(torch.int32) if q2k.dtype != torch.int32 else q2k

    kv_block_seq_idx, kv_block_local_idx = build_block_doc_map(cu_seqlens_k, block_size)
    kv_block_num_global = int(kv_block_seq_idx.numel())
    # 🔴 **`q2k` holds SEQUENCE-LOCAL block ids and must be lifted to global first.**
    # Omitting this made every sequence's gradient land on sequence 0 (measured: seq0 got
    # 25x the correct magnitude, seq1..3 got zero) -- and it only shows up in **varlen**
    # tests, since with one sequence local == global. The packed path does the same lift
    # inside `_kv_outer_prologue_packed`.
    #
    # ⚠️ **The lift is now FUSED into `build_k2q_csr` via `block_base`**, rather than
    # materialising a `[kv_head_num, total_q, topk]` int32 `q2k_global` that was read
    # exactly once. `build_token_block_base` depends only on
    # `(cu_seqlens_q, cu_seqlens_k, block_size)` -- not on the selection -- so it is a
    # candidate for cross-layer caching, the same way `build_block_doc_map`'s two tables
    # are. Both are sync-free (`searchsorted`, not `repeat_interleave`).
    block_base = build_token_block_base(cu_seqlens_q, cu_seqlens_k, block_size, total_q)
    # 🔴 The third return value is the **PE ordinal**, and this is what it exists for --
    # `build_k2q_csr` derives `m` from the slot index of the descending `q2k` row and carries
    # it through the transpose, so dQ needs no rescan (design doc 5.1).
    row_ptr, q_indices, k2q_pe = build_k2q_csr(q2k, kv_block_num_global,
                                               block_base=block_base)
    work, work_num = build_kv_mha_work(row_ptr, kv_block_num_global, q_head_per_kv)

    dk32 = torch.zeros((total_k, kv_head_num, head_dim), device=k.device,
                       dtype=torch.float32)
    dv32 = torch.zeros_like(dk32)
    # fp32 dQ accumulation buffer. 1.00 GB at S=65536/H=32/D=128 -- but dQ's own output is
    # 0.50 GB, so the increment is 0.50 GB, and FA4's `mdQaccum` is the same shape.
    dq32 = torch.zeros((total_q, q_head_num, head_dim), device=q.device,
                       dtype=torch.float32)
    if work_num == 0:
        # ⚠️ The arity follows `gate` here too -- an early return that dropped `dgate`
        # would make the empty case a different function from the normal one.
        if gate is not None:
            return (dq32.to(k.dtype), dk32.to(k.dtype), dv32.to(k.dtype),
                    torch.zeros(gate.shape, device=gate.device, dtype=torch.float32))
        return dq32.to(k.dtype), dk32.to(k.dtype), dv32.to(k.dtype)

    q = align_for_kernel(q)
    k = align_for_kernel(k)
    v = align_for_kernel(v)
    do = align_for_kernel(do)

    dtype_str = {torch.bfloat16: "bfloat16", torch.float16: "float16"}[q.dtype]
    # Builder arguments only -- counts and shapes are runtime scalars / dynamic layouts,
    # so putting them in the key silently recompiles (see `msa_bwd_dk_packed`'s note).
    use_pe = inv_freq is not None
    if use_pe:
        # ⚠️ **Refuse a narrow table, do not upcast it.** This used to read
        # `inv_freq.to(torch.float32)`, which made the backward the one place in the
        # family that accepted bf16 -- `intra_block_rope.py` and the Triton forward both
        # raise. The three disagreeing meant one `bsa_attn_cute` call could compute a
        # silently degraded forward, pad zeros in the backward, and raise on the Triton
        # twin, for the same input.
        if inv_freq.dtype != torch.float32:
            raise ValueError(
                f"inv_freq must be fp32 -- a bf16/fp16 table has already lost ~16 "
                f"mantissa bits and upcasting only pads zeros; got {inv_freq.dtype}")
        inv_freq = inv_freq.contiguous()
        if head_dim % 2:
            raise ValueError(
                f"dynamic PE needs an even head_dim for rotate_half; got {head_dim}")
        # 🔴 **This kernel applies ONLY the inter-block term.** `q`/`k` must already carry
        # the intra-block rotation, and `dq`/`dk` come back as gradients w.r.t. those
        # **rotated** tensors -- whoever applied the rotation owns un-rotating them, which
        # on the production path is `BSACuteAttentionFunction`.
        #
        # ⚠️ **Entry and exit used to live here as a pair and had to move together.**
        # Rotating on entry obliges un-rotating dq/dk on exit; doing one without the other
        # is silent and large -- dV stayed correct (3.65e-3) while dQ/dK were off by
        # 0.94/0.87, which reads like "the rotation is broken" rather than "half of it is
        # missing". Both halves are now the caller's, so they cannot drift apart here.
    else:
        # The kernel signature is fixed, but with `pe=False` every read of `mInvFreq` is
        # inside `const_expr(False)` and compiled away -- so a **slice of a tensor we
        # already have** serves as the placeholder, with no allocation. `delta` is fp32
        # and is an input, so it is always available.
        #
        # 🔴 Safety rests entirely on that `const_expr`. A read of `mInvFreq` moved
        # outside it would silently consume `delta`'s bytes as frequencies -- plausible
        # values, so *harder* to diagnose than reading zeros.
        inv_freq = delta.view(-1)[:1]
    use_gate = gate is not None
    # `dgate` is `atomicAdd`-accumulated across the GQA group, so it must start at zero.
    if use_gate:
        dgate = torch.zeros(gate.shape, device=gate.device, dtype=torch.float32)
        gate_arg, dgate_arg = gate, dgate
    else:
        # Placeholders, same idiom as `inv_freq` above: with `GATE=False` every read *and*
        # the atomicAdd sit inside `const_expr(False)`. 🔴 `mDGate` is an **output**, so an
        # escaped write would corrupt `delta` -- there is none, and the `GATE` guard around
        # the whole reduction block is what keeps it that way.
        dgate = None
        gate_arg = dgate_arg = delta[:1, :1].unsqueeze(-1)
    cache_key = (block_size, head_dim, _tile_q, dtype_str, use_pe, _producer_threads,
                 _warp_split, use_gate,
                 broadcast_dims(q), broadcast_dims(k), broadcast_dims(v),
                 broadcast_dims(do))

    args = [to_cute(q), to_cute(k), to_cute(v), to_cute(do),
            to_cute(dk32, assumed_align=4), to_cute(dv32, assumed_align=4),
            to_cute(dq32, assumed_align=4),
            to_cute(lse, assumed_align=4), to_cute(delta, assumed_align=4),
            to_cute(work, assumed_align=4), to_cute(q_indices, assumed_align=4),
            to_cute(k2q_pe, assumed_align=4),
            to_cute(inv_freq, assumed_align=4, leading_dim=0),
            to_cute(gate_arg, assumed_align=4),
            to_cute(dgate_arg, assumed_align=4)]
    args += [to_cute(t, assumed_align=4, leading_dim=0)
             for t in (cu_seqlens_q.int(), cu_seqlens_k.int(),
                       kv_block_seq_idx, kv_block_local_idx)]
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    cta_num = min(sm_count, work_num)
    scalars = [cutlass.Float32(sm_scale), cutlass.Int32(q_head_per_kv),
               cutlass.Int32(work_num), cutlass.Int32(total_q),
               cutlass.Int32(cta_num)]
    stream = env_stream()

    fn = _FUSED_WS_CACHE.get(cache_key)
    if fn is None:
        fn = compile_kernel(
            _build_bwd_fused_ws(block_size, head_dim, _tile_q, dtype_str, pe=use_pe,
                                producer_threads=_producer_threads,
                                warp_split=_warp_split, gate=use_gate),
            *args, *scalars, stream)
        _FUSED_WS_CACHE[cache_key] = fn
    fn(*args, *scalars)


    # The fp32 -> output-dtype cast **is** the postprocess pass (FA4 has a whole
    # `flash_bwd_postprocess.py` for it because its dQaccum also needs a layout change;
    # ours is already in the output layout, so a cast suffices).
    # ⚠️ **The return arity follows `gate`**, so a caller passing a gate gets four
    # values. `dgate` stays **fp32** (the gate is fp32 by contract) and is deliberately
    # not cast to `k.dtype`: it is a log-domain bias, not a tensor in attention's numeric
    # class, and narrowing it would discard precision the indexer's own backward wants.
    if use_gate:
        return dq32.to(k.dtype), dk32.to(k.dtype), dv32.to(k.dtype), dgate
    return dq32.to(k.dtype), dk32.to(k.dtype), dv32.to(k.dtype)

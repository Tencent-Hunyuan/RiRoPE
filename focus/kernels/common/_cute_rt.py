"""CuTe-DSL runtime plumbing: compile + launch helpers.

CuTe-DSL is CUTLASS's Python frontend (``nvidia-cutlass-dsl``). Kernels are JIT
compiled at first call; there is no nvcc step and no C++ build.

**Use the tvm-ffi path — it is what FlashAttention-4 does in production.** FA4
passes ``options="--enable-tvm-ffi"`` on every one of its ``cute.compile`` calls,
unconditionally and with no fallback: the launch goes through ``apache-tvm-ffi``,
which takes the stream from its own *environment* rather than querying CUDA for it,
which is cheaper per call and easier to embed. This is a normal production choice,
**not** a workaround, and nothing here is waiting to be "fixed".

⚠️ **That environment stream is not `torch.cuda.current_stream()`.** It defaults to
the default stream and is unaffected by ``with torch.cuda.stream(s)`` — so a side
stream or a CUDA graph needs ``tvm_ffi.use_torch_stream(...)`` around the region, or
the work silently lands on the default stream. Full failure modes in idiom 18.

It also happens to be the only path that runs on this machine, for a reason worth
recording precisely (the obvious reading of the error is wrong):

* The DSL's *default* launch path (``cutlass_dsl/cuda_jit_executor.py``) loads the
  compiled cubin as a CUDA library per device, and to enumerate devices it calls
  ``cudaGetDeviceCount()`` — the CUDA **Runtime** API.
* That call returns ``cudaErrorInsufficientDriver`` (35) here. Not because the
  driver is too old for the *GPU*, but because the installed ``cuda-python``
  bindings are **newer than the driver**: ``cudaRuntimeGetVersion() == 13030``
  (CUDA 13.3) against ``cudaDriverGetVersion() == 12020`` (driver 535 = CUDA 12.2).
  The CUDA Runtime API refuses to serve a driver older than itself.
* The CUDA **Driver** API is unaffected — ``cuInit()`` and ``cuDeviceGetCount()``
  both succeed and report 8 GPUs. So this is a Runtime-vs-Driver API distinction,
  not a broken GPU or a broken DSL.
* The DSL has a friendlier check for exactly this (``base_dsl/runtime/cuda.py``:
  ``driver_version < 13000 and cuda.CUDA_VERSION >= 13000``) but it only fires on
  the context-creation path, which the default launch reaches later — so we hit the
  raw Runtime error first. NVIDIA's own CuTeDSL Hopper example fails identically.
* Fixable in principle by installing ``cuda-python <= 12.9`` or a >= 580 driver.
  Neither is worth doing: tvm-ffi is the path FA4 uses anyway, and the Runtime API
  is only reached by machinery we bypass (device enumeration, the DSL's own event/
  profiling helpers — we time with ``torch.cuda.synchronize`` instead).

So every kernel here is invoked as:

1. wrap tensors with :func:`to_cute` (``enable_tvm_ffi=True``);
2. build a placeholder stream with :func:`env_stream`;
3. ``cute.compile(fn, *args, stream, options="--enable-tvm-ffi")``;
4. call the compiled object *without* the stream — tvm-ffi injects it.

:func:`jit_cache` memoizes step 3, which otherwise costs tens of seconds per
distinct shape/dtype signature.

**The DSL modules are imported at module scope and re-exported from here.** They used to
sit behind ``lru_cache``'d accessor functions (``cute_mod()``, ``sm90_mod()``, ...) so that
``import focus`` would survive on a machine without ``nvidia-cutlass-dsl`` — CuTe-DSL was
an *optional* extra. It is not any more: it is a hard dependency in ``pyproject.toml``,
alongside ``quack-kernels`` and ``apache-tvm-ffi``, because the production MSA attention
path is written in it and there is no fallback to degrade to. With the dependency forced,
the accessors bought nothing but a layer of indirection and a per-kernel-builder unpacking
line (``utils, sm90_utils, LayoutEnum = sm90_mod()``) repeated a dozen times.

⚠️ **``flash-attn-4`` is still optional** (``pip install 'focus[fa4]'``) — only the
archived FA4-backed path needs it, and that path does its own lazy import. Do not confuse
"CuTe-DSL is required" with "FA4 is required": the whole point of ``bsa_attn_cute`` is
that it needs the former and not the latter.
"""
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.runtime import from_dlpack
from cutlass.utils.layout import LayoutEnum

# `cutlass.cute.nvgpu.cpasync` — the async global->smem copy ops, needed for gathered
# loads (see idiom 15). ⚠️ Note the commit/wait pair is **not** here but on `cute.arch`
# (`cp_async_commit_group` / `cp_async_wait_group`).
import cutlass.cute.nvgpu.cpasync as cpasync  # noqa: E402  (grouped with its comment)

# quack — FA4's own SM90 helpers, and **not** interchangeable with
# `cutlass.utils.hopper_helpers` above: FA4 imports both. In particular
# `make_smem_layout` with a `major_mode_size` override lives **only** in quack, and it is
# what lets one swizzled K tile serve as a WGMMA operand in *both* orientations (idiom 16).
# `copy_utils` carries `get_smem_load_A`, the `ldmatrix` smem->register loader an
# `a_source=RMEM` A operand needs (idiom 19).
#
# Aliased `q_sm90_utils` because kernel modules import it next to `sm90_utils` and the two
# are one letter apart in meaning; keeping the `q_` prefix at the import site means a
# call site is never ambiguous about which library it reached for.
import quack.copy_utils as copy_utils  # noqa: E402
import quack.layout_utils as layout_utils  # noqa: E402
import quack.sm90_utils as q_sm90_utils  # noqa: E402

__all__ = [
    "cutlass", "cute", "utils", "sm90_utils", "LayoutEnum", "cpasync",
    "q_sm90_utils", "layout_utils", "copy_utils", "from_dlpack",
    "to_cute", "align_for_kernel", "broadcast_dims", "env_stream",
    "compile_kernel", "jit_cache", "pick_cp_cols",
]


def to_cute(t: torch.Tensor, assumed_align: int = 16, leading_dim: int = -1):
    """Wrap a torch tensor as a CuTe tensor on the tvm-ffi path.

    Marks the layout **dynamic** so strides become runtime parameters rather than
    compile-time constants. Without this a compiled kernel is bound to the exact
    strides it saw, which (a) rejects perfectly valid non-contiguous inputs — e.g.
    ``qkv[:, 0]`` out of a fused QKV tensor, the common case in real models — and
    (b) forces a recompile per stride combination.

    ``leading_dim`` names the dimension that must stay contiguous (default: the
    last), which is what lets the compiler vectorize loads. All other dimensions may
    have arbitrary strides. Pass ``leading_dim=None`` for a fully dynamic layout when
    even that cannot be assumed — at the cost of vectorization.

    ``assumed_align`` is in bytes; it is a *promise* to the compiler, so callers must
    ensure it actually holds (see :func:`align_for_kernel`). Use 4 for int32
    metadata, whose base need not be 16B aligned.
    """
    if t is None:
        return None
    tensor = from_dlpack(t.detach(), assumed_align=assumed_align, enable_tvm_ffi=True)
    if leading_dim is None:
        return tensor.mark_layout_dynamic()
    if leading_dim == -1:
        leading_dim = t.ndim - 1
    return tensor.mark_layout_dynamic(leading_dim=leading_dim)


def _has_aligned_pointer(t: torch.Tensor, align_bytes: int) -> bool:
    return t.data_ptr() % align_bytes == 0


def _is_aligned_layout(t: torch.Tensor, align_bytes: int) -> bool:
    """Whether the tensor satisfies the pointer/stride ABI the kernels assume."""
    if t.stride(-1) != 1 or not _has_aligned_pointer(t, align_bytes):
        return False
    stride_alignment = max(1, align_bytes // t.element_size())
    return all(s == 0 or s % stride_alignment == 0 for s in t.stride()[:-1])


def align_for_kernel(t: torch.Tensor, align_bytes: int = 16):
    """Return ``t`` if it already meets the kernel ABI, else a contiguous copy.

    ``assumed_align`` in :func:`to_cute` is a promise, not a request: if the pointer
    or the strides do not actually satisfy it, the vectorized accesses the compiler
    emits are invalid. So canonicalize here rather than letting a misaligned tensor
    through. A non-contiguous but *properly aligned* tensor is passed through
    untouched — that is the whole point of marking layouts dynamic.

    Mirrors FA4's ``maybe_contiguous``. Note this is stricter than
    ``focus.kernels.common.py_utils.maybe_contiguous``, which only ensures the last dimension
    is contiguous and does not look at pointer alignment.
    """
    if t is None:
        return None
    if t.is_contiguous():
        return t if _has_aligned_pointer(t, align_bytes) else t.contiguous().clone()
    if not _has_aligned_pointer(t, align_bytes):
        return t.contiguous()
    return t if _is_aligned_layout(t, align_bytes) else t.contiguous()


def broadcast_dims(t: torch.Tensor):
    """Which dimensions are broadcast (stride 0).

    **Required in any compile key.** ``mark_layout_dynamic`` makes strides dynamic
    but keeps ``stride == 0`` *static*, because a broadcast dimension changes the
    addressing structure rather than just a number. So a kernel compiled for a
    broadcast tensor is not interchangeable with one compiled for a dense tensor —
    and since the stride values are no longer checked, reusing the wrong one is a
    *silent* wrong answer. FA4 keys on this for the same reason.
    """
    strides = t.stride()
    if 0 not in strides:
        return (False,) * len(strides)
    return tuple(s == 0 for s in strides)


def env_stream():
    """A placeholder stream; tvm-ffi substitutes **its own env stream** at launch.

    ⚠️ **That env stream does NOT follow torch's current stream.** Measured:

        default stream:   ffi = 0x0    torch = 0x0          <- agree
        inside a side stream: ffi = 0x0    torch = 0x55b1...  <- do NOT agree

    So a kernel launched from inside ``with torch.cuda.stream(s)`` still goes to the
    **default** stream. See idiom 18 for the failure modes and the fix
    (:func:`tvm_ffi.use_torch_stream`).
    """
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def compile_kernel(fn, *args):
    """``cute.compile`` with the tvm-ffi launch path enabled (see module docstring)."""
    return cute.compile(fn, *args, options="--enable-tvm-ffi")


def jit_cache():
    """A dict for memoizing compiled kernels, keyed by the caller's compile key."""
    return {}


def pick_cp_cols(cols_max: int, thread_num: int, tile_rows: int):
    """Widest cp.async thread-layout column count that partitions the tile exactly.

    For a copy of a ``(tile_rows, D)`` block by ``thread_num`` threads each moving ``VEC``
    contiguous elements, the thread layout is ``(thread_num // cols, cols)`` with
    ``cols_max = D // VEC``. Three conditions must hold, and **all three are
    load-bearing**:

    * ``cols_max % cols == 0`` -- thread columns tile the row's VEC-units;
    * ``thread_num % cols == 0`` -- the row count is an integer;
    * ``tile_rows % (thread_num // cols) == 0`` -- those rows tile the block's rows.

    🔴 **The obvious choice ``cols = cols_max`` is silently wrong at ``head_dim = 96``.**
    It gives ``(256 // 12, 12)`` = ``(21, 12)`` = **252 threads, not 256**
    (``256 % 12 = 4``), which idiom 15f lists as a silently wrong partition. Measured: the
    kernel **runs to completion and returns finite values**, differing from the scalar
    path by ``rel 3.2e-1`` in dQ, and by ``rel 1.5`` against a dense-causal reference in
    the forward. **Nothing raises** -- do not rely on a crash to catch this class of bug.

    Picking the *widest* valid ``cols`` keeps each thread's run as contiguous as possible.
    Measured: D=64 -> ``(32, 8)``, D=128 -> ``(16, 16)`` (reproducing the layouts that were
    previously hardcoded, **bitwise**), D=96 -> ``(64, 4)``.

    ⚠️ **Generalizing this beats gating on it.** An intermediate fix sent D=96 to a scalar
    load loop: correct, but **2.35-3.49x slower**, and it made D=96 slower than D=128
    despite carrying only 75% of the work.

    ⚠️ **This condition is WEAKER than the `(thread_num) % (D // VEC) == 0` test it
    replaced, so some head_dims changed behaviour.** Audited, since a widened gate can
    expose untested paths:

    ==== ===================== ==============================================
    D    before                after
    ==== ===================== ==============================================
    32,  async, same layout    unchanged -- **bitwise identical** (verified
    64,                        over varlen / MQA / MHA / GQA shapes, and
    128,                       within 1.002x on a 32-config timing sweep)
    256
    96   refused / scalar      ``(64, 4)`` async -- the point of the change
    160  refused / scalar      async, and **correct** (rel 2.2e-3)
    192  refused / scalar      async, but fails loudly on an unrelated
                               pre-existing limit: smem 329728 > 232448 B
    ==== ===================== ==============================================

    D=256 hits that same smem ceiling. ⚠️ Note ``msa_fwd_cute`` / ``msa_bwd_dq_gqa`` are
    exported **without** going through ``_fa4.validate_sm90``, so these head_dims are
    genuinely reachable -- which is why the audit was necessary rather than academic. No
    widened case fails *silently*; 192/256 raise.

    Args:
        cols_max: ``D // VEC`` -- VEC-sized units along the contiguous dimension.
        thread_num: Threads participating in the copy. Must be a Python constant.
        tile_rows: Rows in the copied block (``TK`` for a KV tile).

    Returns:
        The chosen column count, or ``None`` if no layout works (caller should fall back
        to a scalar loop or refuse).
    """
    best = None
    for cols in range(1, cols_max + 1):
        if cols_max % cols or thread_num % cols or tile_rows % (thread_num // cols):
            continue
        best = cols
    return best


# ---------------------------------------------------------------------------
# SM90 WGMMA idioms
# ---------------------------------------------------------------------------
#
# These are undocumented and were established empirically against NVIDIA's own
# CuTeDSL Hopper examples (see reference/cutlass-dsl-examples/, downloaded from
# NVIDIA/cutlass examples/python/CuTeDSL/cute/hopper/kernel/). A verified minimal
# 128x128x64 bf16 tile GEMM lives at
# reference/cutlass-dsl-examples/_verified_wgmma_tile_gemm.py (rel err 8e-8).
#
# 1. Build swizzled smem layouts and tiled MMAs INSIDE the @cute.jit / @cute.kernel
#    body. `make_swizzle` needs an MLIR Context, so host-side construction raises
#    "requires a Context"; and passing a composed layout across the jit->kernel
#    boundary fails with "op using value defined outside the region".
#
# 2. Derive the MMA major mode from the SAME LayoutEnum used for the smem layout:
#        la = LayoutEnum.ROW_MAJOR
#        smem = sm90_utils.make_smem_layout_a(la, (M, N, K), dtype, stages)
#        mma  = sm90_utils.make_trivial_tiled_mma(..., la.sm90_mma_major_mode(), ...)
#    Passing a raw `warpgroup.OperandMajorMode.K` instead produces an smem layout
#    that `cute_nvgpu.make_gmma_smem_desc` refuses to legalize.
#
# 3. Keep the STAGED layout (with its PIPE mode). `cute.slice_`-ing the stage away
#    yields a nested shape the GMMA descriptor also rejects. Index the stage on the
#    tensor (`sA[(i, j, stage)]`) or slice the *fragment* after partitioning.
#
# 4. The swizzle belongs on the POINTER, not the layout:
#        sA = storage.sA.get_tensor(layout.outer, swizzle=layout.inner)
#    (equivalently `allocate_tensor(..., swizzle=layout.inner)`). The atom rejects a
#    composed layout on the operand, and the error message says as much.
#
# 5. `tiler_mn` passes the PER-ATOM M (64 for WGMMA), while `atom_layout_mnk`
#    carries the warpgroup count: `atom_layout_mnk=(tile_m // 64, 1, 1)`,
#    `tiler_mn=(64, tile_n)`.
#
# 6. Slice the MMA per thread: `tiled_mma.get_slice(tidx)`. Using `get_slice(0)`
#    compiles and runs but writes only 1/256 of the output -- it looks like a
#    numerics bug, not an indexing one, so it is easy to misdiagnose.
#
# ---------------------------------------------------------------------------
# Chaining two MMAs (attention: S = QK^T, then O = PV)
# ---------------------------------------------------------------------------
#
# Found while writing attention_cute_fwd.py. Each of these produced a *plausible*
# wrong answer rather than an error, which is what made them expensive.
#
# 7. A second MMA that accumulates across loop iterations needs
#        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
#    WGMMA otherwise OVERWRITES the accumulator, so O ends up equal to the last
#    live KV block's contribution alone. The softmax denominator still accumulates
#    correctly, so the output is a *uniform constant multiple* of the right answer
#    (we saw 0.32 across every component) and rows spanning a single KV block are
#    exact -- it reads as a masking bug, not an accumulation bug. Diagnostic: if
#    `out / ref_using_only_the_last_block` is constant, this is it.
#
# 8. The second MMA's B operand may need a different major mode, and hence a
#    transposed smem tile. For O = P(TQ,TK) @ V(TK,D): N=D and K=TK, so
#    `make_smem_layout_b(..., (TQ, D, TK), ...)` describes a (D, TK) tile -- i.e.
#    sV holds V TRANSPOSED and is MN-major, unlike sK which is K-major. Write it in
#    transposed (`sV[(c, r, 0)] = mV[...]`) and pass `LV.sm90_mma_major_mode()`.
#    Storing it untransposed yields elementwise-plausible garbage.
#
# 9. A and B fragments must agree on their K mode. Both Q/K here are stored
#    (row, dim) with dim contiguous, so BOTH take LayoutEnum.ROW_MAJOR. A
#    COL_MAJOR B gives a flat K mode (e.g. `8`) against A's nested `(4,2)`, and
#    `cute.gemm` rejects the triple with "invalid layout of A/B/D".
#
# 10. Fragments built from a staged smem layout carry a trailing PIPE mode that the
#     accumulator does not have; index it off (`frag[None, None, None, 0]`) or
#     `cute.gemm` rejects A/B/D on mode count.
#
# ---------------------------------------------------------------------------
# Other DSL constraints
# ---------------------------------------------------------------------------
#
# 11. A kernel may not `return` early out of a **staged** (runtime-conditional)
#     branch: a staged for/while/if lowers to an MLIR region that runs as a whole,
#     so there is no "jump out" semantics. The rule is narrower than it first looks
#     — the DSL's own diagnostic spells out the escape hatch: a branch whose
#     condition is decided at *compile* time (`if const_expr(...)`,
#     `for ... in range_constexpr(...)`) is unrolled in Python, so an early return
#     inside it is fine. A bare `return` at the end of a function is also fine
#     (NVIDIA's fmha.py has one) since it exits nothing.
#
#     Consequence for tile bounds: an out-of-range tile whose predicate depends on
#     runtime `seqlen` cannot bail out, so it must guard its work and run to the
#     end, still executing barriers and occupying an SM slot. The better structure
#     — used by both FA4 and NVIDIA's fmha — is a **persistent tile scheduler**:
#     size the grid by SM count and loop `while work_tile.is_valid_tile`, which is a
#     loop condition rather than an early exit, and hands out only real work. That
#     matters most for varlen, where a grid sized by the longest document leaves
#     short documents spinning.
#
# 12. Compiled objects bake in concrete tensor shapes, so a compile cache must key
#     on them (total tokens, heads, seq_num, ...), not just on the tile config.
#
# 13. `cute.compile` with `--enable-tvm-ffi` requires at least one GPU tensor among
#     the arguments, or it raises an ICE ("EnvStream cannot be detected"). Probe
#     kernels that only print need a dummy tensor argument.
#
# 14. Accumulator value-mode structure (verified by dumping
#     `partition_C(make_identity_tensor(...))` to a tensor): for a (TQ, TK)
#     accumulator the layout is ((2, 2, 16), 1, 1) where mode 1 selects the ROW, so
#     softmax state is per-row, indexed by that middle index -- not per element. The
#     four lanes holding the rest of a row are consecutive, so
#     `warp_reduction_max/sum(..., threads_in_group=4)` is the correct row reduction
#     (confirmed empirically: tids 0-3 reduce together). The QK and PV accumulators
#     share the same row map, so element `e` of one is the same row as element `e` of
#     the other -- no search needed.
#
# 17. **The packaged `TiledCopy` helpers assume a REGULAR gmem tile — a gather can't use
#     them.** `quack.copy_utils.tiled_copy_2d(dtype, threads_per_row, num_threads,
#     num_copy_elems)` is exactly what FA4 builds by hand for Q/K/V/dO
#     (`flash_bwd.py:238-276`, `universal_copy_bits = 128`, `order=(1, 0)` thread layout),
#     and it is the right thing to reach for **when the rows are contiguous** — FA4 gets
#     that from `cute.local_tile(mQ_cur, blkQ_shape, ...)` (`flash_bwd.py:595`).
#
#     It does NOT fit a gathered load, where row `m` maps to some `(token, head)` computed
#     at runtime: `local_tile`/`partition_S` cannot express non-contiguous rows. The
#     decisive precedent is that **FA4 abandons the helper in exactly this situation** —
#     `topk_gather_kv.py:255-275` computes a per-row pointer (`make_ptr` → `make_tensor`)
#     and calls `cute.copy` row by row.
#
#     So for a gather: hand-roll the row address, and vectorize along the contiguous
#     (head_dim) axis to cut issue count. ⚠️ If you need it **async** (`cp.async`), you
#     must go through `cute.copy` + a copy atom — plain element assignment cannot emit an
#     async instruction. Reuse `tiled_copy_2d`'s *atom* then, but keep your own
#     partitioning.
#
# 16. **A transposed operand needs NO second smem copy — use a transpose *view*.**
#     If a kernel needs both `K` (for `S = Q·Kᵀ`) and `Kᵀ` (for `dQ = dS·K`), the obvious
#     move is to store K twice. Don't: FA4's SM90 backward stores it **once** and derives
#     the other orientation with `quack.layout_utils.transpose_view`, which is five lines
#     of pure layout algebra -- `cute.composition(a, make_ordered_layout(shape, order))`,
#     same iterator, same swizzle, **zero data movement**
#     (`flash_bwd_sm90.py:1206`, verified against `quack/layout_utils.py:10-14`).
#
#     The one real constraint: the smem layout atom must be legal for both orientations.
#     FA4 gets that by building the tile with `quack.sm90_utils.make_smem_layout(...,
#     major_mode_size=tile_hdim // wg_d)` -- the comment there is literally
#     "Accomodate both K and K.T" (`flash_bwd_sm90.py:220-228`). Note `make_smem_layout`
#     with that override exists **only in quack**, not in `cutlass.utils.hopper_helpers`
#     (re-exported here as ``q_sm90_utils`` / ``layout_utils`` / ``copy_utils``). Verified here: a `(TK, D)` ROW_MAJOR tile + `transpose_view`
#     feeds the MN-major WGMMA B operand at rel 1.4e-7, for `major_mode_size` in
#     {32, 64, 128}.
#
#     Cost of getting this wrong: our dQ kernel carried a duplicate `sKt` for a while --
#     +32 KB smem and a third of the K/V load traffic, for nothing.
#
#     ⚠️ FA4 leaves a real hole here and says so in a comment it never acted on
#     (`flash_bwd.py:1230`: "We need to clear the sK smem tiles since we'll use sKt for
#     mma_dq"). Predicated-off K rows are **not** zero-filled (`CopyG2SOp` is used, not the
#     ZFILL variant), and in the `dQ = dS·K` GEMM those rows are the *reduction*
#     dimension -- garbage there is summed in, with no downstream mask to kill it. It only
#     works because `dS` is exactly 0 in those columns, i.e. it relies on
#     `0 * garbage == 0`, which fails for NaN/Inf. If you adopt the view, keep zeroing the
#     OOB rows on load (we do).
#
# 15. **Indirect (gathered) loads work, and can be async.** A dynamic row index held
#     in smem may index a gmem tensor directly (`mQ[(row, head, c)]` with `row` a
#     runtime value); out-of-order / non-monotone indices are fine. It can also be
#     driven through `cpasync.CopyG2SOp`, which measured **14.3x faster** than the
#     equivalent scalar element loop (268 -> 3842 GB/s effective, H20) -- but read the
#     "size the win" note at the end before assuming that ratio reaches your kernel.
#     Copy the
#     shape from FA4's `topk_gather_kv.py` (`CpasyncGatherKVManager.load_X`) rather
#     than inventing one; it already handles predication for invalid rows.
#
#     🔴 **`cp.async` moves gmem -> smem WITHOUT passing through the register file**
#     (LDGSTS), unlike `LDG` + `STS`. Two consequences worth knowing before designing
#     around it:
#
#     * **Data cannot be transformed in flight.** Anything that wants to modify values on
#       the way in (a rotation, a cast, a scale) has to either use the scalar path or do a
#       separate read-modify-write pass over smem afterwards.
#     * ⚠️ **But "use the scalar path so the transform is free" is usually the wrong
#       trade.** Measured on the fused backward's dynamic PE: rewriting Q's load as scalar
#       LDG+STS with the rotation riding through registers removed the smem round trip
#       *and* a barrier -- and still came out **1.685x against 1.30x** for cp.async plus a
#       separate rotation pass. One `cp.async` moves 8 bf16 asynchronously; a scalar gather
#       cannot compete. Same conclusion as the K/V load round (cp.async worth 1.14-2.00x
#       there, replacing exactly that scalar path).
#
#     Six ways this silently produces WRONG DATA rather than an error:
#
#     a. **A SWIZZLED smem destination cannot be addressed by hand.** Writing
#        `make_ptr(..., (sQ.iterator + sQ.layout(crd)).toint())` compiles and runs but
#        reads/writes the wrong element, because -- per idiom 4 -- the swizzle lives on
#        the POINTER, not in the layout. Verified minimally: write known values into a
#        swizzled `sQ` by subscript, then read `(1, 8)` back through
#        `iterator + layout(...)` and get the value of `(1, 0)`. This cost real debug
#        time in `attention_cute_bwd.py` (dV came out at rel 0.95-2.2).
#        **The destination must come from `TiledCopy.partition_D(sQ[None, None, 0])`**
#        (slice off the staged layout's PIPE mode first) -- that fragment carries the
#        swizzle. Only the GMEM side may be hand-computed, since it is unswizzled.
#     b. `iterator + offset` **drops the alignment**, down to the element width
#        (2 bytes for bf16), while a 128b cp.async atom requires 16. That one does
#        at least fail loudly (IR verification). Restore it with `ptr.align(16)` or
#        `cute.make_ptr(..., assumed_align=16)` -- on BOTH the gmem and smem side.
#     c. `cute.make_layout((M, N))` is **COLUMN-major** by default (stride `(1, M)`).
#        So "8 contiguous elements along N" are actually `M` apart, the 16B
#        contiguity requirement is unmet, and exactly 1 element of every 8 lands --
#        with no error. Symptom: non-zero columns at 0, 8, 16, ... which reads like a
#        mis-specified TV layout. Write `stride=(N, 1)` explicitly.
#     d. A TiledCopy must be built INSIDE the MLIR context (same rule as idiom 1),
#        else `requires a Context but none was provided`.
#     e. The `pred` tensor's shape must equal the copy's ELEMENT COUNT, not 1. Passing
#        a single bool ICEs with "expects pred to have compatible shape with: (8,(1))".
#     f. A hand-rolled thread layout `(thread_num // (D // VEC), D // VEC)` must account
#        for EVERY thread and tile the block exactly. At `D = 96` it gives `(21, 12)` =
#        **252 threads, not 256** (`256 % 12 = 4`) and the partition is silently wrong.
#        ⚠️ **Silently means silently: nothing raises, nothing crashes, the output is
#        finite.** Measured: dQ differs from its own scalar path by **rel 3.2e-1**, the
#        forward returns **rel 1.5** against a dense-causal reference. D=64/128 are bitwise
#        identical between paths, so this bites at exactly one supported head_dim, and
#        `validate_sm90` accepts it.
#        ⇒ **Use `pick_cp_cols()`** (above) rather than `D // VEC`; it searches for a
#        layout meeting all three divisibility conditions. ⚠️ Do NOT "fix" this by gating
#        the async path off for the offending head_dim -- that was tried and the scalar
#        fallback measured **2.35-3.49x slower**, making D=96 slower than D=128 despite
#        75% of the work. And **test every head_dim `validate_sm90` accepts**: the forward
#        carried this latent for as long as its grid was D=128-only.
#     g. `commit_group`/`wait_group` are NOT on the `cpasync` module; they are
#        `cute.arch.cp_async_commit_group()` / `cute.arch.cp_async_wait_group(0)`.
#
#     **A transposed destination defeats cp.async entirely -- but a *swizzled* one does
#     not.** These are two different things and conflating them cost a wrong diagnosis
#     (design doc section 2.21). Specifically:
#     - A transposed **store** is fatal: `sDO` is stored as `(D, TQ)` (MN-major) for the
#       dV GEMM, so writing into it walks GMEM along the token axis -- not 16B
#       contiguous. That operand has to stay on the scalar path.
#     - **Swizzle is fine.** cp.async writes a swizzled WGMMA tile correctly, verified
#       against the scalar store at rel 1.42e-7. The wording here used to read as if
#       swizzle itself were the obstacle, which nearly killed the forward's cp.async
#       route before it was tried.
#
#     ⚠️ **`transpose_view` works on a B operand but NOT on an A operand.** Measured while
#     probing a merged dQ+dK+dV kernel: feeding `transpose_view(sDS)` as the A operand of
#     `dQ = dS.T @ K` fails at MLIR legalization --
#     `failed to legalize operation 'cute_nvgpu.make_gmma_smem_desc' that was explicitly
#     marked illegal`. The B-operand transposes elsewhere in this repo (K/K.T, Q for dK,
#     dO for dV) are all fine. So an operand needed in the *other* direction as **A** has to
#     be stored a second time, transposed.
#
#     **The way out for an operand that needs transposing: store it contiguously and
#     transpose by a *view*.** The forward's V does this -- `make_smem_layout(...,
#     major_mode_size=D // (M // 64))` to store `(TK, D)` contiguously, then
#     `layout_utils.transpose_view` for the WGMMA operand: same bytes, same swizzle, zero
#     data movement. Same trick as idiom 16's K-and-K.T. ⚠️ Feeding WGMMA an
#     *un*-transposed V is not merely slower, it is **silently wrong** (measured rel
#     1.4e0 vs 1.4e-7) -- the B operand's transposition is a hard requirement.
#
#     **`pred=` SKIPS the copy, it does not zero the destination.** Predicated-off
#     elements keep whatever was there before -- which, with multiple pipeline stages, is
#     the *previous* stage's data. For K that is fatal: its rows are the reduction
#     dimension of `Q@K.T`, so stale bytes are summed in and no downstream mask can
#     remove them (22 tests failed on exactly this). Either zero explicitly
#     (`if inb: copy else: fill(0)`) or pre-clear the tile.
#
#     **Size the win before paying for it.** The 14.3x above is pure-load throughput for
#     a full tile. In the real dV kernel, after gather-packing cut the segment count 14x,
#     loads are only 19-32% of runtime (indirect addressing alone: 10-20%) -- so
#     cp.async's ceiling there is 1.2-1.5x. Measure the share, not just the ratio.
#
#     **TMA vs cp.async on SM90 — pick cp.async.** TMA is *feasible* here (verified: a 3D
#     gmem tensor + 2D tiler builds an atom fine, and it composes with
#     `mark_layout_dynamic`), but its completion is only observable through mbarriers, so
#     it drags in mbarrier arrays, stage counters and an `elect_one` producer/consumer
#     split.
#
#     ⚠️ **This used to claim "every SM90 kernel FA4 ships uses cp.async with zero TMA
#     atoms". That is false** -- counted directly:
#
#         file                  make_tiled_tma_atom   CopyG2SOp   mbar
#         flash_fwd_sm90.py              6                0        16
#         flash_bwd.py                   0                2         0
#
#     Same author, same architecture: the **forward** uses TMA + mbarriers + full warp
#     specialization, the **backward** uses cp.async. So the honest reading is narrower:
#     cp.async keeps SM90 code shorter (`flash_bwd.py` is 1346 lines with 0 `mbar` versus
#     `flash_bwd_sm100.py`'s 4171 with 100), and it is the right *starting* point -- our
#     forward reached 2.46x FA4 with cp.async + double buffering and no warp
#     specialization at all (design doc section 2.21). But FA4's own forward shows the
#     ceiling is higher with TMA + mbarriers, so that is where the remaining gap lives,
#     not a dead end. Revisit when the simple pipeline is exhausted.
#
#     Two things that do NOT work in 4.6.2, so don't plan around them:
#
#     * `cute.gather` / `cute.scatter` exist but are not exported from the `cute`
#       top level (`from cutlass.cute.tensor import gather`), and require a STATIC
#       shape and a non-composed layout. Element-wise SSA semantics -- not an async
#       tile gather.
#     * **TMA `tile::gather4` is documented but unimplemented.** `helpers.py:617`
#       describes `CopyBulkTensor2DGather4G2SOp` in detail and the MLIR layer has a
#       `TmaLoadMode.gather4` enum, but the Python Op class does not exist anywhere
#       in the tree (only that docstring mentions it). Docs landed ahead of code.
#
# 18. **The kernels launch on tvm-ffi's env stream, which does NOT follow torch's
#     current stream.** `env_stream()` hands `cute.compile` a *fake* stream that
#     tvm-ffi resolves at launch time -- but it resolves to its own env stream, which
#     defaults to the **default stream (0x0)** and is not affected by
#     `torch.cuda.stream(...)`. Measured:
#
#         default:            ffi = 0x0   torch = 0x0         <- agree
#         inside side stream: ffi = 0x0   torch = 0x55b1...    <- do NOT agree
#
#     Two failure modes, both nasty:
#
#     * **CUDA graph capture.** `with torch.cuda.graph(g)` switches torch to a capture
#       stream, but our kernels keep launching on the default stream. Depending on what
#       else is in the region this either raises ("operation failed due to a previous
#       error during capture") or -- worse -- **captures a graph that does not contain
#       our kernels at all**, so `replay()` silently leaves the output untouched
#       (observed: dQ output all zeros, max|diff| 3.06e4, nothing raised).
#     * **Any side stream.** Concurrency and cross-stream dependencies are silently
#       lost, since the work lands on the default stream regardless.
#
#     Fix -- wrap the region in tvm-ffi's own context manager, which accepts a torch
#     stream *or a graph*:
#
#         with tvm_ffi.use_torch_stream(torch.cuda.graph(g)):
#             out = msa_bwd_dq_gqa(...)          # replay() now bitwise == eager
#
#     Verified on dQ (varlen and single-sequence, 3x replay each, `torch.equal` vs the
#     eager result). Pinned by `test_dq_gqa_cuda_graph_replay_matches_eager`.
#
#     ⚠️ Note this buys **no speed** for these kernels: dQ is compute-bound (CPU issue
#     0.26 ms vs 4.9-44 ms of device time), and graph replay measures the same as eager
#     (23.534 vs 23.536 ms). It is a correctness/composability property, not a perf one.
#
# 19. **An `a_source=RMEM` WGMMA A operand: how to load it, and what it costs.**
#     WGMMA (`wgmma.mma_async`, SM90) reads A from **shared memory via a descriptor** by
#     default. `a_source=OperandSource.RMEM` switches it to registers instead. Four things
#     to know, three of which produce a *plausible wrong answer* rather than an error:
#
#     a. **`make_fragment_A(partition_A(sQ))` no longer returns a data tensor.** Under
#        `rs` it is a WGMMA *descriptor* (`smem_desc_view`); `.load()` on it raises
#        "doesn't support load and store". Build the fragment from
#        `make_rmem_tensor(partition_shape_A((M, D)), DT)` instead.
#     b. **The load is an `ldmatrix` s2r copy**, via
#        `quack.copy_utils.get_smem_load_A(mma, sQ, tidx, with_dst_tensor=True)`. Handing
#        `autovec_copy` an rmem->rmem pair fails IR verification (the universal_copy atom
#        wants 256-bit alignment).
#     c. 🔴 **`make_fragment_A` ALLOCATES a new tensor**, so the copy must target the
#        fragment, not the rmem tensor you passed in -- printing both shows different
#        addresses. Loading into the input leaves the fragment the GEMM reads
#        uninitialized: measured max|err| 47 in an isolated GEMM, and *stably* so (no
#        run-to-run variation), which reads like a layout bug rather than an aliasing one.
#     d. 🔴 **WGMMA CONSUMES the A registers.** One `cute.gemm` per load is correct; a
#        second GEMM from the same fragment reads clobbered values. The error pattern is
#        distinctive: a tile with `union_num == 1` is right (7.7e-3) while `union_num == 2`
#        is wrong (0.41). So a loop issuing N GEMMs needs N loads. ⚠️ Design doc section
#        5.1 hypothesised the *opposite* ("`wait_group(0)` does not guarantee the A
#        registers may be overwritten") and spent a round on barriers; the truth is they
#        are released immediately and destroyed.
#
#     **Cost.** In isolation `rs` is **free** -- a 512-GEMM throughput probe measures
#     119.5 vs 119.7 TFLOPS (1.002x) including a per-GEMM `ldmatrix` reload, and stays at
#     1.00x with a second live fp32 accumulator, with a runtime loop bound, and at
#     1 CTA/SM. **But inside `attention_cute_fwd.py` the same switch costs 1.39-1.59x**,
#     with nothing else changed. Excluded by ablation: register pressure (adding an
#     equally-sized live fragment to the `ss` path costs only 1.04-1.07x), the load
#     mechanism (register-to-register restore is no better), issue serialization (double
#     buffering the fragment is *worse*), and occupancy. **The mechanism is not
#     identified** -- see design doc section 5.2 (e). Do not assume `rs` is cheap in a
#     long mainloop just because it is cheap in a microbenchmark.
#
#     Note `frag_kind` (`ss` vs `rs`) is baked into the MMA atom at build time and the two
#     **cannot be mixed** on one MMA: passing an smem-derived fragment to an `rs` atom
#     fails with "expect shared based input memref with smem related frag type".

# Startup hooks for OLMES subprocesses in the shared environment. Auto-imported by CPython (site.py).
#
# Both fixes exist because olmes pushes work into OTHER processes whose entry
# point we don't control, so anything set only in the parent (e.g. in
# evaluation/run.py) is invisible to them.
#
# ---------------------------------------------------------------------------
# 1) multiprocessing: spawn for CUDA workers, fork for the code sandbox
# ---------------------------------------------------------------------------
# Two REQUIREMENTS THAT CONFLICT, both discovered the hard way:
#
# (a) olmes' DP workers (oe_eval/run_eval.py:665) MUST use spawn. run_eval.py
#     initializes CUDA in the parent before starting workers, so under fork each
#     one dies with "Cannot re-initialize CUDA in forked subprocess" -- which
#     olmes swallows into a generic "Init Failure on GPU ['0']".
#     It has to be the GLOBAL default: run_eval.py builds its mp.Queue()s from
#     the default context, and a spawn Process can't receive fork-context queues.
#
# (b) The code-execution sandbox MUST use fork. It passes a compiled **code
#     object** both to Process(args=...) (code_execution_local.py:44) and through
#     a ProcessPoolExecutor (code_eval_routes.py:49). Code objects are
#     unpicklable, so under spawn EVERY code test dies and the Code cluster
#     silently scores 0.0 with exec_result="failed" -- no traceback, no warning,
#     just wrong numbers. Confirmed: HumanEval completions that pass when exec'd
#     by hand were all reported failed.
#
# Resolution: global default = spawn, with the code-eval path pinned to a fork
# context (both its Process and its ProcessPoolExecutor).
#
# NOTE: _SplitProcess must be module-level, not a closure -- spawn pickles the
# Process object itself, and a local class gives
# "AttributeError: Can't pickle local object".
#
# ---------------------------------------------------------------------------
# 2) Register our custom model_types (opt-in via env)
# ---------------------------------------------------------------------------
# olmes' launcher shells out to `python -m oe_eval.run_eval`
# (oe_eval/launch.py:379) and THAT process builds the model, so registering in
# evaluation/run.py does nothing for it -- the subprocess still dies with
# "Transformers does not recognize this architecture".
#
# Env vars DO cross the process boundary, so we gate on RIROPE_EVAL_REGISTRY
# (set by evaluation/run.py) and register here, where
# every process picks it up: launcher, run_eval subprocess, and DP workers.
#
# Enabled by the evaluation/run.py launcher.

import multiprocessing

_FORK_CTX = multiprocessing.get_context("fork")
_SPAWN_PROCESS = multiprocessing.get_context("spawn").Process

# Targets whose module basename matches these run under fork (see (b) above).
_FORK_TARGET_MODULES = ("code_execution_local",)


class _SplitProcess(_SPAWN_PROCESS):  # type: ignore[misc,valid-type]
    """Spawn by default; fork for the code-eval sandbox.

    Also pins each olmes DP worker to its own GPU. THE BUG: load_model_mp
    (run_eval.py:375) sets os.environ["CUDA_VISIBLE_DEVICES"] *inside* the
    worker, which is too late -- `import oe_eval.run_eval` imports torch (via
    utilities/model_utils), and under spawn the child re-imports that module
    BEFORE calling load_model_mp, so torch has already cached all 8 devices and
    the env write is a no-op. Every worker then builds on cuda:0 and 8 workers
    OOM ("Tried to allocate 13.59 GiB", six 13.91 GiB procs on GPU 0). With 2-4
    workers it doesn't OOM, so it silently wastes 7 of 8 GPUs.

    THE FIX: a spawned child inherits the parent's os.environ at start() time,
    so we set CUDA_VISIBLE_DEVICES in the PARENT around start() and restore it
    after. The child's very first torch import then sees only its own card.
    """

    _CVD = "CUDA_VISIBLE_DEVICES"

    def __init__(self, *args, **kwargs):
        target = kwargs.get("target") or (args[1] if len(args) > 1 else None)
        module = getattr(target, "__module__", "") or ""
        self._rirope_gpu = None
        if module.rsplit(".", 1)[-1] in _FORK_TARGET_MODULES:
            self.__class__ = _FORK_CTX.Process  # type: ignore[assignment]
            _FORK_CTX.Process.__init__(self, *args, **kwargs)  # type: ignore[misc]
            return
        # olmes DP worker: args = (cfg, gpu_ids, req_q, resp_q, is_main)
        if getattr(target, "__name__", "") == "load_model_mp":
            pargs = kwargs.get("args") or (args[3] if len(args) > 3 else ())
            if len(pargs) > 1 and pargs[1]:
                self._rirope_gpu = ",".join(str(g).strip() for g in pargs[1])
        _SPAWN_PROCESS.__init__(self, *args, **kwargs)

    def start(self):
        if not self._rirope_gpu:
            return _SPAWN_PROCESS.start(self)
        import os

        prev = os.environ.get(self._CVD)
        os.environ[self._CVD] = self._rirope_gpu
        try:
            return _SPAWN_PROCESS.start(self)
        finally:
            if prev is None:
                os.environ.pop(self._CVD, None)
            else:
                os.environ[self._CVD] = prev


def _install_mp_split():
    multiprocessing.set_start_method("spawn", force=True)
    multiprocessing.Process = _SplitProcess  # type: ignore[misc]

    # ProcessPoolExecutor inherits the (now spawn) default context. The code-eval
    # compile stage ships code objects through it, so default it to fork. Callers
    # that need spawn can still pass mp_context= explicitly -- we only fill in the
    # default. olmes creates no other ProcessPoolExecutor.
    import concurrent.futures.process as _cfp

    _orig_init = _cfp.ProcessPoolExecutor.__init__

    def _ppe_init(self, max_workers=None, mp_context=None, *a, **kw):
        if mp_context is None:
            mp_context = _FORK_CTX
        _orig_init(self, max_workers, mp_context, *a, **kw)

    _cfp.ProcessPoolExecutor.__init__ = _ppe_init  # type: ignore[method-assign]


def _install_gpu_pinning():
    """Belt-and-braces for the GPU pinning done in _SplitProcess.start().

    _SplitProcess already gives each worker the right CUDA_VISIBLE_DEVICES at
    spawn time (see its docstring). This additionally calls set_device inside
    the worker, so `cuda`/`cuda:0` resolve correctly even if something re-widens
    visibility.
    """
    import sys

    def _wrap(module):
        orig = getattr(module, "load_model_mp", None)
        if orig is None or getattr(orig, "_rirope_pinned", False):
            return

        def load_model_mp(model_load_config, gpu_ids, request_queue, response_queue, is_main):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.set_device(0)  # 0 == this worker's only visible card
            except Exception as exc:  # noqa: BLE001 - fall back to olmes' behaviour
                print(f"[sitecustomize] set_device for {gpu_ids} failed: {exc}", file=sys.stderr)
            return orig(model_load_config, gpu_ids, request_queue, response_queue, is_main)

        load_model_mp._rirope_pinned = True  # type: ignore[attr-defined]
        load_model_mp.__module__ = orig.__module__
        load_model_mp.__qualname__ = orig.__qualname__
        load_model_mp.__name__ = orig.__name__
        module.load_model_mp = load_model_mp

    _hook_module("oe_eval.run_eval", _wrap)


def _hook_module(target_name, on_loaded):
    """Run on_loaded(module) right after `target_name` is first imported."""
    import importlib.abc
    import importlib.util
    import sys

    if target_name in sys.modules:
        on_loaded(sys.modules[target_name])
        return

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != target_name:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            except Exception:  # noqa: BLE001
                return None
            if spec is None or spec.loader is None:
                return None
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                on_loaded(module)

            spec.loader.exec_module = exec_module  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _Hook())


def _install_res_id_fix():
    """Make res_id globally unique so Code-cluster results survive data-parallel.

    THE BUG (olmes, DP only): collate_results (utilities/model_results_collation.py:33)
    assigns ``res_id = i`` -- an index LOCAL to each worker, so all 8 workers emit
    res_id 0..N. CodePassAtK then merges by that id
    (metrics/metric.py:773  ``d[row["res_id"]].update(row)``), so the 8 shards
    overwrite each other and 7/8 of the samples silently vanish.

    Observed on codex_humaneval with 8 workers: requests 5248 (32/doc, correct)
    but predictions only 656 (4/doc) == exactly 5248/8. pass@1/2/4 came out
    0.369/0.442/0.506 while **pass@8 = pass@16 = 0.0** -- pass@k must be
    monotonic in k, and olmes itself documents "k<=repeats", so k=8,16 with only
    4 surviving samples is silently meaningless rather than an error.

    Affects only metrics that merge by res_id: CodePassAtK
    (codex_humaneval / bigcodebench / mbpp / multipl_e). gsm8k and minerva use
    plain PassAtK, which does not merge by res_id -- verified intact
    (10552 requests == 10552 predictions).

    THE FIX: prefix res_id with the worker's PID, making it unique per process
    while staying stable within a worker. The merge then only ever unions rows
    that genuinely belong together.
    """

    def _wrap(module):
        orig = getattr(module, "collate_results", None)
        if orig is None or getattr(orig, "_rirope_res_id_fixed", False):
            return

        import os

        def collate_results(instances, results):
            out = orig(instances, results)
            pid = os.getpid()
            for row in out:
                row["res_id"] = f"{pid}-{row['res_id']}"
            return out

        collate_results._rirope_res_id_fixed = True  # type: ignore[attr-defined]
        collate_results.__module__ = orig.__module__
        collate_results.__qualname__ = orig.__qualname__
        collate_results.__name__ = orig.__name__
        module.collate_results = collate_results

    _hook_module("oe_eval.utilities.model_results_collation", _wrap)


def _register_rirope_models():
    """Arrange for evaluation/registry.py to run -- but LAZILY.

    ⚠️ It must NOT run at interpreter startup. eval_registry imports
    transformers -> torch, and merely importing torch under
    CUDA_VISIBLE_DEVICES=0,..,7 caches the visible-device list. olmes' DP
    workers set os.environ["CUDA_VISIBLE_DEVICES"] = <their gpu> *inside* the
    worker (run_eval.py:375), which is then silently ignored -- so all 8 workers
    land on GPU 0 and die with "CUDA out of memory. Tried to allocate 13.59 GiB"
    listing six 13.91 GiB processes on one card.
    (Verified: without the registry a later env change moves the device
    pci_bus_id 3 -> 156; with it, the device stays pinned to 3.)

    Fix: defer registration until the model is actually built, i.e. hook
    AutoModelForCausalLM/AutoConfig.from_pretrained. By then the worker has
    already set its own CUDA_VISIBLE_DEVICES, so torch caches the right device.
    """
    import os

    registry_path = os.environ.get("RIROPE_EVAL_REGISTRY")
    if not registry_path or not os.path.isfile(registry_path):
        return

    state = {"done": False}

    def _load_registry():
        if state["done"]:
            return
        state["done"] = True  # set first: registration itself imports transformers
        import importlib.util
        import sys

        spec = importlib.util.spec_from_file_location("rirope_eval_registry", registry_path)
        if spec is None or spec.loader is None:
            return
        module = importlib.util.module_from_spec(spec)
        sys.modules["rirope_eval_registry"] = module
        spec.loader.exec_module(module)

    # transformers is a _LazyModule, so hook the first import of either module
    # that owns an Auto* factory we care about (AutoConfig lives in
    # configuration_auto, AutoModelForCausalLM in modeling_auto).
    import importlib.abc
    import importlib.util
    import sys

    _targets = {
        "transformers.models.auto.configuration_auto",
        "transformers.models.auto.modeling_auto",
    }

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in _targets:
                return None
            # Avoid recursion: drop ourselves while resolving the real spec.
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                if self not in sys.meta_path:
                    sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return None
            orig_exec = spec.loader.exec_module

            def exec_module(module, _fullname=fullname):
                orig_exec(module)
                _targets.discard(_fullname)
                if not _targets and self in sys.meta_path:
                    sys.meta_path.remove(self)
                _patch_auto_classes(_load_registry)

            spec.loader.exec_module = exec_module  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _Hook())


def _patch_auto_classes(load_registry):
    """Wrap Auto*.from_pretrained so our model_types register on first real use."""
    import transformers.models.auto.configuration_auto as _ca

    targets = [(_ca, "AutoConfig")]
    try:
        import transformers.models.auto.modeling_auto as _ma

        targets.append((_ma, "AutoModelForCausalLM"))
    except Exception:  # noqa: BLE001 - modeling_auto may not be loaded yet
        pass

    for mod, cls_name in targets:
        cls = getattr(mod, cls_name, None)
        if cls is None or getattr(cls, "_rirope_wrapped", False):
            continue
        orig = cls.from_pretrained.__func__

        def make(orig=orig):
            def from_pretrained(cls_, *args, **kwargs):
                load_registry()
                return orig(cls_, *args, **kwargs)

            return classmethod(from_pretrained)

        cls.from_pretrained = make()
        cls._rirope_wrapped = True


for _fn in (_install_mp_split, _install_gpu_pinning, _install_res_id_fix, _register_rirope_models):
    try:
        _fn()
    except Exception as _exc:  # noqa: BLE001 - never break interpreter startup
        import sys

        print(f"[sitecustomize] {_fn.__name__} failed: {type(_exc).__name__}: {_exc}", file=sys.stderr)

"""Small VeOmni compatibility patches used by the OLMo-3 training entrypoint.

The padding-length monitoring patch is always installed. The z-loss and
SkipStepAdamW behavior remains independently environment-gated.

We patch the *installed* veomni package (``veomni``) from the
outside instead of editing it, so `pixi` env rebuilds don't clobber our changes
and the diff stays in our repo. The production recipe enables z-loss and SkipStep explicitly.

Features:

1. **z-loss** (``Z_LOSS_MULTIPLIER``, official ``1e-5``). veomni's default CE is
   the fused Liger kernel, dispatched through
   ``veomni/ops/kernels/cross_entropy/liger.py::fused_liger_kernel_cross_entropy``.
   Liger's kernel natively supports ``lse_square_scale`` (== the z-loss
   multiplier): it folds ``lse_square_scale * mean(logsumexp^2)`` into the
   returned loss *inside the kernel* (cross_entropy.py:289 ``loss += z_loss``),
   with **no ``[tokens, vocab]`` logits materialization** — our OOM-avoidance
   invariant holds. We replace the whole dispatch function with one that builds
   the Liger loss with ``lse_square_scale=Z, return_z_loss=True``, unpacks the
   ``CrossEntropyOutput``, returns the same ``(loss, logits)`` 2-tuple veomni
   expects (``loss`` already includes z), and *stashes the standalone z-loss
   scalar* into a module accumulator for logging only. The replacement is picked
   up by both dispatch paths (``install_loss_mapping``'s
   ``partial(ForCausalLMLoss, cross_entropy_fn=...)`` and the ``KERNEL_REGISTRY``
   factory) because both do ``from .liger import fused_liger_kernel_cross_entropy``
   at model-build time, which is AFTER this module is imported by the entrypoint.

   The z-loss is surfaced to wandb as ``training/z_loss`` via ``total_loss_dict``
   in the patched ``train_step`` (a logging-only path). It is deliberately NOT
   added to ``postforward``'s loss_dict, whose values are *summed for the backward
   pass* — z is already inside ``loss`` there, so adding it again would
   double-count it into the gradient.

2. **SkipStepAdamW** (``SKIP_STEP_ENABLE``). Official ``SkipStepAdamW`` skips the
   optimizer update when the *current* step's loss OR grad-norm exceeds a rolling
   mean + ``sigma`` * std over a window (default window 128, sigma 6). The
   decision must happen **before** ``optimizer.step()`` using this step's loss +
   grad-norm — veomni's ``on_step_end`` callback fires *after* the step, so using
   it would lag by one step and let the spike through. The only faithful hook is
   ``BaseTrainer.train_step`` itself, which is a plain class method: we rebind it
   to a copy of veomni 0.1.11's body with the skip gate inserted between the
   grad-clip and ``optimizer.step()``. A version assert guards the copy: if
   veomni is upgraded, we fail loudly rather than silently run a stale body.

The patched ``train_step`` is installed if either of the first two features is
on (z-loss needs it for logging; skip-step needs it for the gate). Both mirror
``olmo_core.optim.skip_step_optimizer`` and
``.../OLMo-3-1025-7B-long-context.py``.

3. **Physical packed-length monitoring** (always on). VeOmni's existing
   ``training/avg_effective_len`` deliberately excludes tail padding. We add
   ``training/avg_effective_len_with_pad`` with the same per-sample denominator:
   it equals ``avg_effective_len`` when padding is disabled and equals
   ``pad_to_length / micro_batch_size`` when fixed-length dynamic packing is
   enabled. ``training/avg_pad_len`` records their difference.

4. **Exact integer warmup steps** (``LR_WARMUP_STEPS``). VeOmni 0.1.11 only
   exposes ``lr_warmup_ratio`` and computes ``int(train_steps * ratio)``, which
   can truncate by a step under floating-point approximation. When
   ``LR_WARMUP_STEPS`` is set to a non-negative integer, ``build_lr_scheduler``
   uses that exact integer step count (clamped only if ``train_steps`` is
   smaller than requested warmup) instead of ``lr_warmup_ratio``.
"""

from __future__ import annotations

import os
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional

from veomni.utils import logging

logger = logging.get_logger(__name__)

_VEOMNI_PINNED_VERSION = "0.1.11"


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_warmup_steps(raw: Optional[str]) -> Optional[int]:
    if raw is None or raw.strip() == "":
        return None
    steps = int(raw)
    if steps < 0:
        raise ValueError(f"LR_WARMUP_STEPS must be non-negative, got {steps}")
    return steps


def _install_exact_warmup_steps() -> None:
    """Allow exact integer LR warmup steps via ``LR_WARMUP_STEPS``."""
    import veomni
    import veomni.optim as veomni_optim
    import veomni.optim.lr_scheduler as veomni_lr_scheduler
    import veomni.trainer.base as veomni_base

    assert veomni.__version__ == _VEOMNI_PINNED_VERSION, (
        f"[olmo3_patches] LR warmup patch targets veomni "
        f"{_VEOMNI_PINNED_VERSION}; installed veomni is {veomni.__version__}."
    )

    original = veomni_lr_scheduler.build_lr_scheduler
    if getattr(original, "_rirope_exact_warmup", False):
        return

    def build_lr_scheduler(
        optimizer,
        train_steps: int,
        lr: float = 1e-3,
        lr_decay_style: str = "constant",
        lr_decay_ratio: float = 1.0,
        lr_warmup_ratio: float = 0.0,
        lr_min: float = 1e-7,
        lr_start: float = 0.0,
    ):
        warmup_steps = _parse_warmup_steps(os.getenv("LR_WARMUP_STEPS"))
        if warmup_steps is None:
            return original(
                optimizer=optimizer,
                train_steps=train_steps,
                lr=lr,
                lr_decay_style=lr_decay_style,
                lr_decay_ratio=lr_decay_ratio,
                lr_warmup_ratio=lr_warmup_ratio,
                lr_min=lr_min,
                lr_start=lr_start,
            )

        if hasattr(optimizer, "_is_multi_optimizer") or isinstance(optimizer, dict):
            schedulers = {}
            for key_name in optimizer.key_names:
                schedulers[key_name] = build_lr_scheduler(
                    optimizer=optimizer.optimizers_dict[key_name],
                    train_steps=train_steps,
                    lr=lr,
                    lr_decay_style=lr_decay_style,
                    lr_decay_ratio=lr_decay_ratio,
                    lr_warmup_ratio=lr_warmup_ratio,
                    lr_min=lr_min,
                    lr_start=lr_start,
                )
            return veomni_lr_scheduler.MultiLRScheduler(schedulers)

        effective_warmup = min(warmup_steps, train_steps)
        if effective_warmup != warmup_steps:
            logger.warning_rank0(
                f"[olmo3_patches] Requested LR_WARMUP_STEPS={warmup_steps} exceeds "
                f"train_steps={train_steps}; clamping warmup to {effective_warmup}."
            )
        if lr_warmup_ratio != 0.0:
            logger.warning_rank0(
                f"[olmo3_patches] Ignoring lr_warmup_ratio={lr_warmup_ratio} because "
                f"LR_WARMUP_STEPS={warmup_steps} is set."
            )
        logger.info_rank0(
            f"[olmo3_patches] Using exact integer LR warmup: {effective_warmup} / {train_steps} steps."
        )
        if lr_decay_style == "constant":
            return veomni_lr_scheduler.get_constant_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=effective_warmup,
                lr_start=lr_start,
                init_lr=lr,
            )
        if lr_decay_style == "linear":
            return veomni_lr_scheduler.get_linear_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=effective_warmup,
                num_training_steps=train_steps,
                init_lr=lr,
                lr_start=lr_start,
            )
        if lr_decay_style == "cosine":
            return veomni_lr_scheduler.get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=effective_warmup,
                num_training_steps=train_steps,
                init_lr=lr,
                lr_decay_ratio=lr_decay_ratio,
                min_lr=lr_min,
                lr_start=lr_start,
            )
        raise ValueError(f"Unknown learning rate decay style: {lr_decay_style}.")

    build_lr_scheduler._rirope_exact_warmup = True
    veomni_lr_scheduler.build_lr_scheduler = build_lr_scheduler
    veomni_optim.build_lr_scheduler = build_lr_scheduler
    veomni_base.build_lr_scheduler = build_lr_scheduler


def _avg_effective_len_with_pad(args, avg_effective_len: float) -> float:
    """Return physical packed length in the same units as avg_effective_len.

    VeOmni normalizes ``train.pad_to_length=True`` during argument validation to
    ``micro_batch_size * max_seq_len``: the physical length of the one packed row
    produced per rank/micro-step. Dividing by ``micro_batch_size`` preserves the
    existing metric's per-global-batch-sample convention. The bool branch makes
    this helper robust if it is called before that normalization.
    """
    pad_to_length = args.train.pad_to_length
    if not pad_to_length:
        return float(avg_effective_len)
    if isinstance(pad_to_length, bool):
        return float(args.data.max_seq_len)

    micro_batch_size = int(args.train.micro_batch_size)
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    return float(pad_to_length) / micro_batch_size


def _install_padded_length_metric() -> None:
    """Add the physical packed-length metric before W&B logs each train step."""
    import veomni
    from veomni.trainer.callbacks.trace_callback import EnvironMeterCallback

    assert veomni.__version__ == _VEOMNI_PINNED_VERSION, (
        f"[olmo3_patches] EnvironMeterCallback patch targets veomni "
        f"{_VEOMNI_PINNED_VERSION}; installed veomni is {veomni.__version__}."
    )

    original = EnvironMeterCallback.on_step_end
    if getattr(original, "_rirope_padded_length_metric", False):
        return

    def on_step_end(self, state, *args, **kwargs):
        original(self, state, *args, **kwargs)
        metrics = self.trainer.step_env_metrics
        metrics["training/avg_effective_len_with_pad"] = (
            _avg_effective_len_with_pad(
                self.trainer.args,
                metrics["training/avg_effective_len"],
            )
        )
        metrics["training/avg_pad_len"] = max(
            metrics["training/avg_effective_len_with_pad"]
            - metrics["training/avg_effective_len"],
            0.0,
        )

    on_step_end._rirope_padded_length_metric = True
    EnvironMeterCallback.on_step_end = on_step_end


def _dist_is_initialized() -> bool:
    import torch.distributed as dist
    return dist.is_available() and dist.is_initialized()


# ── Patch 1: z-loss via Liger lse_square_scale (+ logging accumulator) ─────────

# Per-train_step accumulator for the standalone z-loss scalar (logging only).
# The patched train_step resets it before the micro-batch loop; the CE wrapper
# adds each micro-batch's z-loss; train_step logs the mean over micro-steps.
_ZLOSS_ACC: Dict[str, float] = {"sum": 0.0, "count": 0}
_ZLOSS_ENABLED = False


def _install_zloss() -> None:
    global _ZLOSS_ENABLED
    z = _env_float("Z_LOSS_MULTIPLIER", 0.0)
    if z <= 0.0:
        return
    _ZLOSS_ENABLED = True

    import veomni.ops.kernels.cross_entropy.liger as _lig
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    # Build the Liger loss with z-loss enabled AND returned separately for
    # logging. reduction="mean" matches veomni's original binding.
    _zloss_module = LigerFusedLinearCrossEntropyLoss(
        reduction="mean",
        lse_square_scale=z,
        return_z_loss=True,
    )

    def fused_liger_kernel_cross_entropy(
        logits=None,
        labels=None,
        vocab_size=None,
        num_items_in_batch=None,
        ignore_index: int = -100,
        shift_labels=None,
        **kwargs,
    ):
        # Mirror the original wrapper (veomni liger.py): the fused kernel folds
        # the lm_head projection in, so it needs hidden_states + weights and
        # never materializes the [tokens, vocab] logits.
        hidden_states = kwargs.pop("hidden_states", None)
        weights = kwargs.pop("weights", None)
        if hidden_states is None or weights is None:
            raise RuntimeError(
                "fused_liger_kernel_cross_entropy (olmo3_patches z-loss variant) requires "
                f"`hidden_states` and `weights` (got hidden_states="
                f"{'set' if hidden_states is not None else 'None'}, "
                f"weights={'set' if weights is not None else 'None'}). The model forward "
                "must pass hidden_states=/weights= to self.loss_function, or set "
                "cross_entropy_loss_implementation='eager'."
            )
        out = _zloss_module(weights, hidden_states, labels)
        # return_z_loss=True → CrossEntropyOutput(loss, z_loss, ...). `out.loss`
        # already includes the z term (kernel: loss += z_loss); z_loss is a
        # separate scalar for logging only.
        if out.z_loss is not None:
            _ZLOSS_ACC["sum"] += float(out.z_loss.detach())
            _ZLOSS_ACC["count"] += 1
        return out.loss, logits

    _lig.fused_liger_kernel_cross_entropy = fused_liger_kernel_cross_entropy
    logger.info_rank0(
        f"[olmo3_patches] z-loss enabled: lse_square_scale={z} "
        f"(logged to wandb as training/z_loss)"
    )


# ── Patch 2: SkipStepAdamW-equivalent skip gate ───────────────────────────────


class _SkipStepGate:
    """Rolling-window skip decision equivalent to olmo-core's
    ``SkipStepOptimizer.get_step_factor``.

    Keeps the last ``window + 1`` (loss, grad_norm) floats. On each step:
    record the current values, then — if enough history exists — skip when the
    current loss OR grad-norm is more than ``sigma`` standard deviations above
    the mean of the *previous* ``window`` values. Uses plain Python floats
    (grad_norm is already ``.item()``-ed by veomni_clip_grad_norm), so there is
    no host-device sync or DTensor concern.
    """

    def __init__(self, window: int, sigma: float) -> None:
        self.window = window
        self.sigma = sigma
        # maxlen window+1 so std_mean over [:-1] uses exactly `window` history.
        self._losses: Deque[float] = deque(maxlen=window + 1)
        self._grad_norms: Deque[float] = deque(maxlen=window + 1)
        self.total_skipped = 0

    @staticmethod
    def _std_mean(values) -> tuple[float, float]:
        n = len(values)
        mean = sum(values) / n
        # torch.std_mean defaults to unbiased (ddof=1); match it so the
        # threshold is identical to olmo-core.
        if n < 2:
            return 0.0, mean
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        return var ** 0.5, mean

    def update_and_should_skip(self, loss: float, grad_norm: float) -> bool:
        self._losses.append(loss)
        self._grad_norms.append(grad_norm)

        # olmo-core: needs at least max(2, window//2) history before it will
        # ever skip; before that always take the step.
        if len(self._losses) < max(2, self.window // 2):
            return False

        prev_losses = list(self._losses)[:-1]
        prev_grads = list(self._grad_norms)[:-1]
        loss_std, loss_mean = self._std_mean(prev_losses)
        grad_std, grad_mean = self._std_mean(prev_grads)

        loss_ok = (loss - loss_mean) <= self.sigma * loss_std
        grad_ok = (grad_norm - grad_mean) <= self.sigma * grad_std
        skip = not (loss_ok and grad_ok)
        if skip:
            self.total_skipped += 1
        return skip


_skip_gate: Optional[_SkipStepGate] = None
_SKIP_ENABLED = False


def _install_train_step_patch() -> None:
    """Rebind TextTrainer.train_step if z-loss logging or skip-step is enabled.

    IMPORTANT: the target is ``TextTrainer.train_step``, NOT
    ``BaseTrainer.train_step``. ``TextTrainer`` is not a subclass of
    ``BaseTrainer`` — it holds a BaseTrainer instance in ``self.base`` and
    defines its OWN ``train_step`` (text_trainer.py:103) which ``train()`` calls
    directly. Patching BaseTrainer.train_step is dead code for this entrypoint.
    Note the body uses ``self.base.*`` for all trainer state, and (unlike
    BaseTrainer's version) does NOT call ``_configure_hsdp_allreduce``.
    """
    global _skip_gate, _SKIP_ENABLED

    _SKIP_ENABLED = _env_flag("SKIP_STEP_ENABLE", False)
    if not (_SKIP_ENABLED or _ZLOSS_ENABLED):
        return

    import veomni

    assert veomni.__version__ == _VEOMNI_PINNED_VERSION, (
        f"[olmo3_patches] train_step patch rebinds a copy of veomni "
        f"{_VEOMNI_PINNED_VERSION}'s TextTrainer.train_step; installed veomni is "
        f"{veomni.__version__}. Re-verify trainer/text_trainer.py:train_step "
        f"against the copy in this file before bumping _VEOMNI_PINNED_VERSION."
    )

    from veomni.distributed.clip_grad_norm import veomni_clip_grad_norm
    from veomni.trainer.text_trainer import TextTrainer
    from veomni.utils.device import synchronize
    from veomni.utils.dist_utils import all_reduce
    from veomni.utils.loss_utils import count_loss_token

    if _SKIP_ENABLED:
        window = _env_int("SKIP_STEP_WINDOW", 128)
        sigma = _env_float("SKIP_STEP_SIGMA", 6.0)
        _skip_gate = _SkipStepGate(window=window, sigma=sigma)

    def train_step(self, data_iterator: Any) -> Dict[str, float]:
        # NOTE: verbatim copy of veomni 0.1.11 TextTrainer.train_step
        # (trainer/text_trainer.py:103-144) with the SkipStep gate + z-loss
        # logging inserted. All state is on self.base. Guarded by the version
        # assert above.
        args = self.base.args
        self.base.state.global_step += 1

        micro_batches = next(data_iterator)

        self.on_step_begin(micro_batches=micro_batches)

        synchronize()

        total_loss = 0.0
        total_loss_dict = defaultdict(int)

        # Reset the z-loss accumulator for this step (CE wrapper fills it during
        # the micro-batch forwards below).
        _ZLOSS_ACC["sum"] = 0.0
        _ZLOSS_ACC["count"] = 0

        self.base.micro_batches_token_len = count_loss_token(micro_batches)
        num_micro_steps = len(micro_batches)
        for micro_step, micro_batch in enumerate(micro_batches):
            self.base.model_reshard(micro_step, num_micro_steps)
            self.base.micro_batch_token_len = count_loss_token(micro_batch)
            loss, loss_dict = self.base.forward_backward_step(micro_batch)

            total_loss += loss.item()
            for k, v in loss_dict.items():
                total_loss_dict[k] += v.item()

        # Gradient clipping
        grad_norm = veomni_clip_grad_norm(self.base.model, args.train.optimizer.max_grad_norm)
        if _SKIP_ENABLED:
            # SkipStep gate: decide with THIS step's loss + grad_norm, before
            # step(). CRITICAL: the decision MUST be identical on every rank,
            # else some ranks step() while others don't and the sharded params /
            # optimizer state diverge. grad_norm is already a global scalar, but
            # total_loss is a per-rank local value (mean_global_loss scales each
            # rank's loss by its own token share and does NOT all_reduce it), so
            # we all_reduce("sum") it to get the same global loss on all ranks.
            global_loss = all_reduce(total_loss, op="sum") if _dist_is_initialized() else total_loss
            skip = _skip_gate.update_and_should_skip(global_loss, grad_norm)
            if not skip:
                self.base.optimizer.step()
            else:
                logger.warning_rank0(
                    f"[olmo3_patches] SkipStep: skipping optimizer.step() at "
                    f"global_step={self.base.state.global_step} "
                    f"(loss={global_loss:.4f}, grad_norm={grad_norm:.4f}; "
                    f"total_skipped={_skip_gate.total_skipped})"
                )
            # LR schedule + step counter advance regardless (matches olmo-core:
            # a skipped step still consumes its schedule slot). zero_grad always
            # runs so the spike gradients don't leak into the next step.
            self.base.lr_scheduler.step()
            self.base.optimizer.zero_grad()
            total_loss_dict["steps_skipped"] = float(_skip_gate.total_skipped)
        else:
            # Unpatched behavior.
            self.base.optimizer.step()
            self.base.lr_scheduler.step()
            self.base.optimizer.zero_grad()

        # z-loss logging (mean over this step's micro-batches). Logged here, NOT
        # in postforward's loss_dict (which is summed for backward) — z is
        # already folded into the CE loss inside the kernel.
        if _ZLOSS_ENABLED and _ZLOSS_ACC["count"] > 0:
            total_loss_dict["z_loss"] = _ZLOSS_ACC["sum"] / _ZLOSS_ACC["count"]

        self.on_step_end(loss=total_loss, loss_dict=total_loss_dict, grad_norm=grad_norm)
        stop_after_steps = _env_int(
            "SMOKE_STOP_AFTER_STEPS",
            0,
        )
        if (
            stop_after_steps > 0
            and self.base.state.global_step >= stop_after_steps
        ):
            logger.info_rank0(
                "[smoke] reached requested stop step "
                f"{stop_after_steps}; ending the smoke without changing the "
                "configured LR horizon."
            )
            raise StopIteration

    TextTrainer.train_step = train_step
    msg = ["[olmo3_patches] TextTrainer.train_step patched:"]
    if _SKIP_ENABLED:
        msg.append(f"SkipStep(window={_skip_gate.window}, sigma={_skip_gate.sigma})")
    if _ZLOSS_ENABLED:
        msg.append("z_loss logging")
    logger.info_rank0(" ".join(msg))


# ── Apply on import ────────────────────────────────────────────────────────────

_install_padded_length_metric()
_install_exact_warmup_steps()
_install_zloss()
_install_train_step_patch()

# Repository Architecture

This document describes the repository layout, module responsibilities, and end-to-end data flow for training, inference, and evaluation. For setup and usage commands, see [README.md](../README.md).

## 1. Directory Layout

```text
RiRoPE/
├── README.md                       # Setup, training, inference, and evaluation guide
├── THIRD_PARTY_NOTICES.md          # Bundled third-party attribution and licenses
├── pyproject.toml                  # Package metadata, dependencies, and Pixi tasks
├── pixi.lock                       # Pinned environment lockfile (linux-64)
├── assets/
│   └── teaser.png                  # Paper overview and RULER extrapolation figure
├── docs/
│   └── architecture.md             # This document
├── configs/
│   ├── stage2.yaml                 # Stage-2 (8K) VeOmni training recipe
│   ├── stage3.yaml                 # Stage-3 (64K) VeOmni training recipe
│   ├── stage2/                     # Six Stage-2 model configs (full, rope, hope, nope, rirope, index_nope)
│   ├── stage3/                     # Six Stage-3 model configs
│   ├── tiny.json                   # Tiny model config for smoke tests
│   └── evaluation.json             # Benchmark aliases and supported context lengths
├── focus/                          # Fused SM90 CuTe/Triton sparse-attention kernels
│   ├── functional/msa.py           # Sparse block selection, LogGate, and attention wiring
│   ├── protocol/                   # Selection and varlen tensor contracts
│   └── kernels/                    # Triton block indexer, sparse indexing, SM90 fwd/bwd attention
├── model/
│   ├── olmo3_dual_rope/            # Dense OLMo-3 baseline with per-layer-type RoPE / YaRN
│   └── olmo3_msa_loggate/          # Sparse OLMo-3 variants (RiRoPE, RoPE/YaRN, HoPE, NoPE, index-NoPE)
│       ├── configuration.py
│       ├── modeling.py
│       ├── modeling_utils.py
│       ├── msa_attention.py
│       ├── rotary_embedding.py
│       ├── packing.py
│       └── PACKING_LICENSE
├── train/
│   ├── launch.py                   # Validates stage/variant inputs and builds torchrun commands
│   ├── pretrain.py                 # VeOmni TextTrainer entrypoint and HF checkpoint export
│   ├── olmo3_patches.py            # z-loss, SkipStep, exact warmup steps, logging metrics, and smoke stop
│   └── checkpoint_compat.py        # DCP optimizer-group recovery and SkipStep state persistence
├── evaluation/
│   ├── run.py                      # Suite/task selection, asset validation, and OLMES launch
│   ├── device_map.py               # Explicit layer placement for multi-GPU inference
│   ├── registry.py                 # Registers custom model types in worker processes
│   └── bootstrap/sitecustomize.py  # Subprocess registration, GPU pinning, and mp spawn/fork split
├── scripts/
│   ├── setup.sh / activate.sh      # Environment installation and default FlashAttention build flags
│   ├── check_environment.py        # Dependency, import-origin, SM90 GPU, and OLMES checks
│   ├── train.sh / eval.sh / test.sh # Pixi task entrypoints
│   ├── convert_checkpoint.py       # Dense Stage-1 -> sparse mean-initialized checkpoint
│   ├── convert_dcp_to_hf.py        # Offline VeOmni DCP -> Hugging Face safetensors export
│   ├── export_utils.py             # Normalizes exported inference configs (use_cache=True)
│   ├── switch_to_rirope.py         # Copies an index-NoPE checkpoint and switches PE to RiRoPE
│   └── make_smoke_fixture.py       # Generates a tiny model, tokenizer, and synthetic Parquet data
├── tests/                          # 11 pytest suites covering models, kernels, training, and evaluation
└── third_party/
    └── olmes/                      # Frozen OLMES harness and required HELMET components
```

## 2. Design Overview

| Area | Design Choice | Notes |
|---|---|---|
| Unified environment | Single Pixi `default` environment (`pyproject.toml` + `pixi.lock`) | Training and evaluation share one Python/PyTorch/Transformers/kernel stack without cross-environment shims. |
| Model / trainer separation | `import model` registers HF model classes; `model.register_training_models()` hooks VeOmni | Standalone HF inference works without importing or initializing training code. |
| Recipe / architecture split | `configs/stage{2,3}.yaml` define optimization; `configs/stage{2,3}/*.json` define model PE | `train/launch.py` combines both with CLI paths, sequence lengths, and batch settings. |
| Shared sparse implementation | All five sparse variants use `olmo3_msa_loggate` | Controlled via `msa_rope_mode` (`rirope`, `vanilla_rope`, `yarn`, `hope`, `nope`) and `msa_index_rope`. |
| Frozen evaluation harness | `third_party/olmes` installed as local editable package `rirope-olmes` | Task definitions (`paper_tasks.json`, `paper_suites.json`) and metric fixes remain pinned to the paper setup. |
| Stage handoff vs. resume | DCP + `skipstep.json` for same-stage resume; HF export for Stage-3 handoff and inference | Stage-3 starts from Stage-2 HF weights with fresh optimizer/scheduler state. Exported configs set `use_cache=True`, while training explicitly disables caching. |

## 3. End-to-End Pipeline

```mermaid
flowchart TD
    D["Dense Stage-1 HF Checkpoint"] --> C["scripts/convert_checkpoint.py (mean-init)"]
    C --> T2["Stage-2 Training (train/launch.py -> train/pretrain.py)"]
    D --> F["Dense Baseline (--variant full)"]
    F --> T2
    DATA["Parquet Shards + Tokenizer"] --> T2
    DATA --> T3["Stage-3 Training (from matching Stage-2 HF ckpt)"]
    T2 --> HF2["Stage-2 HF Checkpoint"]
    HF2 --> T3
    T2 --> DCP["DCP + skipstep.json (same-stage resume)"]
    T3 --> DCP
    DCP --> CONVERT["scripts/convert_dcp_to_hf.py"]
    CONVERT --> E
    T3 --> HF3["Stage-3 HF Checkpoint"]
    HF2 --> E["Evaluation (evaluation/run.py -> OLMES)"]
    HF3 --> E
    ASSETS["Eval Data + Judge / NLI Assets"] --> E
    E --> RESULT["metrics-all.jsonl, predictions, release_run.json"]
    HF3 --> INFER["Standalone HF generate()"]
    T2 -.uses.-> M["model/ (HF modeling)"]
    T3 -.uses.-> M
    E -.uses.-> M
    INFER -.uses.-> M
    M -->|sparse attention| K["focus/ (SM90 kernels)"]
```

### Training Path

`pixi run train` invokes `scripts/train.sh` -> `train/launch.py` -> `torchrun -m train.pretrain`. Before launching, `train/launch.py` validates checkpoint types, prevents Stage-3 from starting from a mismatched positional variant, and ensures Stage-3 writes to a fresh output directory. `train/olmo3_patches.py` injects z-loss, SkipStep, exact integer warmup steps (`--warmup-steps`, defaulting to 200), and optional `--stop-after` smoke termination; `train/checkpoint_compat.py` handles DCP parameter-group alignment and `skipstep.json` persistence. Sequence parallelism is not implemented and is rejected at launch.

### Evaluation Path

`pixi run eval` invokes `scripts/eval.sh` -> `evaluation/run.py` -> `oe_eval.launch` / `oe_eval.run_eval`. Before running generation, `evaluation/run.py` checks required local paths for selected HELMET categories (`--nli-model`, `--length-tokenizer`, `--judge-model`). Worker subprocesses load `evaluation/bootstrap/sitecustomize.py` via `PYTHONPATH` to register custom model classes, enforce `spawn` for CUDA model workers while keeping `fork` for local code-execution sandboxes, pin per-worker `CUDA_VISIBLE_DEVICES`, and ensure unique DP result IDs.

Data parallelism (`--workers`) splits samples across independent model replicas, while model sharding (`--gpus-per-model`, supporting 1, 2, 4, or 8 GPUs) distributes layers of a single model via `evaluation/device_map.py`. Visible GPU count must equal `workers * gpus_per_model`. Sparse inference operates at batch size 1 without padding.

## 4. Test Suite Map

| Test File | Coverage |
|---|---|
| `tests/test_olmo3_msa_loggate.py` | Sparse architecture, grouped indexer, PE routing, forward/backward gradients, packed-document isolation, native HF loss |
| `tests/test_olmo3_msa_loggate_decode.py` | KV cache behavior, block-boundary decode, chunked prefill, hidden-row pruning, unsupported-input checks |
| `tests/test_olmo3_dual_rope_chunk_prefill.py` | Dense chunked prefill, cache layout, decode/generate consistency, trigger thresholds |
| `tests/test_dual_rope_hf.py` | Dense native vs. fused loss, gradients, RoPE buffer precision, BF16 reload |
| `tests/test_olmo_device_map.py` | Multi-GPU layer placement and 2-GPU vs. 1-GPU generation parity |
| `tests/test_convert_olmo3_to_msa_loggate.py` | Grouped Q/K mean-init formulas, norm initialization, and geometry checks |
| `tests/test_checkpoint_resume.py` | AdamW empty-group recovery parity and SkipStep rolling-window restoration |
| `tests/test_inference_switch.py` | Stage-2/3 `index_nope` -> RiRoPE switching with unchanged weights |
| `tests/test_evaluation.py` | Frozen task/few-shot registration, answer parsing, judge inputs, local code execution, asset validation, offline/online flags |
| `tests/test_olmes_generation_cache_lifetime.py` | Generation KV-cache reference cleanup between batches |
| `tests/test_release_recipes.py` | Stage-2/3 recipe invariants, Stage-3 lineage checks, HELMET aggregation suites, environment layout |

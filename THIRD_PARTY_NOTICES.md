# Third-Party Notices

This repository includes third-party source code and depends on external open-source packages, each retaining its original copyright notices and license terms.

## Bundled Third-Party Code

- **`third_party/olmes/`** — Derived from [AllenAI OLMES](https://github.com/allenai/olmes) at commit `5a51f502d463b8cdc4a2dcad7d7096c41ff1197e`, licensed under the Apache License 2.0 (see `third_party/olmes/LICENSE`). This frozen copy is trimmed to the paper's benchmark suites, adds custom Hugging Face model and local-data adapters, and includes evaluation parsing, long-context task, and subprocess fixes.
- **`third_party/olmes/oe_eval/dependencies/HELMET/`** — [HELMET](https://github.com/princeton-nlp/HELMET) code and prompts bundled with OLMES, licensed under its original license (see `third_party/olmes/oe_eval/dependencies/HELMET/LICENSE`).
- **`model/olmo3_msa_loggate/packing.py`** — Sequence-packing position ID helpers adapted from [VeOmni](https://github.com/ByteDance-Seed/VeOmni) 0.1.11, licensed under the Apache License 2.0 (header preserved in the file; full text in `model/olmo3_msa_loggate/PACKING_LICENSE`).

## Installed Dependencies

Runtime and kernel dependencies installed via Pixi (including PyTorch, Transformers, VeOmni, FlashAttention, Triton, CUTLASS DSL, Quack, lm-eval, and Datasets) remain governed by their respective upstream licenses and are not redistributed in binary form by this repository.

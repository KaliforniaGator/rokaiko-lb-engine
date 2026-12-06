<p align="center">
  <img src="docs/assets/roki.svg" alt="Roki, the Rokaiko mascot" width="160">
</p>

<h1 align="center">Rokaiko LB Engine</h1>

A native inference engine for **LittleBit** models on Apple Silicon. LittleBit ([arXiv:2506.13771](https://arxiv.org/abs/2506.13771), NeurIPS 2025) quantizes each linear layer to about 0.55 bits per weight by factorizing it into two ±1 sign matrices and a few scale vectors. This engine runs those models directly, with no dense weights rebuilt:

- **Metal backend.** Lookup-table decode kernels, tiled `simdgroup_matrix` prefill, and Metal 4 tensor-unit prefill on M5-class GPUs. Weights are memory-mapped and read zero-copy.
- **CPU reference backend.** NEON and Accelerate, checked against an independent float64 NumPy oracle. It is the correctness reference for the Metal backend.
- **A documented file format.** A LittleBit model is one self-contained GGUF v3 file (architecture `littlebit`) that carries its tokenizer and chat template, with optional Q8_0/Q6_K/Q4_K embeddings and lm_head. See [docs/LITTLEBIT-GGUF.md](docs/LITTLEBIT-GGUF.md).

It is the LittleBit engine of Rokaiko, published on its own.

## Results (Qwen3-8B LittleBit checkpoint, Apple M5)

| Package | File | WikiText-2 ppl | Decode | Prefill (582 tokens) |
| --- | --- | --- | --- | --- |
| BF16 embeddings / lm_head | 2.97 GB | 24.48 (model card: 24.48) | 58 tok/s | 581 tok/s |
| **Q4_K embeddings / Q6_K lm_head** (default) | **1.35 GB** | 24.55 | **85 tok/s** | 583 tok/s |
| *llama.cpp, Qwen3-8B Q4_K_M, for comparison* | *5.0 GB* | *—* | *25.5 tok/s* | *526 tok/s* |

The perplexity matches the model card to four significant figures, which checks the whole forward pass from outside. Note that this test checkpoint is an early community model: it is useful for verifying the engine, not for real work. Only the M5 has been measured; M1–M4 use the float32 prefill path and are untested. Full results, kernel design and limits: [docs/LITTLEBIT.md](docs/LITTLEBIT.md).

## Requirements

- macOS 13 or later on Apple Silicon (arm64)
- CMake 3.24+ and Xcode command line tools (C++17)
- Python 3 with NumPy, only for the scripts in `scripts/`

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

This fetches nlohmann/json and the pinned llama.cpp release (v1.1.0). llama.cpp is used only by the tools, for tokenization and the chat template (`rokaiko-lb-run`) and ggml's quantizers (`rokaiko-lb-convert`); none of its compute runs in the engine. Options:

- `-DLB_LLAMA_DIR=/path/to/llama.cpp` uses an existing checkout instead of fetching one.
- `-DLB_BUILD_TOOLS=OFF` builds only the engine library (`lb-engine`) and its tests, with no llama.cpp at all.

## Use

Convert a Hugging Face LittleBit checkpoint (a directory with `model.safetensors`, `config.json`, `tokenizer.json` and `tokenizer_config.json`) to a LittleBit GGUF:

```bash
build/rokaiko-lb-convert path/to/checkpoint model.gguf
```

The default package is Q4_K embeddings with a Q6_K lm_head; pass `--embd-type bf16 --output-type bf16` to keep the original tensors. The converter re-reads the output and verifies every tensor.

Run it:

```bash
build/rokaiko-lb-run --model model.gguf --chat "Write a Python function that sums a list." --greedy 64
```

`--backend cpu` selects the reference engine, `--ppl file.txt` measures perplexity, and `--bench N` prints timing as JSON. The usage notes at the top of [tools/lb_run.cpp](tools/lb_run.cpp) list every flag. To embed the engine, link `lb-engine` and see `src/lb_model.hpp` and `src/lb_metal.hpp`.

Environment overrides: `ROKAIKO_LB_PREFILL=simdgroup|tensor` picks the prefill kernels, and `ROKAIKO_LB_DECODE=signmask` picks the alternate decode kernels.

## Verifying against the reference

The scripts in `scripts/` are independent of the C++ code:

- `test_lbfmt.py` checks the bit format offline (run by ctest).
- `inspect_checkpoint.py` and `validate_layer.py` check a real checkpoint's layout and one layer's math.
- `ref_forward.py` is the float64 full-model oracle. Given a `rokaiko-lb-run --dump` file, it compares every position, and `--save` writes a golden fixture for `check_golden.py`.

## Models and licenses

The engine is Apache 2.0. **Models are licensed separately.** The checkpoint used in development, `LittleBitLLM/littlebit-qwen3-8b-0.55bpw`, is CC BY-NC 4.0 (non-commercial), and no model weights are included here. Check each model's license before you use or redistribute it.

## License and attribution

Licensed under the [Apache License, Version 2.0](LICENSE).

If you redistribute this engine or a work based on it, in source or binary form, you must include the [NOTICE](NOTICE) file (or its attribution text), keep the copyright and license headers in the source files, and state the files you changed. Shipping it inside an app counts: put the NOTICE text in your documentation or your credits screen.

The Roki mascot artwork (`docs/assets/roki.svg`) and the Rokaiko name are not covered by the Apache license: all rights reserved. You may show the unmodified artwork when referring to this project, but not use it as a logo or branding for your own work.

Suggested credit line: *"Uses the Rokaiko LB Engine (https://github.com/KaliforniaGator/rokaiko-lb-engine), licensed under Apache 2.0."*

<p align="center">
  <img src="docs/assets/roki.svg" alt="Roki, the Rokaiko mascot" width="160">
</p>

<h1 align="center">Rokaiko LB Engine</h1>

A native inference engine for **LittleBit** models on Apple Silicon. LittleBit ([arXiv:2506.13771](https://arxiv.org/abs/2506.13771), NeurIPS 2025) quantizes each linear layer to about 0.55 bits per weight by factorizing it into two ±1 sign matrices and a few scale vectors. This engine runs those models directly, with no dense weights rebuilt:

- **Metal backend.** Lookup-table decode kernels, tiled `simdgroup_matrix` prefill, and Metal 4 tensor-unit prefill on M5-class GPUs. Weights are memory-mapped and read zero-copy.
- **CPU reference backend.** NEON and Accelerate, checked against an independent float64 NumPy oracle. It is the correctness reference for the Metal backend.
- **A documented file format.** A LittleBit model is one self-contained GGUF v3 file (architecture `littlebit`) that carries its tokenizer and chat template, with optional Q8_0/Q6_K/Q4_K embeddings and lm_head. See [docs/LITTLEBIT-GGUF.md](docs/LITTLEBIT-GGUF.md).

It is the LittleBit engine of Rokaiko, published on its own.

## What it can and can't do today

**It runs:**

- **LittleBit GGUF files**: GGUF v3 files whose `general.architecture` metadata key is `littlebit`. There is no special header; it is the same standard key every GGUF file has (ordinary files say `llama`, `qwen3` and so on). The engine reads that key and refuses any other value with "not a LittleBit model".
- **Original Hugging Face LittleBit checkpoints**: a single `model.safetensors` file with `config.json` next to it, in the layout described in [docs/LITTLEBIT.md](docs/LITTLEBIT.md). `rokaiko-lb-convert` turns these into a LittleBit GGUF.
- **One base architecture: dense Qwen3** (`littlebit.base_architecture` = `qwen3`), with untied embeddings and the residual LittleBit path. Any model size with that architecture should load; the 8B model is the one tested.
- **Greedy generation, perplexity and benchmarking** through `rokaiko-lb-run`, using the model's own chat template via llama.cpp's built-in formatter.

**It doesn't run:**

- **Ordinary GGUF models**, such as a Llama or Qwen `Q4_K_M` download. Those store normal quantized weight blocks, and the engine only has kernels for LittleBit's packed sign matrices. (Format version 2 does use Q4_K/Q6_K/Q8_0 blocks, but only for the embeddings and the output layer.) Use [llama.cpp](https://github.com/ggml-org/llama.cpp) for those files. The reverse holds too: llama.cpp refuses LittleBit files with "unknown model architecture", on purpose, so it can't misread them.
- **Other architectures**: Llama, Mistral, Gemma, Qwen3.5 (linear attention), mixture-of-experts models, or tied-embedding models.
- **Sharded safetensors checkpoints** (`model-00001-of-0000N.safetensors`). Merge them into one file first.
- **Non-Apple hardware.** It needs macOS on Apple Silicon (Metal and Accelerate).
- **Training.** The engine runs LittleBit models; it doesn't create them, and this repository has no training tools.

**Not yet built:** sampling in `rokaiko-lb-run` other than greedy (the engine returns logits, so a host app can apply any sampler, as Rokaiko does with llama.cpp's), a server or library API beyond the C++ classes, a half-precision KV cache, and measurements on M1–M4.

**Telling files apart in your own app:** call `rokaiko::lb::gguf_architecture()` from `src/lb_gguf.hpp`. It reads only the metadata keys, so it works on any GGUF. Send `littlebit` files to this engine and everything else to llama.cpp. This is how Rokaiko supports both kinds.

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

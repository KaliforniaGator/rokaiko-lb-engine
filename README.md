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
- **Three dense base architectures** (format version 3, [docs/LITTLEBIT-GGUF.md](docs/LITTLEBIT-GGUF.md)), always with the residual LittleBit path:
  - `qwen3`: Qwen3 dense;
  - `llama`: Llama 3.x with its RoPE scaling, SmolLM2;
  - `qwen2`: Qwen2/2.5, with q/k/v biases.

  Embeddings may be tied or untied. Metal handles head sizes 64 and 128 and hidden sizes that are multiples of 64. Qwen3 is tested on a trained 8B checkpoint. The other families are tested against the float64 reference on synthetic weights (`scripts/test-families.sh`), including the shapes of Qwen2.5-0.5B, SmolLM2-360M and Qwen3-0.6B, until trained checkpoints of them are public.
- **LittleBit-2 models** (arXiv:2603.00042). LittleBit-2 changes only how training starts, not the computation, so its models run as they are. FP16 and FP32 scale vectors are accepted.
- **Greedy generation, perplexity and benchmarking** through `rokaiko-lb-run`, using the model's own chat template via llama.cpp's built-in formatter.

**It doesn't run:**

- **Ordinary GGUF models**, such as a Llama or Qwen `Q4_K_M` download. Those store normal quantized weight blocks, and the engine only has kernels for LittleBit's packed sign matrices. (Format version 2 does use Q4_K/Q6_K/Q8_0 blocks, but only for the embeddings and the output layer.) Use [llama.cpp](https://github.com/ggml-org/llama.cpp) for those files. The reverse holds too: llama.cpp refuses LittleBit files with "unknown model architecture", on purpose, so it can't misread them.
- **Other architectures**: Mistral with sliding-window attention, Gemma, Qwen3.5 (linear attention), mixture-of-experts models, Llama with attention biases. Head sizes other than 64 and 128 run on the CPU backend only.
- **Sharded safetensors checkpoints** (`model-00001-of-0000N.safetensors`). Merge them into one file first.
- **Fast inference on GPUs other than Apple's, yet.** The Vulkan backend (`-DLB_VULKAN=ON`, see [Vulkan](#vulkan-backend)) runs on Windows and Linux GPUs and is checked for correctness, but its kernels are not tuned and have not been timed on a Windows or Linux GPU. There is no CUDA backend.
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

- macOS 13 or later on Apple Silicon (arm64) for the Metal backend; or Linux, Windows 10/11 or an Intel Mac on x86-64 or arm64 for the CPU backend
- CMake 3.24+ and a C++17 compiler (Xcode command line tools on macOS, GCC 9+ or Clang 10+ on Linux, Visual Studio 2022 or later on Windows with clang-cl, or MSVC on x86-64)
- Python 3 with NumPy for the reference checks
- Python 3 with NumPy, only for the scripts in `scripts/`

## Download

Ready-made builds of `rokaiko-lb-run` and `rokaiko-lb-convert` are on the [Releases page](https://github.com/KaliforniaGator/rokaiko-lb-engine/releases) once a version is published: macOS (Apple Silicon), Linux and Windows (x86-64 and arm64). Each tool is one self-contained file with nothing else to install. The x86-64 builds need AVX2 and FMA; the Linux builds need glibc 2.35 or later.

To make a release, set `VERSION` in `CMakeLists.txt`, update [packaging/RELEASE-NOTES.md](packaging/RELEASE-NOTES.md), and push a matching tag (`v0.1.0`). [release.yml](.github/workflows/release.yml) builds the packages, tests each one on a fresh machine and attaches them to a draft release for you to publish.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

This fetches nlohmann/json and the pinned llama.cpp release (v1.1.0). llama.cpp is used only by the tools, for tokenization and the chat template (`rokaiko-lb-run`) and ggml's quantizers (`rokaiko-lb-convert`); none of its compute runs in the engine. Options:

- `-DLB_LLAMA_DIR=/path/to/llama.cpp` uses an existing checkout instead of fetching one.
- `-DLB_BUILD_TOOLS=OFF` builds only the engine library (`lb-engine`) and its tests, with no llama.cpp at all.
- `-DLB_METAL=OFF` leaves out the Metal backend on macOS.
- `-DLB_BLAS=accelerate|openblas|builtin` picks the dense matrix multiply used by the CPU backend's prefill: Accelerate is the macOS default; the built-in kernel is the Linux default and needs nothing; `openblas` uses OpenBLAS (`libopenblas-dev`) and is faster for long prompts.
- `-DLB_STATIC_RUNTIME=ON` links the C++ runtime into the tools on Linux and Windows, as the release downloads do.
- `-DLB_X86_AVX2=OFF` gives x86-64 CPUs without AVX2 and FMA (before 2013) the scalar kernels. arm64 always uses NEON.

On Linux the same commands build the CPU backend; `rokaiko-lb-run` defaults to `--backend cpu` there and reports its kernels (for example `cpu avx2/builtin`). The CPU backend is checked against the float64 reference with NEON, AVX2 and scalar kernels (`scripts/test-families.sh`), on Linux and Windows, x86-64 and arm64, in CI on every push. It computes the same thing as the Metal backend but is much slower for long prompts.

On Windows, build from a Visual Studio developer prompt (x64 or ARM64) with Ninja. clang-cl is recommended and needed on arm64, where llama.cpp does not support MSVC:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl
cmake --build build
ctest --test-dir build --output-on-failure
```

The family checks run in Git Bash: `PYTHON=python BUILD=build ./scripts/test-families.sh`. CI checks x86-64 (AVX2 and scalar with clang-cl, AVX2 with MSVC) and arm64 (NEON with clang-cl) on every push. Paths are UTF-8 throughout, so model paths with any characters work.

### Vulkan backend

`-DLB_VULKAN=ON` adds a Vulkan 1.2 GPU backend, the counterpart of Metal for Windows and Linux: `rokaiko-lb-run --backend vulkan`. The build needs `glslangValidator` (from the Vulkan SDK or a `glslang-tools` package); without it CMake builds glslang from its pinned release. The Vulkan headers come from the system or the pinned Khronos release. Nothing is linked: the Vulkan loader (`vulkan-1.dll`, `libvulkan.so.1`) is opened when the backend starts, so the same build runs on machines without Vulkan and the other backends still work. The device needs `bufferDeviceAddress` and subgroup arithmetic, which current AMD, NVIDIA, Intel and Qualcomm drivers have. Discrete GPUs are preferred; `ROKAIKO_LB_VULKAN_DEVICE=<index>` picks another. `ROKAIKO_LB_VULKAN_PROFILE=1` prints the GPU time of each kernel when the run ends, where the driver supports timestamps. `ROKAIKO_LB_VULKAN_COOPMAT=1` runs prefill on the GPU's matrix units (`VK_KHR_cooperative_matrix`, float16 inputs); it is opt-in until it has been checked on real GPUs (see [docs/LITTLEBIT.md](docs/LITTLEBIT.md)).

It also runs on macOS through MoltenVK (`brew install molten-vk vulkan-loader glslang`), which is how it is developed; Metal stays the macOS backend.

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

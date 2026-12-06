# Contributing to the Rokaiko LB Engine

Thanks for your interest in the engine. Bug reports, measurements on other Apple chips, fixes and kernel improvements are all welcome. This guide explains how to contribute and what a change needs before it can be merged.

## Before you start

- **Small fixes** (typos, docs, an obvious bug): open a pull request directly.
- **Anything larger** (new kernels, format changes, new model architectures, API changes): open an issue first and describe what you want to do. That way we can agree on the approach before you spend time on it.
- **Format changes** to the LittleBit GGUF layout must update [docs/LITTLEBIT-GGUF.md](docs/LITTLEBIT-GGUF.md) in the same pull request. Files written by older versions must keep loading, or the change must bump the format version.

## Ground rules on code origin

These rules protect the project's license. A pull request that breaks them can't be merged.

1. **No code from the SamsungLabs LittleBit reference implementation.** That code is licensed CC BY-NC 4.0 (non-commercial), which is incompatible with Apache 2.0. Work from the paper ([arXiv:2506.13771](https://arxiv.org/abs/2506.13771)) and the format docs in this repository. Don't copy, translate or closely paraphrase that code, including its kernels, its loaders and its comments.
2. **No code under licenses incompatible with Apache 2.0** (for example GPL, AGPL, or any non-commercial license). Code under MIT, BSD or Apache 2.0 is fine if you keep its copyright notice and mention it in your pull request.
3. **No model weights, checkpoints, tokenizer files or model outputs** in the repository. Tests must run without a model, or generate the data they need.
4. **Code you didn't write yourself** (including AI-generated code) must be something you have the right to submit, and you're responsible for it like any other code in your pull request.

## Licensing of contributions

The engine is licensed under the [Apache License 2.0](LICENSE). Under Section 5 of that license, anything you submit is licensed under the same terms.

We use the [Developer Certificate of Origin](https://developercertificate.org/) (DCO). Sign off every commit to certify that you wrote the change or otherwise have the right to submit it:

```bash
git commit -s -m "Fix padding check in lb_gguf"
```

This adds a `Signed-off-by: Your Name <you@example.com>` line. Pull requests with unsigned commits will be asked to add one (`git commit --amend -s`, or `git rebase --signoff main` for several commits).

New source files start with the same header as the existing ones:

```cpp
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
```

The Roki mascot artwork and the Rokaiko name are not covered by the Apache license; see [NOTICE](NOTICE). Please don't modify `docs/assets/roki.svg` or use it in derived branding.

## Development setup

You need macOS 13 or later on Apple Silicon, CMake 3.24+, the Xcode command line tools, and Python 3 with NumPy for the scripts.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Use `-DLB_LLAMA_DIR=/path/to/llama.cpp` to reuse an existing llama.cpp checkout, or `-DLB_BUILD_TOOLS=OFF` to build only the engine library and its tests.

## What a pull request needs

- **All tests pass** (`ctest`), with no new compiler warnings.
- **New behavior has tests.** Kernel changes need a test in `tests/lb_metal_test.cpp` or `tests/lb_kernels_test.cpp` that checks the result against a double-precision oracle at the real checkpoint shapes, including rows with padding bits.
- **The CPU engine stays the reference.** It must stay simple and exact. Speed work belongs in the Metal backend, and the Metal backend must match the CPU engine within the tolerances documented in [docs/LITTLEBIT.md](docs/LITTLEBIT.md).
- **Performance claims come with numbers.** For speed changes, include before and after results from `rokaiko-lb-run --bench` or `lb-metal-test --bench`, the chip (for example M2 Pro, 19-core GPU), the macOS version, the model file and the prompt length. Results from M1–M4 are especially welcome, because only the M5 has been measured so far.
- **Accuracy is checked when it can change.** If your change touches the forward pass, report greedy-token agreement with the CPU engine and, if you can, WikiText-2 perplexity (`--ppl`, 2048 window).
- **Docs are updated** when behavior, flags or the file format change.
- **One topic per pull request**, with a clear description of what changed and why.

## Code style

- C++17, Objective-C++ (ARC) for the Metal host code, and Metal Shading Language for kernels.
- Match the surrounding code: 4-space indentation, `snake_case` for functions and variables, `CamelCase` for types, aligned declarations in blocks, everything inside `namespace rokaiko::lb`.
- The engine library must not depend on llama.cpp or ggml. Only the tools and `lb-quant-test` may link them.
- No network access, telemetry or file writes outside the paths a caller passes in (the tokenizer cache directory is the one exception).
- Comments explain *why*, especially for bit layouts, numerical tolerances and kernel tiling choices.

## Reporting bugs

Open an issue with:

- the chip, the macOS version and the engine commit;
- the exact command you ran and its full output;
- the model (name, source and file size). Please don't attach model files.

If the bug is a wrong result, also run with `--backend cpu` and say whether the CPU engine gives the same answer.

## Reporting security issues

Please don't open a public issue for a security problem, such as a crafted model file that causes memory corruption. Report it privately through the repository's **Security** tab ("Report a vulnerability"). See [SECURITY.md](SECURITY.md) for what to include and what to expect.

## Code of conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By taking part in issues, pull requests or discussions, you agree to follow it.

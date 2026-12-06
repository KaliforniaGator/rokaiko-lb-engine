# Security policy

## Supported versions

The engine has no tagged releases yet. Security fixes go to the `main` branch only. Once releases exist, this table will list which ones receive fixes.

| Version | Supported |
| --- | --- |
| `main` | Yes |

## Reporting a vulnerability

**Please don't report security problems in public issues, pull requests or discussions.**

Report them privately through GitHub:

1. Open the repository's **Security** tab.
2. Click **Report a vulnerability**.
3. Fill in the form. Only the maintainers can see your report.

Please include:

- what the problem is and what an attacker could do with it;
- the engine commit, your chip and your macOS version;
- steps to reproduce. For a malicious model file, a small script that generates the file is better than the file itself;
- any suggested fix, if you have one.

## What to expect

This is a small, volunteer-maintained project, so these are goals rather than guarantees:

- We aim to acknowledge your report within **7 days**.
- We'll confirm whether it's a vulnerability, keep you updated as we work on it, and tell you when a fix is merged.
- We'll publish a GitHub security advisory once a fix is available, and credit you there unless you'd rather stay anonymous.

Please give us a reasonable time to fix the problem before you disclose it publicly. We suggest 90 days from your report, or sooner if a fix has been released.

## Scope

The engine loads model files that may come from untrusted sources, so the most important areas are:

- **Model file parsing:** the GGUF reader (`src/lb_gguf.cpp`), the safetensors reader (`src/lb_safetensors.cpp`) and the model loader (`src/lb_model.cpp`). A crafted file must be rejected with an error, never cause out-of-bounds reads or writes, integer overflows, crashes or unbounded memory use.
- **GPU kernels:** shapes or metadata from a model file that make a Metal kernel read or write outside its buffers.
- **The tokenizer cache:** anything that makes the engine write outside its cache directory (`~/Library/Caches/rokaiko/littlebit`).
- **The tools** (`rokaiko-lb-run`, `rokaiko-lb-convert`), when given untrusted input files.

Out of scope:

- What a model generates. Harmful, wrong or biased model output is a model problem, not an engine vulnerability.
- Vulnerabilities in llama.cpp, ggml or nlohmann/json themselves. Please report those to those projects. If the engine uses one of them in an unsafe way, that is in scope.
- Denial of service through deliberately huge but valid inputs, such as a very long prompt or context size, unless it crashes the process or corrupts memory.
- Problems that need an attacker who can already run code or modify files on the machine.

## What this changes

<!-- What does this pull request do, and why? Link the issue it fixes, e.g. "Fixes #12". -->

## How it was tested

<!-- Commands you ran and what you saw. For kernel or forward-pass changes, include
     greedy-token agreement with the CPU backend, and perplexity if you can. -->

- Chip and macOS:
- Model (if used):

## Performance (for speed changes)

<!-- Before and after numbers from `rokaiko-lb-run --bench` or `lb-metal-test --bench`,
     with the same model and prompt length. Delete this section if it doesn't apply. -->

| | Before | After |
| --- | --- | --- |
| Prefill | | |
| Decode | | |

## Checklist

- [ ] `ctest --test-dir build` passes, with no new compiler warnings.
- [ ] New behavior has tests (kernels: checked against a double-precision oracle).
- [ ] The Metal backend still matches the CPU backend within the documented tolerances.
- [ ] Docs are updated (and `docs/LITTLEBIT-GGUF.md` for any format change).
- [ ] New source files have the SPDX license header.
- [ ] Every commit is signed off (`git commit -s`).
- [ ] No code from the SamsungLabs LittleBit implementation or under a license incompatible with Apache 2.0, and no model files.

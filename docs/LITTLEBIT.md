# LittleBit: checkpoint format and engine

_Last updated: 2026-12-05._

This document describes the LittleBit checkpoint format and the Rokaiko LB Engine that runs it. The format description was written from the LittleBit paper and from reading a published checkpoint. The engine is built from this document and the paper. No code from the SamsungLabs reference implementation (CC BY-NC 4.0) is used or copied; that code was read only to confirm the bit layout.

## Sources (pinned)
| What | Where |
| --- | --- |
| Paper | arXiv:2506.13771, "LittleBit: Ultra Low-Bit Quantization via Latent Factorization" (NeurIPS 2025) |
| Checkpoint | `LittleBitLLM/littlebit-qwen3-8b-0.55bpw` at `6b2c47aa9707e624e2e737d16d64a66be8090ae9`, `model.safetensors` (2.968 GB). Community project, CC BY-NC 4.0, for development and parity tests only |
| Base model, for comparison | `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218` (Apache 2.0) |
| Reference code, read only | `SamsungLabs/LittleBit` at `8d119d30b64c25f8750f82cceeb7bd0044221b78`. It is PyTorch-only, with no CUDA, Metal or C++ kernels in the repo |

## Model
- **Architecture:** a standard Qwen3-8B (`Qwen3ForCausalLM`). It has 36 layers, hidden size 4096, 32 query heads, 8 KV heads and head_dim 128. The intermediate size is 12288, the vocabulary is 151936, rope_theta is 1e6, the RMSNorm eps is 1e-6, and embeddings are untied.
- **What changes:** only the 7 linear projections in each layer: q, k, v, o, gate, up and down.
- **What doesn't change:** attention, RoPE, the q/k norms, RMSNorm, SiLU and the residual stream are plain Qwen3. `embed_tokens` and `lm_head` stay BF16.
- **Quantization settings** (`littlebit_config.json`): `quant_func=SmoothSign` (training only), `eff_bit=0.55`, `residual=true`, `kv_factor=1.0` (so no K/V rank multiplier in this checkpoint), `use_itq=true` (initialization only, with no effect at inference).

## Tensors of one quantized projection
`P` is a prefix such as `model.layers.0.self_attn.q_proj`. W is d_out × d_in, and r is the rank. Every projection carries exactly these 19 tensors:

| Tensor | dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `P.U_packed`, `P.U_R_packed` | I32 | [d_out, ceil(r/32)] | Sign matrix U (d_out × r), packed along r |
| `P.V_packed`, `P.V_R_packed` | I32 | [r, ceil(d_in/32)] | Sign matrix V (r × d_in), packed along d_in |
| `P.U_shape`, `P.V_shape` (+`_R`) | I64 | [2] | Unpacked shapes: U = (d_out, r), V = (r, d_in) |
| `P.u1` (+`_R`) | BF16 | [1, d_out] | Row scale (the paper's h) |
| `P.u2` (+`_R`) | BF16 | [1, r] | Latent scale, U side |
| `P.v1` (+`_R`) | BF16 | [1, r] | Latent scale, V side. The paper's ℓ = v1 ⊙ u2 |
| `P.v2` (+`_R`) | BF16 | [1, d_in] | Column scale (the paper's g) |
| `P._split_dim_final` | I64 | [] | The rank r |
| `P._eff_bit_actual`, `P._eff_bit_target` | BF16 | [] | Bit budget, informational |

`_R` is the residual path. It has the same shapes as the main path and its own values.

### Bit packing
- Each row is `ceil(n_cols/32)` little-endian int32 words.
- Column `j` is bit `j % 32` of word `j / 32`, **least significant bit first**.
- **Bit 1 = −1, bit 0 = +1.** Padding bits at the end of a row are 0, so they read as +1, and must be ignored. Our unpacker rejects non-zero padding.
- Padding shows up only in U, because r isn't a multiple of 32: 16 bits for k/v (r = 208) and 8 bits for gate/up/down (r = 824). d_in is always a multiple of 32.

### Ranks (identical in all 36 layers)
| Projection | d_out | d_in | r | Stored BPW |
| --- | --- | --- | --- | --- |
| q_proj, o_proj | 4096 | 4096 | 544 | 0.549 |
| k_proj, v_proj | 1024 | 4096 | 208 | 0.550 |
| gate_proj, up_proj | 12288 | 4096 | 824 | 0.548 |
| down_proj | 4096 | 12288 | 824 | 0.548 |

"Stored BPW" counts the sign bits plus all four BF16 scale vectors in both paths, divided by d_out·d_in. The training code's own count treats v1·u2 as one vector, so it comes out slightly lower (0.547–0.548).

## Computation
For each path, with x of shape [n, d_in]:

```
t = (x ⊙ v2) · Vᵀ        # binary GEMM over d_in -> [n, r]
t = t ⊙ (v1 ⊙ u2)
y = (t · Uᵀ) ⊙ u1        # binary GEMM over r    -> [n, d_out]
```

The layer output is `y_main + y_residual`. Qwen3 has no bias. The equivalent dense weight is `diag(u1)·U·diag(v1⊙u2)·V·diag(v2)`, but the engine never builds it.

A ±1 dot product needs no multiplies: `Σ xᵢ·sᵢ = Σ xᵢ − 2·Σ_{sᵢ=−1} xᵢ`. That is the form the Metal kernels use, and the reference checks it against the paper form.

**Scales are signed.** In the checkpoint, every u1, u2, v1 and v2 value is negative, in both paths. This comes from the sign ambiguity of the SVD used at initialization. The pairs multiply out positive (u1·u2 > 0 and v1·v2 > 0). The engine must use the stored signs and must not assume the scales are positive. Folding the signs away is allowed only after checking them per tensor.

## Size by role (2.968 GB total)
| Role | MB | Share |
| --- | --- | --- |
| lm_head (BF16) | 1244.7 | 41.9% |
| embed_tokens (BF16) | 1244.7 | 41.9% |
| Packed sign factors | 466.3 | 15.7% |
| Scale vectors | 12.1 | 0.4% |
| Norms | 0.6 | 0.0% |

The quantized transformer is under 0.5 GB. Getting to 1–2 GB is entirely a matter of embeddings and lm_head, which the quantized embeddings and lm_head (format version 2) handle.

## Verification (2026-12-03)
The scripts are in `scripts/` and need only Python 3 and NumPy. Run them with `python3 -I`.

| Command | Result |
| --- | --- |
| `test_lbfmt.py` (offline, also run by ctest) | PASS 4. Known bit patterns including bit 31, padding rejection, pack/unpack round trip at the real ranks, and paper vs bit-kernel vs dense forward agreeing to 1e-9 |
| `inspect_checkpoint.py` | PASS. All 36 × 7 projections have the exact 19-tensor set and consistent shapes, with the ranks in the table above |
| `validate_layer.py --proj self_attn.k_proj` | PASS. Paper vs bit-kernel forward on real weights, max rel diff 1.3e-15 |
| `validate_layer.py --layer 17 --proj mlp.down_proj` | PASS. Padded rank r = 824, max rel diff 1.3e-15 |
| `... --base` (both layers, vs Qwen3-8B BF16) | PASS. See below |

**Comparison with the original weights.** Each row is the cosine between our reconstruction and Qwen3-8B's BF16 weight:

| Decoding | L0 k_proj | L17 down_proj |
| --- | --- | --- |
| **As documented (main + residual)** | **0.585** | **0.584** |
| Main path only | 0.454 | 0.453 |
| Control: MSB-first bit order | 0.001 | −0.000 |
| Control: U rows shuffled | −0.002 | 0.001 |
| Control: sign of one factor inverted | −0.585 | −0.584 |

Any wrong bit order, row mapping or sign convention drops the correlation to about zero or flips it negative. That settles the layout. The cosine is 0.58 (relative error 0.81) and not near 1, because QAT trains the factors for the model's outputs, not to copy each weight. A rank-208/824 binary factorization can't copy a dense matrix anyway. The output-level cosine on random inputs is the same: 0.587 and 0.583.
## Independent oracle
`scripts/ref_forward.py` extends the NumPy reference to a full forward pass: float64, teacher-forced over the whole sequence with no KV cache, written from the paper and the Qwen3 architecture. It is the oracle for the C++ engines, and its `--save` option writes golden fixtures for `scripts/check_golden.py`. Perplexity against the model card's numbers (WikiText-2 24.48) is the outside check on both.

## CPU reference engine

### What was built
- **`src/`** is the C++17 engine, with no llama.cpp compute.
  - `lb_safetensors` memory-maps the checkpoint and validates every tensor's dtype, shape and byte range.
  - `lb_model` loads all 36 layers. It checks every LittleBit tensor against the layer's shapes and rejects non-zero padding bits.
  - It runs a plain Qwen3 forward pass with a float32 KV cache: RMSNorm, per-head q/k RMSNorm, rotate-half RoPE with θ = 1e6, GQA, SwiGLU and an untied BF16 lm_head.
  - `lb_kernels` has the ±1 binary matmul. For up to 4 tokens it is a NEON masked sum (Σx − 2·Σ_{bit=1}x). For larger batches it expands a block of rows to ±1 and calls Accelerate SGEMM. There is also a BF16 matmul and a small thread pool.
- **`rokaiko-lb-run`** is a CLI with greedy generation, `--dump` for logit comparison, and `--ppl`. It tokenizes and applies the chat template through llama.cpp, loading `vocab.gguf` with `vocab_only`. That vocab-only GGUF is written by `scripts/make_vocab_gguf.py` from the checkpoint's own `tokenizer.json` and `tokenizer_config.json`.
- **`scripts/ref_forward.py`** is the independent oracle: NumPy float64, teacher-forced over the whole sequence in one pass with no KV cache, written from the paper and the Qwen3 architecture.

### Results
| Check | Result |
| --- | --- |
| `lb-kernels-test` (ctest `lb_kernels`) | PASS 26. Binary matmul at K = 208/544/824/4096 and n = 1/3/4/5/17 against the scalar oracle (rel ≤ 2.2e-6), BF16 matmul, thread-pool coverage |
| Text prompt, 64 greedy tokens vs reference | PASS. Max logit diff 5.4e-5 (3.0e-5 of the logit std), logsumexp diff 2.7e-5, all 64 tokens identical. Smallest reference top-1 margin 0.0100 |
| Chat prompt, 64 greedy tokens vs reference | PASS. Max logit diff 5.2e-5, logsumexp diff 3.0e-5, all 64 tokens identical. Smallest margin 0.0107 |
| WikiText-2 perplexity (`--ppl`, 2048 window, 146 chunks, 298,862 scored tokens) | PASS. **24.4786** against the model card's 24.48. This matches the card to four significant figures and confirms the card used a 2048 window. The run took 2 h 11 min on the CPU |

The engine and the reference agree to about 5e-5, which is float32 against float64. The greedy runs cover incremental decoding through the KV cache, because the reference has no cache.

### Speed (CPU only, reference Mac M5, 8–10 threads)
These numbers are for orientation only; the Metal engine is the fast path.
- Load: 0.03–0.33 s, since the file is memory-mapped.
- Decode: about 9.2–9.3 tok/s.
- Prefill: about 11–21 tok/s on short prompts, and about 51 tok/s on 2048-token chunks (40 s per chunk).
- Resident weights are the 2.97 GB file. The KV cache at 2048 context is 36 × 2048 × 1024 × 2 floats, about 0.6 GB.

### What the model does
Both implementations produce the same output, so this is the model's behavior, not an engine bug. The text prompt continues "Paris, and the city is the capital of the French Republic…" and then loops. The chat prompt echoes the question and degenerates. This matches the model card: it is an early 0.5-epoch checkpoint with ARC-Challenge at chance. Engine correctness and model quality are separate questions, as the plan requires.

### Known limits
- A mistake shared by the engine and the reference, such as a misread architecture detail, would not show up in their comparison. The perplexity check is the outside check for that, and it matched the card (24.4786 vs 24.48). C4 (card: 32.10) has not been run.
- `rokaiko-lb-run` uses llama.cpp's built-in ChatML template formatter (`llama_chat_apply_template`), not the full Jinja template. Thinking-mode details of the Qwen3 template are not applied yet. A host application can apply the full Jinja template itself and pass tokens in.


## Metal engine

### What was built
- **`MetalModel`** (`src/lb_metal.{hpp,mm}`) runs the same forward pass as the CPU engine, behind a shared `Engine` interface. `rokaiko-lb-run --backend metal` is the default, and `--backend cpu` stays available as the oracle.
- **Weights are read zero-copy.** The mapped safetensors file is wrapped in one no-copy shared Metal buffer, and every tensor is a byte offset into it. The loader checks 16-byte alignment, which holds for every packed factor and for embed/lm_head. Only the scale and norm vectors (about 12 MB) are uploaded as float32. Load takes about 30 ms.
- **Kernels** (`lb_kernels.metal`) are embedded into the library and compiled at load with precise math.
  - **Decode, 1 token: lookup tables.** For each group of 4 activations, a threadgroup tabulates all 16 signed sums. Each packed nibble then costs one lookup and one add. Stage 1 splits the input into 1024-wide chunks across threadgroups. Stage 2 sums the chunk partials while building its own table, and adds both paths in one pass.
  - **Decode, 2–15 tokens: sign-masked accumulation.** Each weight bit is XORed into the activation's IEEE sign bit and the results are summed. Each simdgroup computes 4 rows, so one activation load serves 4 weight words.
  - **Prefill, 16 or more tokens: tiled float32 `simdgroup_matrix`.** Tiles are 32 tokens × 64 rows. The ±1 tile is expanded into threadgroup memory with the output scale folded in, and stage 2 accumulates both paths in the same tile.
  - **Everything else:** embedding gather, RMSNorm, fused per-head norm and RoPE, causal GQA attention with an online softmax over 8 simdgroups, SwiGLU, and a BF16 lm_head (matrix-vector for decode, tiled for all-logits).
  - **Writes land in place.** K and V go straight into the float32 KV cache, and o_proj and down_proj add into the residual stream.
- **Kernel choice.** Both decode families were benchmarked at the checkpoint's shapes (`lb-metal-test --bench`). Lookup tables needed 149 µs of linear-layer work per transformer layer, against 303 µs for sign-masking, so they were chosen. XNOR/popcount does not apply, because LittleBit activations are real-valued. `ROKAIKO_LB_DECODE=signmask` forces the sign-masked kernels for comparison.

### Results
| Check | Result |
| --- | --- |
| `lb-metal-test` (ctest `lb_metal_kernels`) | PASS 72. Covers stage 1, stage 2 with NaN-filled padding columns, whole factorized layers at all four checkpoint shapes (lookup table and sign-masked), and BF16 matmul. All are against double-precision oracles, rel ≤ 4.4e-6 |
| Text prompt, 64 greedy tokens vs golden fixture | PASS. Max logit diff 8.8e-6 (lookup table) and 7.3e-6 (sign-masked), all tokens identical. That is closer to the float64 reference than the CPU engine (5.4e-5) |
| Chat prompt (20 tokens, tiled prefill), 64 greedy tokens | PASS. Max logit diff 5.2e-5, all tokens identical |
| WikiText-2 perplexity, 2048 window, 146 chunks | **24.478563**. The CPU engine scored 24.478564 (a 5e-7 difference) and the card says 24.48. The run took 39 min, against 2 h 11 min on the CPU |

### Speed (reference Mac M5, 10-core GPU)
- **Decode:** 57 tok/s at short context and 51 tok/s after a 582-token prompt.
  - Per token, lm_head takes about 9.3 ms. That is 1.24 GB of BF16 at about 133 GB/s, which is the memory-bandwidth limit, so it is half the decode time. Quantizing lm_head (format version 2) roughly halves this.
  - The 36 layers' linears take about 5.4 ms per token.
- **Prefill:** about 310 tok/s on 582 tokens. The tiled kernels run at about 2.7–3.0 TFLOPS. The float32 `simdgroup_matrix` peak measured on this GPU is 3.96 TFLOPS, and half precision measured slower (2.6 TFLOPS). Going further needs the M5's Metal 4 tensor units.
- **Memory:** besides the 2.97 GB mapped file, Metal allocations at a 718-token context come to 0.34 GB (KV cache and scratch). The process footprint is 0.29–0.55 GB.

### Known limits
- **Prefill on the float32 path** trails llama.cpp Q4_K_M (about 310 against 526 tok/s on 582 tokens). Tensor-unit prefill below moves prefill onto the M5's tensor units, where they exist.
- **The KV cache is float32**, to keep parity with the oracle. Half precision would halve it.
- **Perplexity runs copy the full logits** (1.24 GB per 2048-token chunk) back to the CPU for the log-softmax.
- **Cold start**, measured after `sudo purge`: a 257 ms load plus a 772 ms first prefill (28 tokens) gives 1.03 s to the first token. The first prefill pages in the weights it touches.

## Tensor-unit prefill (M5 and later)

### What was built
- **Hardware gate.** `lb_kernels_tensor.metal` is compiled as MSL 4.0, appended to the base kernels, and used only when the GPU is in the Apple10 family (M5 and later, which has neural accelerators in the GPU cores) and macOS supports Metal 4. Everywhere else, and if that compile fails, the float32 `simdgroup_matrix` kernels run. They are the fastest path measured without tensor units. `ROKAIKO_LB_PREFILL=simdgroup|tensor` overrides the choice, and `rokaiko-lb-run` reports which path is active ("prefill kernels tensor/simdgroup").
- **Tensor kernels** (`lb_xt_stage1`, `lb_xt_stage2`, `lb_xt_bf16`) use `mpp::tensor_ops::matmul2d` on 64-token × 64-row tiles. Per 32-column step a threadgroup stages two things:
  - **Activations, converted to half precision.** Stage 1 applies the input scale first.
  - **The ±1 tile, expanded from the packed bits as int8.** It is exact. lm_head uses its BF16 rows directly.

  Accumulation and the output scales stay float32. Stage 2 keeps both paths in two cooperative tensors and adds them at the store.
- **Why half precision.** Measured on the M5 with `matmul2d`, float32 × int8 runs at 3.7 TFLOPS, no faster than the float32 ALUs. half × int8 runs at 10.0 TFLOPS and half × half at 10.5 TFLOPS.
- **Tiled prefill attention** (`lb_attn_prefill`, every Apple GPU) replaces the per-key reduction for 16 or more tokens. It was about 30% of prefill time. Each simdgroup takes 8 queries and walks 8-key blocks with float32 `simdgroup_matrix`, an online softmax and causal masking.

### Accuracy of the tensor path
| Check | float32 (simdgroup prefill) | tensor-unit prefill |
| --- | --- | --- |
| Kernel tests, tiled paths (rel to double) | ≤ 4.4e-6 | 1.6e-4 to 3.6e-4 |
| Chat golden, max logit diff | 5.2e-5 | 5.5e-3 (about 0.3% of the logit std) |
| Text golden, 25-token teacher-forced prefill | n/a | 5.1e-3, continuation identical |
| Greedy tokens, both fixtures | identical | identical |
| WikiText-2 perplexity (2048 window, 146 chunks) | 24.478563 | **24.478532** (−3.2e-5, about 1 part in 10⁶) |

Decode is unaffected, because the lookup-table kernels stay float32. The tensor path is therefore checked at a 2e-2 golden tolerance with exact greedy tokens required, while the float32 paths keep 1e-3.

### Speed (reference M5, warm, 582-token prompt)
| Prefill path | Prefill | Decode |
| --- | --- | --- |
| Tensor units (default on M5) | **580 tok/s** (1.00 s) | 51.2 tok/s |
| float32 simdgroup with tiled attention (the fallback on M1–M4) | 341 tok/s (1.71 s) | 51.5 tok/s |
| float32 simdgroup, original attention | 308 tok/s | 51.4 tok/s |
| llama.cpp, Qwen3-8B Q4_K_M | 526 tok/s | 25.5 tok/s |

Linear layers alone at 512 tokens take 16.9 ms per transformer layer on the tensor units, against 36.2 ms in float32.

### Known limits
- **Older chips are untested.** The fallback choice for M1–M4 is reasoned, not measured, because only the M5 is available. Those GPUs can run the tensor API but lack the neural accelerators, so they use the float32 kernels. On them, `ROKAIKO_LB_PREFILL=tensor` (which still needs Metal 4) allows a comparison.
- **Precision depends on the path.** On the tensor path, the prefill KV cache and logits carry half-precision activation rounding, so exact float32 reproduction needs `ROKAIKO_LB_PREFILL=simdgroup`.

## Quantized embeddings and lm_head
In a format-version-1 file, the BF16 embeddings (`token_embd`) and lm_head (`output`) are 2.49 GB of the 2.97 GB: 84% of the file. The 0.55-bit transformer body is only 0.48 GB. Format version 2 quantizes those two tensors; this section measures what that costs.

### What was built
- **Format version 2** (`docs/LITTLEBIT-GGUF.md`). Each of `token_embd` and `output` may be BF16, `Q8_0`, `Q6_K` or `Q4_K`, independently, in ggml's own block layouts, so ordinary GGUF tools still read the file. Files with both tensors in BF16 stay version 1. A reader rejects a quantized tensor in a version-1 file: checked on a relabeled real file.
- **Converter:** `rokaiko-lb-convert <hf_dir> <out.gguf> --embd-type T --output-type T`.
  - It quantizes with ggml's own quantizers (`ggml_quantize_chunk`, no importance matrix), in 1–3 s per tensor on all cores.
  - Verification checks that the engine's dequantizer gives bit-identical values to ggml's on every row of both tensors, and reports the quantization error.
- **Engine** (`src/lb_quant.{hpp,cpp}`, `lb_kernels.metal`, `lb_kernels_tensor.metal`):
  - **CPU:** row dequantization in ggml's arithmetic order, then BLAS on blocks of 64 rows. This stays the oracle.
  - **Metal:** one kernel per type for each path: the embedding gather, decode matrix-vector (1 and 4 tokens), simdgroup tiled prefill, and tensor-unit tiled prefill. All of them dequantize runs of 16 columns, which share one scale in all three formats. On the tensor path the B tile is half precision, not bfloat, so it keeps 11 mantissa bits.
  - Every lm_head kernel runs at memory bandwidth on the M5:

    | lm_head kernel, 1 token | BF16 | Q8_0 | Q6_K | Q4_K |
    | --- | --- | --- | --- | --- |
    | GPU time | 9.37 ms | 4.93 ms | 3.69 ms | 2.78 ms |
    | Bandwidth | 133 GB/s | 134 GB/s | 138 GB/s | 126 GB/s |


### Results: size against quality (reference M5)
WikiText-2 uses a 2048 window: 146 chunks, 298,862 scored tokens, tensor-unit prefill. Decode and prefill: warm cache, 128-token greedy decode, median of 5, with a 2-minute cool-down before each file.

| Embeddings / lm_head | File | WikiText-2 ppl | vs BF16 | Decode, 28-token prompt | Decode, after 582 tokens | Prefill, 582 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 / BF16 (version 1) | 2.97 GB | 24.4785 | — | 58.1 tok/s | 52.6 tok/s | 581 tok/s |
| Q8_0 / Q8_0 | 1.81 GB | 24.4866 | +0.03% | 78.0 tok/s | 68.5 tok/s | 582 tok/s |
| Q6_K / Q6_K | 1.51 GB | 24.5427 | +0.26% | 85.6 tok/s | 74.7 tok/s | 582 tok/s |
| **Q4_K / Q6_K** | **1.35 GB** | **24.5524** | **+0.30%** | **85.4 tok/s** | **74.9 tok/s** | 583 tok/s |
| Q4_K / Q4_K | 1.19 GB | 24.7701 | +1.19% | 95.2 tok/s | 81.5 tok/s | 584 tok/s |

Relative RMS error of each quantized tensor against BF16, as reported by the converter:

| Type | Relative RMS error |
| --- | --- |
| Q8_0 | 0.0054 |
| Q6_K | 0.0178 |
| Q4_K | 0.0714 |

Sources:
- Perplexity: `rokaiko-lb-run --ppl`, one run per file (each 20–26 min).
- Kernel times: `lb-metal-test --bench 1`.

### Reading the results
- **The lm_head carries the quality.** Changing the embeddings from Q6_K to Q4_K saves 160 MB and costs 0.01 perplexity. Changing the lm_head from Q6_K to Q4_K saves the same 160 MB and costs 0.22. The embeddings are only looked up row by row, so their error does not compound in a matrix product over the whole vocabulary.
- **Decode speed follows the lm_head alone.** At the BF16 baseline the lm_head was half of each decode step (9.4 ms). Q6_K cuts it to 3.7 ms, which makes decode 1.47× faster; Q4_K cuts it to 2.8 ms, 1.64× faster. The embedding type does not change speed: Q6_K/Q6_K and Q4_K/Q6_K decode at the same rate.
- **Prefill does not change.** At 582 tokens the transformer body dominates, and the lm_head runs for one row only.
- **Recommendation: Q4_K embeddings with a Q6_K lm_head** for a 1–2 GB package.
  - It is 1.35 GB, 45% of the BF16 file, with +0.30% WikiText-2 perplexity and 1.47× faster decode.
  - Q8_0/Q8_0 (1.81 GB, +0.03%) is the near-lossless choice.
  - Q4_K/Q4_K saves another 160 MB and gains about 10 tok/s, but quadruples the perplexity cost.
For comparison, Qwen3-8B Q4_K_M from llama.cpp is about 5.0 GB, but its quality is far higher (WikiText-2 about 9.7 per the model card, against 24.5).

### Checks
- `lb-quant-test` (links ggml; the engine library does not):
  - the engine's dequantizers equal ggml's bit for bit for all three types;
  - `fp16_to_f32` equals ggml's for all 65,536 values;
  - row sizes match ggml's;
  - the CPU matmul matches a double-precision oracle.
- `lb-metal-test`: Q8_0, Q4_K and Q6_K matmul for 1, 6 and 33 tokens, on simdgroup and tensor kernels, against the CPU dequantizer. The embedding gather equals the CPU rows bit for bit.
- `lb-gguf-test`: block tensors read with their sizes; a row that isn't a whole number of blocks is rejected.
- On the real files, Metal and CPU produce identical greedy tokens for every variant.
  - Logits differ by at most 6e-5 on the float32 path.
  - On the tensor path they differ by 5e-3, the same as the BF16 file's tensor path, since that gap comes from half activations.

### Known limits
- **No importance matrix.** The quantizers are ggml's plain ones. An imatrix (as llama-quantize uses) might narrow the Q4_K lm_head's gap; it was not tried.
- **Only the M5 was measured.** The kernels are plain Metal, with the tensor kernels gated as on the tensor path, but speed on M1–M4 is unmeasured.
- **One run per perplexity figure.** The engine is deterministic, so repeats would give the same number.

## LittleBit-2 (checked 2026-12-10)
- **Source:** arXiv:2603.00042, "LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment" (ICML 2026). No checkpoints are released with it.
- **What changes:** only initialization. One r×r orthogonal rotation of the latent space (Joint-ITQ) is folded into the factors before binarization, so ŨṼᵀ is unchanged and nothing extra is stored. Training then proceeds as in LittleBit.
- **For this engine:** nothing new to run, because the inference computation and tensors are the same. A LittleBit-2 export may store its scale vectors as FP16 or FP32 and with non-negative values. Both are handled: format version 3 reads F16/F32 vectors, and the engine always uses the stored signs. The synthetic variant `qwen3-lb2-f16` in `scripts/test-families.sh` covers this case.

## More base architectures (2026-12-10)
- **Families:** `qwen3`, `llama` (no q/k norms, optional Llama 3 RoPE scaling) and `qwen2` (q/k/v biases), with tied or untied embeddings (format version 3).
- **Metal:** the RoPE and attention kernels are templated on head size (64 and 128), and hidden sizes need only be multiples of 64. Quantized embeddings fall back to Q8_0 when the hidden size is not a multiple of 256.
- **Checks:** `scripts/make_synthetic.py` writes random checkpoints for any family, and `scripts/test-families.sh` compares the CPU and Metal backends with the float64 reference (`scripts/ref_forward.py`). It covers 10 variants, including the shapes of Qwen2.5-0.5B, SmolLM2-360M and Qwen3-0.6B. The float32 paths agree to about 1e-5 of the logit standard deviation and tensor-unit prefill to about 2e-3, with every greedy token identical.
- **Limits:** these are arithmetic checks. A family counts as fully verified once a trained checkpoint of it matches its base model's behaviour.

## Portable CPU backend (2026-12-10)
- **What:** the CPU backend builds on Linux and Intel Macs as well as Apple Silicon. Its SIMD is NEON on arm64, AVX2+FMA on x86-64, or scalar; its prefill matrix multiply is Accelerate, OpenBLAS or a built-in kernel (`LB_BLAS`). `rokaiko-lb-run` reports which (`cpu avx2/builtin`).
- **Checked:** the 10 synthetic variants of `scripts/test-families.sh` pass on four builds made on an M5: NEON + Accelerate, NEON + built-in, scalar + built-in, and x86-64 AVX2 + built-in under Rosetta.
- **Linux, in CI (2026-12-11):** GitHub Actions builds the engine and tools on Ubuntu 24.04 with GCC and runs the unit tests and the 10 family checks in five variants: x86-64 with AVX2, scalar and OpenBLAS; arm64 with NEON and OpenBLAS. All pass. The first run found two macOS-only assumptions that Mac builds could not show: CommonCrypto for the vocab cache hash (now a portable SHA-256) and `CMAKE_OSX_ARCHITECTURES` set on every platform (ggml then built ARM kernels on x86-64).
- **Windows, in CI (2026-12-11, LB-9 step one):** the same checks pass on Windows Server 2025 (x86-64: AVX2 and scalar with clang-cl, AVX2 with MSVC) and Windows 11 on arm64 (NEON with clang-cl). The operating-system code now lives in `src/lb_platform.*`: memory-mapped files (`CreateFileMapping`/`MapViewOfFile` on Windows), UTF-8 paths (converted to UTF-16 on Windows), atomic file replacement (`MoveFileEx`, since `rename` does not replace on Windows), and the cache folder (`%LOCALAPPDATA%\rokaiko\littlebit`). The tools carry a manifest that makes UTF-8 their code page, so command-line paths arrive as UTF-8. The kernel test reports the SIMD path, and CI fails a build that falls back to scalar unexpectedly.
- **Not yet checked:** CPU speed on Linux and Windows. **Next (LB-9 step two):** a Vulkan backend for GPUs on Windows (and Linux).

## Vulkan backend (LB-9 step two, 2026-12-11)
- **What:** `src/lb_vulkan.*` and the compute shaders in `src/vk/`, built with `-DLB_VULKAN=ON`. The forward pass mirrors the Metal backend: embedding lookup, then per layer RMSNorm, the factorized q/k/v projections (k and v written straight into the KV cache), q/k bias (qwen2), q/k norm with RoPE, attention, the output projection added to the residual, RMSNorm, gate and up, SwiGLU and down; then the final norm and lm_head.
- **Design:**
  - Shaders are GLSL compiled to SPIR-V at build time and embedded, so nothing is compiled when a model loads.
  - Buffers reach the kernels as device addresses in push constants (`bufferDeviceAddress`), so there are no descriptor sets to manage.
  - The Vulkan loader is opened at run time, so a Vulkan build has no link dependency on it.
  - Weights are uploaded once into a few device buffers, each within the device's allocation limit. On unified memory they are copied directly; otherwise through a 64 MB staging buffer.
- **Kernels:** the sign-matrix stages follow the Metal matrix-vector design. Each subgroup computes a few output rows, its lanes stride over the 32-bit sign words, and subgroup sums finish the dot products. Variants handle 1, 4 or 8 tokens per pass. The embedding and lm_head kernels dequantize BF16, Q8_0, Q4_K and Q6_K in the CPU's arithmetic order, so lookups are bit-identical to the CPU backend. Attention uses an online softmax over blocks of 64 keys. Independent dispatches (q/k/v, gate/up) share one barrier.
- **Checked (M5 through MoltenVK 1.4.2):**
  - `tests/lb_vulkan_test.cpp`: every kernel against the CPU kernels.
  - The 10 synthetic families from GGUF and safetensors against the float64 reference. They come out closer to it than the CPU backend: about 2e-6 of the logit standard deviation, against up to 2e-5.
  - A trained Qwen3-0.6B: logits within 3e-5 of the CPU backend.
  - The trained Qwen3-8B (Q4_K embeddings, Q6_K lm_head): the same greedy tokens as CPU and Metal, and WikiText-2 perplexity of 31.6119 at 512 tokens against 31.6113 on Metal.
- **CI:** the Linux x86-64 and arm64 jobs run the kernel test and the family checks on lavapipe (Mesa's CPU Vulkan driver). The Windows jobs build the backend; hosted runners have no Vulkan driver to run it.
- **Speed:** on the M5 through MoltenVK, Qwen3-0.6B decodes at about 106 tok/s (Metal: about 310) and Qwen3-8B at about 41 tok/s (Metal: about 86), after the fusion below. MoltenVK numbers are only a rough guide, since each barrier is costly there; tuning needs timings on Windows and Linux GPUs, with `ROKAIKO_LB_VULKAN_PROFILE=1`.
- **Tiled prefill (2026-12-11):** from 16 tokens on, prefill uses tiled kernels instead of the matrix-vector ones:
  - `binmm.comp` (sign stages 1 and 2): 64 rows x 64 tokens per workgroup. Each 32-bit sign word and the matching 32 x 64 activation slice go to shared memory; each thread accumulates 4 rows x 8 tokens with one multiply-add by +-1 per value.
  - `wmm.comp` (lm_head): 64 rows x 32 tokens, rows dequantized into shared memory 32 values at a time.
  - `attn_prefill.comp`: 16 queries per workgroup share each block of 16 keys and values in shared memory; four threads split a query's dimensions.

  Results agree with the CPU backend as before: on Qwen3-8B after a 375-token prompt, the log-sum-exp is within 5e-5 at every position and the top token matches at all 398 positions. Prefill speed on the M5 through MoltenVK:

  | Model, prompt | Before | Tiled | Metal |
  |---|---|---|---|
  | Qwen3-0.6B, 375 tokens | 451 tok/s | 1,736 tok/s | 4,985 tok/s |
  | Qwen3-0.6B, 667 tokens | 429 tok/s | 1,462 tok/s | 3,529 tok/s |
  | Qwen3-8B, 375 tokens | 73 tok/s | 199 tok/s | 666 tok/s |
  | Qwen3-8B, 667 tokens | 67 tok/s | 178 tok/s | 562 tok/s |

  Metal uses the M5's matrix units for prefill; the Vulkan sign stages run in FP32 at roughly half the GPU's FP32 peak, and they take about three quarters of prefill time.
- **Kernel fusion (2026-12-11):** a decode layer went from 13 GPU barriers to 10 (Qwen2: 14 to 10).
  - **RMSNorm in stage 1:** the norm weight is folded into the stage-1 input scales of q, k, v, gate and up when the model loads. Stage 1 then reads the raw residual and computes each token's 1/RMS from the activations it already reads: a subgroup sum in the matrix-vector kernel, a shared-memory sum in the tiled one.
  - **SwiGLU with gate and up stage 2:** one kernel (`binmv.comp`, STAGE 3) computes a gate row and an up row together and writes silu(gate) x up. It is used below 16 tokens when gate and up have the same shape; prefill keeps the separate SwiGLU kernel, because its cost there is compute, not barriers.
  - **Qwen2 q/k/v biases in stage 2.**

  The kernel test checks each fused path against the CPU kernels. On Qwen3-8B the logits still match the CPU backend (log-sum-exp within 5.5e-5, same top token at all 398 positions), and perplexity is unchanged. Decode after a short prompt on the M5 through MoltenVK went from about 67 to 106 tok/s on Qwen3-0.6B and from 37.6 to 40.6 tok/s on Qwen3-8B; prefill is unchanged.
- **Split-key decode attention (2026-12-11):** below 16 tokens, attention runs as `attn_split.comp` plus `attn_merge.comp`. A workgroup takes one KV head, one chunk of keys and one token, and computes all the query heads that share that KV head (up to 8), so each key and value is read once per group. Key reads are vectorized, two threads per key; values are read by dimension. The chunk size grows with the context so that about 256 workgroups run (at least 64 keys, at most 64 chunks). Each chunk writes its unnormalized output with its softmax max and sum, and the merge pass combines them. With a single chunk the kernel writes the final output itself, so short contexts pay no extra barrier. Shapes with more than 8 query heads per KV head, or head sizes that are not multiples of 8, keep the old kernel. The kernel test checks all three attention kernels against a float64 reference (up to 3,000 cached tokens). Decode on the M5 through MoltenVK:

  | Model, context | Before | Split-key | Metal |
  |---|---|---|---|
  | Qwen3-0.6B, 16 tokens | 97 tok/s | 97 tok/s | 318 tok/s |
  | Qwen3-0.6B, 667 tokens | 53 tok/s | 95 tok/s | 231 tok/s |
  | Qwen3-0.6B, 2,112 tokens | 25 tok/s | 74 tok/s | 144 tok/s |
  | Qwen3-8B, 16 tokens | 41 tok/s | 40 tok/s | 74 tok/s |
  | Qwen3-8B, 667 tokens | 27 tok/s | 37 tok/s | 68 tok/s |
  | Qwen3-8B, 2,112 tokens | 15 tok/s | 31 tok/s | 48 tok/s |

  The short-context numbers differ from the earlier fusion measurements because of run-to-run and thermal variation; this table was measured in one session.
- **Cooperative-matrix prefill (2026-12-11, opt-in, not yet run on a GPU):** `binmm_cm.comp` runs prefill sign stages 1 and 2 on matrix units through `VK_KHR_cooperative_matrix`, mirroring Metal's tensor path.
  - **Design:** 16x16x16 fragments, float16 inputs, float32 accumulation. Each sign word is expanded into a 64 x 32 float16 +-1 tile (exact), and the 32 x 32 activation slice is converted to float16. Stage 1 applies the input scale and, with RMSNorm fused, the per-token factor before converting, so raw residual values never meet float16's range. Output scales and biases are applied in float32.
  - **When it can run:** devices that list a 16x16x16 float16 x float16 -> float32 subgroup configuration, have subgroups of at most 64 lanes and have 24 KB of shared memory: NVIDIA (RTX 20 series and later), AMD (RDNA 3 and later) and Intel Arc drivers advertise the extension. Intel's 8x16x16 shape is not used yet.
  - **Opt-in:** `ROKAIKO_LB_VULKAN_COOPMAT=1`. Nothing available for development runs it: MoltenVK lacks the extension, and so does lavapipe in Mesa 25.2, which CI uses. So it stays off by default until it has been checked on a real GPU; `rokaiko-lb-run` reports the active path ("prefill kernels vulkan float32 (...)").
  - **Checked so far:** an emulated variant (`CM_EMULATE`, test-only, `ROKAIKO_LB_VULKAN_COOPMAT=emulate`) replaces only the three matrix operations (load, multiply-add, store) with plain GLSL that follows the extension's defined semantics. The staging, float16 conversion, fragment indexing and scaling are the same code. On the M5 and on lavapipe in CI, the emulated kernel passes the kernel test at 2e-3 relative (errors 3e-4, as on Metal's tensor path) and all families at the 2e-2 tolerance used for Metal's tensor path (about 0.2% of the logit spread). On Qwen3-8B it gives the same greedy tokens as the CPU, one top-token change in 398 positions (Metal's tensor path also has one), and perplexity 31.6128 against 31.6119 in float32. What remains unverified is the driver's own matrix operations; the kernel test and families check them automatically on a device that has the extension.
- **Next:** run the kernel test and families on a GPU with cooperative matrices (any NVIDIA RTX or AMD RDNA 3 machine: `LB_VULKAN=ON` build, `ctest -R lb_vulkan`, then `ROKAIKO_LB_VULKAN_COOPMAT=1` timings), then make it the default there; timings of the other kernels on real Windows GPUs.

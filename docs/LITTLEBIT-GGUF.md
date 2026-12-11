# LittleBit GGUF format (format versions 1 to 3)

_Status: versions 1 and 2 implemented (2026-12-04), version 3 (2026-12-10). Writer: `rokaiko-lb-convert`. Reader: `src/lb_gguf.cpp`._

This document defines how a LittleBit model is stored in a GGUF v3 file. It is the Rokaiko LB Engine's own specification. Anyone may implement it.

## Container
- **GGUF version 3**, little-endian, file extension `.gguf`.
- **`general.architecture` = `"littlebit"`.** Engines that don't know it fail with "unknown model architecture" instead of misreading the tensors.
- **Standard ggml tensor types only:**
  - `I32` (26): packed signs.
  - `BF16` (30): scales, norms, embeddings and lm_head, as in the source checkpoint.
  - `F32` (0): allowed for any vector.
  - Version 2 only, and only for `token_embd` and `output`: `Q8_0` (8), `Q4_K` (12) and `Q6_K` (14), in ggml's own block layouts (below).

  Neither version has custom types.
- **Versions.**
  - **Version 1:** `token_embd` and `output` are BF16.
  - **Version 2:** each of them may be BF16, Q8_0, Q4_K or Q6_K, independently. Everything else is unchanged.
  - **Version 3:** adds the `llama` and `qwen2` base architectures, tied embeddings, Llama 3 RoPE scaling, and `F16` (1) for any vector (scales, norms, biases). See "Version 3" below.
  - Writers use the lowest version that can hold the file: 1 when both are BF16, 2 when either is quantized, 3 when any version-3 feature is used. A reader must reject a quantized type in a version-1 file and a version-3 feature in an earlier one.
- **`general.alignment`:** 32 by default. Readers that map the file for GPU use need at least 16.

## Metadata keys
| Key | Type | Meaning |
| --- | --- | --- |
| `general.architecture` | string | `littlebit` |
| `general.name` | string | Model name |
| `general.type` | string | `model` |
| `general.alignment` | u32 | Data alignment (32) |
| `general.license` | string, optional | License of the weights, as given to the converter |
| `general.source.url` | string, optional | Where the source checkpoint came from |
| `littlebit.format_version` | u32 | `1` |
| `littlebit.base_architecture` | string | Architecture of the uncompressed model. `qwen3` is the only one in version 1 |
| `littlebit.residual` | bool | Every projection has a residual path (`_r` tensors). Must be `true` in version 1 |
| `littlebit.eff_bits` | f32, optional | Bits per weight of the projections, as reported by the source |
| `littlebit.vocab_size` | u32 | Rows of `token_embd` and `output` |
| `littlebit.block_count` | u32 | Transformer layers |
| `littlebit.context_length` | u32 | Training context length |
| `littlebit.embedding_length` | u32 | Hidden size |
| `littlebit.feed_forward_length` | u32 | MLP intermediate size |
| `littlebit.attention.head_count` | u32 | Query heads |
| `littlebit.attention.head_count_kv` | u32 | Key/value heads |
| `littlebit.attention.key_length` | u32 | Head dimension |
| `littlebit.attention.value_length` | u32 | Head dimension |
| `littlebit.rope.freq_base` | f32 | RoPE θ (rotate-half convention) |
| `littlebit.attention.layer_norm_rms_epsilon` | f32 | RMSNorm ε |
| `tokenizer.ggml.*`, `tokenizer.chat_template` | | Same keys and meaning as llama.cpp's GPT-2 BPE models (`model`, `pre`, `tokens`, `token_type`, `merges`, `bos/eos/padding_token_id`, `add_bos_token`) |

## Tensors
GGUF lists dimensions innermost first (`ne[0]` is the contiguous one). Shapes below are written as GGUF `ne`. The bytes are row-major, exactly as in the source safetensors.

| Name | Type | `ne` |
| --- | --- | --- |
| `token_embd.weight` | BF16 (version 2: or Q8_0, Q4_K, Q6_K) | `[embedding_length, vocab_size]` |
| `output.weight` | BF16 (version 2: or Q8_0, Q4_K, Q6_K) | `[embedding_length, vocab_size]` |
| `output_norm.weight` | BF16 | `[embedding_length]` |
| `blk.N.attn_norm.weight`, `blk.N.ffn_norm.weight` | BF16 | `[embedding_length]` |
| `blk.N.attn_q_norm.weight`, `blk.N.attn_k_norm.weight` | BF16 | `[key_length]` |
| `blk.N.P.lb_u` | I32 | `[ceil(r/32), d_out]` |
| `blk.N.P.lb_v` | I32 | `[d_in/32, r]` |
| `blk.N.P.lb_u1` | BF16 | `[d_out]` |
| `blk.N.P.lb_u2`, `blk.N.P.lb_v1` | BF16 | `[r]` |
| `blk.N.P.lb_v2` | BF16 | `[d_in]` |
| Same six names with suffix `_r` (`lb_u_r` …) | | Residual path, same shapes |

**Projections `P`:**

| `P` | `d_out` × `d_in` |
| --- | --- |
| `attn_q` | `head_count·key_length` × `embedding_length` |
| `attn_k`, `attn_v` | `head_count_kv·key_length` × `embedding_length` |
| `attn_output` | `embedding_length` × `head_count·key_length` |
| `ffn_gate`, `ffn_up` | `feed_forward_length` × `embedding_length` |
| `ffn_down` | `embedding_length` × `feed_forward_length` |

**The rank `r`** of each projection is `ne[0]` of its `lb_u2`, and both paths must agree on it. `d_in` must be a multiple of 32.

**Bit packing** follows `docs/LITTLEBIT.md`:
- Each row of `lb_u` and `lb_v` is a sequence of uint32 words.
- Column `k` is bit `k % 32` of word `k / 32`, least significant bit first.
- Bit 1 means −1, bit 0 means +1, and padding bits are 0.

## Version 3: more base architectures (LB-7)
| Key | Type | Meaning |
| --- | --- | --- |
| `littlebit.base_architecture` | string | `qwen3`, `llama` or `qwen2` (only `qwen3` before version 3) |
| `littlebit.tied_embeddings` | bool, optional | `true`: there is no `output.weight`; lm_head is `token_embd.weight` |
| `littlebit.rope.scaling.type` | string, optional | `llama3` is the only value |
| `littlebit.rope.scaling.factor`, `.low_freq_factor`, `.high_freq_factor` | f32 | Llama 3 scaling parameters (Hugging Face `rope_scaling`) |
| `littlebit.rope.scaling.original_context_length` | u32 | Hugging Face `original_max_position_embeddings` |

What each base architecture means outside the LittleBit projections:

| `base_architecture` | q/k norms | q/k/v biases | Examples |
| --- | --- | --- | --- |
| `qwen3` | `attn_q_norm`, `attn_k_norm` required | none | Qwen3 dense |
| `llama` | none (must be absent) | none | Llama 3.x, SmolLM2, Mistral without sliding window |
| `qwen2` | none | `blk.N.attn_q.bias` `[q_dim]`, `attn_k.bias` and `attn_v.bias` `[kv_dim]`, required | Qwen2, Qwen2.5 |

All three use RMSNorm, rotate-half RoPE over the whole head (Hugging Face layout, so q/k weights are not permuted as in llama.cpp's own `llama` GGUFs), grouped-query causal attention and a SwiGLU MLP. Biases are added after the projection and before RoPE. With Llama 3 scaling, each RoPE inverse frequency `f` with wavelength `λ = 2π/f` becomes `f` if `λ < orig/high`, `f/factor` if `λ > orig/low`, and `(1−s)·f/factor + s·f` with `s = (orig/λ − low)/(high − low)` in between.

A tied model has one matrix for both roles; `rokaiko-lb-convert` gives it the output type (`--output-type`, Q6_K by default), the more precise of the two.

**LittleBit-2** (arXiv:2603.00042) models need nothing new: LittleBit-2 changes only the initialization before training, and its inference computation is the one above. Its exports may store the scale vectors as F16 or F32 and with non-negative values; readers take the stored values and signs as they are.

**Tokenizer pre-tokenizer.** `tokenizer.ggml.pre` is chosen from the HF `pre_tokenizer`: `qwen2` (single-digit `\p{N}` split), `llama-bpe` (`\p{N}{1,3}`), or `smollm` (individual digits plus GPT-2 byte level). Any other tokenizer is refused by the converter rather than guessed.

## Quantized embeddings and lm_head (version 2)
Rows are quantized independently, in blocks along `embedding_length`, which must be a multiple of the block size. The layouts are ggml's (`ggml-common.h`), so `gguf-py` and llama.cpp's GGUF reader understand these tensors. Values are little-endian; `fp16` is IEEE half precision.

| Type | Values per block | Bytes per block | Bits per weight | Block layout | Value |
| --- | --- | --- | --- | --- | --- |
| `Q8_0` | 32 | 34 | 8.5 | `fp16 d`, `int8 q[32]` | `d · q` |
| `Q6_K` | 256 | 210 | 6.5625 | `u8 ql[128]` (low 4 bits), `u8 qh[64]` (high 2 bits), `int8 sc[16]`, `fp16 d` | `d · sc[j] · (q − 32)`, 16 sub-blocks of 16 |
| `Q4_K` | 256 | 144 | 4.5 | `fp16 d`, `fp16 dmin`, `u8 scales[12]` (6-bit scale and min per sub-block), `u8 q[128]` (4 bits) | `d · sc[j] · q − dmin · m[j]`, 8 sub-blocks of 32 |

The exact bit packing of `Q6_K` and `Q4_K` is ggml's `dequantize_row_q6_K` and `dequantize_row_q4_K` (with `get_scale_min_k4`). The engine's dequantizer (`src/lb_quant.cpp`) is tested to give bit-identical results.

## Computation
For input `x` (length `d_in`), each path computes:

```
y = u1 ⊙ (U · ((v1 ⊙ u2) ⊙ (V · (v2 ⊙ x))))
```

`U` is the d_out × r sign matrix from `lb_u`, and `V` is the r × d_in sign matrix from `lb_v`. The projection's output is the main path plus the `_r` path. Scales are used with their stored signs. Everything else is the base architecture (`qwen3`: RMSNorm, per-head q/k RMSNorm, rotate-half RoPE, grouped-query causal attention, SwiGLU, untied lm_head).

## Mapping from the LittleBit safetensors checkpoint
| safetensors (`model.layers.N.…`) | GGUF |
| --- | --- |
| `self_attn.q_proj` / `k_proj` / `v_proj` / `o_proj` | `blk.N.attn_q` / `attn_k` / `attn_v` / `attn_output` |
| `mlp.gate_proj` / `up_proj` / `down_proj` | `blk.N.ffn_gate` / `ffn_up` / `ffn_down` |
| `.U_packed`, `.V_packed`, `.u1`, `.u2`, `.v1`, `.v2` (and `_R` versions) | `.lb_u`, `.lb_v`, `.lb_u1`, `.lb_u2`, `.lb_v1`, `.lb_v2` (and `_r` versions) |
| `input_layernorm` / `post_attention_layernorm` | `blk.N.attn_norm` / `ffn_norm` |
| `self_attn.q_norm` / `k_norm` | `blk.N.attn_q_norm` / `attn_k_norm` |
| `model.embed_tokens`, `model.norm`, `lm_head` | `token_embd`, `output_norm`, `output` (quantized when the converter is given `--embd-type` or `--output-type`) |

The `U_shape`, `V_shape` and `_split_dim_final` I64 tensors are not stored, because the tensor shapes carry them. The scale vectors' `[1, n]` shape becomes `[n]`.

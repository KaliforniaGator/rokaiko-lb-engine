# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""Write a vocab-only GGUF (Qwen3 tokenizer + chat template) for the LittleBit engine.

llama.cpp's tokenizer and chat-template code are reused by loading this file
with vocab_only. Only the tokenizer and the model's own hyperparameters go
in; there are no tensors. The token typing follows llama.cpp's GPT-2 BPE
conversion rules: special added tokens and tokens that look like <|...|> are
CONTROL, other added tokens are USER_DEFINED, and ids past the tokenizer up to
vocab_size are UNUSED [PADn].

Usage: python3 -I scripts/make_vocab_gguf.py <hf_model_dir> <out.gguf>
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

# GGUF v3 value types.
U32, I32, F32, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5
ALIGN = 32


def _s(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, vtype: int, value) -> bytes:
    out = _s(key) + struct.pack("<I", vtype)
    if vtype == STR:
        return out + _s(value)
    if vtype == U32:
        return out + struct.pack("<I", value)
    if vtype == I32:
        return out + struct.pack("<i", value)
    if vtype == F32:
        return out + struct.pack("<f", value)
    if vtype == BOOL:
        return out + struct.pack("<?", value)
    raise ValueError(vtype)


def _arr(key: str, etype: int, values: list) -> bytes:
    out = _s(key) + struct.pack("<IIQ", ARR, etype, len(values))
    if etype == STR:
        return out + b"".join(_s(v) for v in values)
    if etype == I32:
        return out + struct.pack(f"<{len(values)}i", *values)
    raise ValueError(etype)


def looks_special(t: str) -> bool:
    return (t.startswith("<|") and t.endswith("|>")) or t in ("<pad>", "<mask>")


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((src / "config.json").read_text())
    tok = json.loads((src / "tokenizer.json").read_text())
    tcfg = json.loads((src / "tokenizer_config.json").read_text())
    if tok["model"]["type"] != "BPE" or cfg["model_type"] != "qwen3":
        raise SystemExit("expected a Qwen3 BPE tokenizer")

    vocab: dict[str, int] = dict(tok["model"]["vocab"])
    added = {a["id"]: a for a in tok["added_tokens"]}
    for i, a in added.items():
        vocab[a["content"]] = i
    n = cfg["vocab_size"]
    rev = {i: t for t, i in vocab.items()}
    if len(rev) != len(vocab) or max(rev) >= n:
        raise SystemExit("token ids are not unique or exceed vocab_size")

    tokens, types = [], []
    for i in range(n):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
        elif i in added:
            tokens.append(rev[i])
            types.append(CONTROL if added[i]["special"] or looks_special(rev[i]) else USER_DEFINED)
        else:
            tokens.append(rev[i])
            types.append(NORMAL)

    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    eos = vocab[tcfg["eos_token"]]
    pad = vocab[tcfg["pad_token"]]

    kvs = [
        _kv("general.architecture", STR, "qwen3"),
        _kv("general.type", STR, "vocab"),
        _kv("general.name", STR, "littlebit-qwen3-8b-0.55bpw tokenizer"),
        _kv("general.alignment", U32, ALIGN),
        _kv("qwen3.block_count", U32, cfg["num_hidden_layers"]),
        _kv("qwen3.context_length", U32, cfg["max_position_embeddings"]),
        _kv("qwen3.embedding_length", U32, cfg["hidden_size"]),
        _kv("qwen3.feed_forward_length", U32, cfg["intermediate_size"]),
        _kv("qwen3.attention.head_count", U32, cfg["num_attention_heads"]),
        _kv("qwen3.attention.head_count_kv", U32, cfg["num_key_value_heads"]),
        _kv("qwen3.attention.key_length", U32, cfg["head_dim"]),
        _kv("qwen3.attention.value_length", U32, cfg["head_dim"]),
        _kv("qwen3.rope.freq_base", F32, float(cfg["rope_theta"])),
        _kv("qwen3.attention.layer_norm_rms_epsilon", F32, float(cfg["rms_norm_eps"])),
        _kv("tokenizer.ggml.model", STR, "gpt2"),
        _kv("tokenizer.ggml.pre", STR, "qwen2"),
        _arr("tokenizer.ggml.tokens", STR, tokens),
        _arr("tokenizer.ggml.token_type", I32, types),
        _arr("tokenizer.ggml.merges", STR, merges),
        _kv("tokenizer.ggml.eos_token_id", U32, eos),
        _kv("tokenizer.ggml.padding_token_id", U32, pad),
        _kv("tokenizer.ggml.bos_token_id", U32, cfg["bos_token_id"]),
        _kv("tokenizer.ggml.add_bos_token", BOOL, bool(tcfg.get("add_bos_token", False))),
        _kv("tokenizer.chat_template", STR, tcfg["chat_template"]),
    ]
    body = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
    body += b"\0" * ((-len(body)) % ALIGN)
    out.write_bytes(body)
    print(f"wrote {out}: {n} tokens ({types.count(CONTROL)} control, {types.count(USER_DEFINED)} user-defined, "
          f"{types.count(UNUSED)} unused), {len(merges)} merges, eos={eos} pad={pad}")


if __name__ == "__main__":
    main()

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Minimal GGUF v3 reader and writer for the LittleBit engine (LB-3).
//
// The format of a LittleBit model in GGUF is specified in
// docs/LITTLEBIT-GGUF.md. The reader maps the whole file (page-aligned, so the
// Metal backend can wrap it without a copy), bounds-checks every key and
// tensor, and accepts the tensor types the format allows: F32, I32, BF16, plus
// Q8_0, Q4_K and Q6_K (format version 2, token_embd and output only).
// llama.cpp's own gguf code is not used, so this library stays independent
// of it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "lb_safetensors.hpp"  // Tensor

namespace rokaiko::lb {

// GGUF metadata value types.
enum GgufType : uint32_t {
    GGUF_U8 = 0, GGUF_I8, GGUF_U16, GGUF_I16, GGUF_U32, GGUF_I32, GGUF_F32,
    GGUF_BOOL, GGUF_STR, GGUF_ARR, GGUF_U64, GGUF_I64, GGUF_F64,
};

// ggml tensor types for vectors and packed signs (F16 from format version 3).
constexpr uint32_t GGML_TYPE_F32_ID = 0, GGML_TYPE_F16_ID = 1, GGML_TYPE_I32_ID = 26, GGML_TYPE_BF16_ID = 30;

struct GgufKV {
    std::string     key;
    uint32_t        type     = 0;
    uint32_t        arr_type = 0;  // element type when type == GGUF_ARR
    uint64_t        arr_n    = 0;
    const uint8_t * raw      = nullptr;  // the value's bytes after the type field, verbatim
    size_t          raw_size = 0;
};

class Gguf {
  public:
    Gguf() = default;
    ~Gguf();
    Gguf(const Gguf &)             = delete;
    Gguf & operator=(const Gguf &) = delete;

    bool open(const std::string & path, std::string & err);

    const GgufKV *              kv(const std::string & key) const;
    const std::vector<GgufKV> & kvs() const { return kvs_; }
    // Typed getters throw std::runtime_error naming the key if it is missing or of another type.
    std::string                 str(const std::string & key) const;
    uint32_t                    u32(const std::string & key) const;
    float                       f32(const std::string & key) const;
    bool                        boolean(const std::string & key) const;

    // Tensor shapes are row-major (GGUF ne reversed) and dtypes are "F32", "F16", "I32", "BF16",
    // "Q8_0", "Q4_K" or "Q6_K",
    // so the same lookups work as for safetensors.
    const Tensor * find(const std::string & name) const;
    const Tensor & get(const std::string & name, const std::string & dtype, std::vector<int64_t> shape) const;
    const std::map<std::string, Tensor> & tensors() const { return tensors_; }

    const void * map_base() const { return map_; }
    size_t       map_size() const { return size_; }
    uint32_t     alignment() const { return alignment_; }

  private:
    void *                        map_ = nullptr;
    size_t                        size_ = 0;
    uint32_t                      alignment_ = 32;
    std::vector<GgufKV>           kvs_;
    std::map<std::string, size_t> kv_index_;
    std::map<std::string, Tensor> tensors_;
};

// Builds a GGUF v3 file. Tensor data is referenced, not copied, until write().
class GgufWriter {
  public:
    explicit GgufWriter(uint32_t alignment = 32) : alignment_(alignment) {}

    void str(const std::string & key, const std::string & v);
    void u32(const std::string & key, uint32_t v);
    void f32(const std::string & key, float v);
    void boolean(const std::string & key, bool v);
    void arr_str(const std::string & key, const std::vector<std::string> & v);
    void arr_i32(const std::string & key, const std::vector<int32_t> & v);
    void copy(const GgufKV & kv);  // a key exactly as read from another file

    // ne is innermost first, as GGUF stores it.
    void tensor(const std::string & name, uint32_t ggml_type, const std::vector<int64_t> & ne, const void * data,
                size_t nbytes);

    // Header, keys, tensor infos and padding: the whole file when there are no tensors.
    std::vector<uint8_t> header() const;
    // Writes to path + ".tmp" and renames, so a failed write leaves no partial file.
    bool write(const std::string & path, std::string & err) const;

  private:
    struct TensorEntry {
        std::string          name;
        uint32_t             type;
        std::vector<int64_t> ne;
        const void *         data;
        size_t               nbytes;
    };
    uint32_t                 alignment_;
    uint64_t                 n_kv_ = 0;
    std::vector<uint8_t>     kv_bytes_;
    std::vector<TensorEntry> tensors_;
};

// Vocab-only GGUF tagged with the model's base architecture (qwen3, llama, qwen2), built from a LittleBit model's tokenizer.* keys
// and hyperparameters, so llama.cpp's tokenizer and chat-template code can load it
// (llama.cpp refuses the `littlebit` architecture even for vocab-only loads).
std::vector<uint8_t> vocab_gguf_bytes(const Gguf & model);

// Writes vocab_gguf_bytes(model) to <cache_dir>/vocab-<sha256 of the bytes>.gguf
// unless it is already there, and returns that path ("" and err on failure).
std::string ensure_vocab_cache(const Gguf & model, const std::string & cache_dir, std::string & err);

// ~/Library/Caches/rokaiko/littlebit on macOS; elsewhere $XDG_CACHE_HOME/rokaiko/littlebit
// or ~/.cache/rokaiko/littlebit. Uses $HOME, or the password database when
// HOME is unset (for example when a host app starts it with a minimal environment).
std::string default_cache_dir();

// Reads only the GGUF header and metadata keys of path and returns the value of
// general.architecture ("" if the key is absent). Tensor types are not checked,
// so this works for any GGUF (llama.cpp models included). false and err if the
// file is not a readable GGUF v2/v3 file.
bool gguf_architecture(const std::string & path, std::string & arch, std::string & err);

}  // namespace rokaiko::lb

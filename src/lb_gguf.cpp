// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#include "lb_gguf.hpp"
#include "lb_platform.hpp"
#include "lb_quant.hpp"
#include "lb_sha256.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace rokaiko::lb {

namespace {

size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_U8: case GGUF_I8: case GGUF_BOOL: return 1;
        case GGUF_U16: case GGUF_I16: return 2;
        case GGUF_U32: case GGUF_I32: case GGUF_F32: return 4;
        case GGUF_U64: case GGUF_I64: case GGUF_F64: return 8;
        default: return 0;
    }
}

// Bounds-checked cursor over the mapped file; every read throws on overrun.
struct Cursor {
    const uint8_t * base;
    size_t          size, pos = 0;

    const uint8_t * take(uint64_t n) {
        if (n > size - pos) throw std::runtime_error("truncated GGUF file");
        const uint8_t * p = base + pos;
        pos += static_cast<size_t>(n);
        return p;
    }
    template <class T> T get() {
        T v;
        std::memcpy(&v, take(sizeof(T)), sizeof(T));
        return v;
    }
    std::string string() {
        const uint64_t n = get<uint64_t>();
        if (n > (1u << 30)) throw std::runtime_error("GGUF string too long");
        const uint8_t * p = take(n);
        return std::string(reinterpret_cast<const char *>(p), static_cast<size_t>(n));
    }
    void skip_value(uint32_t t) {
        if (t == GGUF_STR) {
            string();
            return;
        }
        const size_t s = scalar_size(t);
        if (s == 0) throw std::runtime_error("invalid GGUF value type " + std::to_string(t));
        take(s);
    }
};

void put(std::vector<uint8_t> & b, const void * p, size_t n) {
    const auto * c = static_cast<const uint8_t *>(p);
    b.insert(b.end(), c, c + n);
}
template <class T> void put(std::vector<uint8_t> & b, T v) { put(b, &v, sizeof v); }
void put_str(std::vector<uint8_t> & b, const std::string & s) {
    put<uint64_t>(b, s.size());
    put(b, s.data(), s.size());
}

uint64_t pad_to(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

std::string shape_str(const std::vector<int64_t> & s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); i++) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}

}  // namespace

// ------------------------------------------------------------------ reader

bool Gguf::open(const std::string & path, std::string & err) {
    if (!file_.open(path, err)) return false;
    const size_t fsize = file_.size();
    if (fsize < 24) {
        file_.close();
        err = "not a GGUF file (too small): " + path;
        return false;
    }
    try {
        Cursor c{static_cast<const uint8_t *>(file_.data()), fsize};
        if (std::memcmp(c.take(4), "GGUF", 4) != 0) throw std::runtime_error("missing GGUF magic");
        const uint32_t version = c.get<uint32_t>();
        if (version != 3) throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
        const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
        if (n_tensors > (1u << 24) || n_kv > (1u << 20)) throw std::runtime_error("implausible GGUF counts");
        for (uint64_t i = 0; i < n_kv; i++) {
            GgufKV kv;
            kv.key  = c.string();
            kv.type = c.get<uint32_t>();
            const size_t start = c.pos;
            if (kv.type == GGUF_ARR) {
                kv.arr_type = c.get<uint32_t>();
                kv.arr_n    = c.get<uint64_t>();
                if (kv.arr_type == GGUF_ARR) throw std::runtime_error("nested GGUF arrays are not supported");
                if (kv.arr_type == GGUF_STR) {
                    for (uint64_t j = 0; j < kv.arr_n; j++) c.string();
                } else {
                    const size_t s = scalar_size(kv.arr_type);
                    if (s == 0 || kv.arr_n > (fsize / s)) throw std::runtime_error("invalid GGUF array: " + kv.key);
                    c.take(kv.arr_n * s);
                }
            } else {
                c.skip_value(kv.type);
            }
            kv.raw      = c.base + start;
            kv.raw_size = c.pos - start;
            if (!kv_index_.emplace(kv.key, kvs_.size()).second) throw std::runtime_error("duplicate key " + kv.key);
            kvs_.push_back(std::move(kv));
        }
        if (const GgufKV * a = kv("general.alignment")) {
            if (a->type != GGUF_U32) throw std::runtime_error("general.alignment is not u32");
            std::memcpy(&alignment_, a->raw, 4);
            if (alignment_ == 0 || (alignment_ & (alignment_ - 1))) throw std::runtime_error("alignment not a power of 2");
        }
        struct Info {
            std::string          name;
            std::vector<int64_t> ne;
            uint32_t             type;
            uint64_t             offset;
        };
        std::vector<Info> infos;
        for (uint64_t i = 0; i < n_tensors; i++) {
            Info in;
            in.name          = c.string();
            const uint32_t nd = c.get<uint32_t>();
            if (nd == 0 || nd > 4) throw std::runtime_error("tensor " + in.name + ": bad dimension count");
            for (uint32_t d = 0; d < nd; d++) {
                const uint64_t ne = c.get<uint64_t>();
                if (ne == 0 || ne > (uint64_t(1) << 40)) throw std::runtime_error("tensor " + in.name + ": bad extent");
                in.ne.push_back(static_cast<int64_t>(ne));
            }
            in.type   = c.get<uint32_t>();
            in.offset = c.get<uint64_t>();
            infos.push_back(std::move(in));
        }
        const uint64_t data = pad_to(c.pos, alignment_);
        for (const Info & in : infos) {
            Tensor t;
            size_t es = 0;
            WType  qt = WType::BF16;
            if (in.type == GGML_TYPE_F32_ID) t.dtype = "F32", es = 4;
            else if (in.type == GGML_TYPE_F16_ID) t.dtype = "F16", es = 2;
            else if (in.type == GGML_TYPE_I32_ID) t.dtype = "I32", es = 4;
            else if (in.type == GGML_TYPE_BF16_ID) t.dtype = "BF16", es = 2;
            else if (in.type == GGML_TYPE_Q8_0_ID) qt = WType::Q8_0;
            else if (in.type == GGML_TYPE_Q4_K_ID) qt = WType::Q4_K;
            else if (in.type == GGML_TYPE_Q6_K_ID) qt = WType::Q6_K;
            else throw std::runtime_error("tensor " + in.name + ": ggml type " + std::to_string(in.type) +
                                          " is not allowed in a LittleBit GGUF");
            t.shape.assign(in.ne.rbegin(), in.ne.rend());  // row-major
            if (es) t.nbytes = static_cast<size_t>(t.numel()) * es;
            else {  // block-quantized: ne[0] is the row length
                t.dtype = wtype_name(qt);
                if (in.ne[0] % wtype_block(qt))
                    throw std::runtime_error("tensor " + in.name + ": row length is not a multiple of the block");
                t.nbytes = static_cast<size_t>(t.numel() / in.ne[0]) * wtype_row_bytes(qt, in.ne[0]);
            }
            if (in.offset % alignment_) throw std::runtime_error("tensor " + in.name + ": misaligned data");
            if (data > fsize || in.offset > fsize - data || t.nbytes > fsize - data - in.offset)
                throw std::runtime_error("tensor " + in.name + ": data past end of file");
            t.data = c.base + data + in.offset;
            if (!tensors_.emplace(in.name, std::move(t)).second) throw std::runtime_error("duplicate tensor " + in.name);
        }
    } catch (const std::exception & e) {
        err = path + ": " + e.what();
        return false;
    }
    return true;
}

const GgufKV * Gguf::kv(const std::string & key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &kvs_[it->second];
}

namespace {
const GgufKV & need(const Gguf & g, const std::string & key, uint32_t type) {
    const GgufKV * kv = g.kv(key);
    if (!kv) throw std::runtime_error("missing GGUF key " + key);
    if (kv->type != type) throw std::runtime_error("GGUF key " + key + " has the wrong type");
    return *kv;
}
}  // namespace

std::string Gguf::str(const std::string & key) const {
    const GgufKV & kv = need(*this, key, GGUF_STR);
    return std::string(reinterpret_cast<const char *>(kv.raw + 8), kv.raw_size - 8);
}

uint32_t Gguf::u32(const std::string & key) const {
    uint32_t v;
    std::memcpy(&v, need(*this, key, GGUF_U32).raw, 4);
    return v;
}

float Gguf::f32(const std::string & key) const {
    float v;
    std::memcpy(&v, need(*this, key, GGUF_F32).raw, 4);
    return v;
}

bool Gguf::boolean(const std::string & key) const { return need(*this, key, GGUF_BOOL).raw[0] != 0; }

const Tensor * Gguf::find(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const Tensor & Gguf::get(const std::string & name, const std::string & dtype, std::vector<int64_t> shape) const {
    const Tensor * t = find(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    if (t->dtype != dtype || t->shape != shape)
        throw std::runtime_error("tensor " + name + " is " + t->dtype + shape_str(t->shape) + ", expected " + dtype +
                                 shape_str(shape));
    return *t;
}

// ------------------------------------------------------------------ writer

void GgufWriter::str(const std::string & key, const std::string & v) {
    put_str(kv_bytes_, key);
    put<uint32_t>(kv_bytes_, GGUF_STR);
    put_str(kv_bytes_, v);
    n_kv_++;
}

void GgufWriter::u32(const std::string & key, uint32_t v) {
    put_str(kv_bytes_, key);
    put<uint32_t>(kv_bytes_, GGUF_U32);
    put(kv_bytes_, v);
    n_kv_++;
}

void GgufWriter::f32(const std::string & key, float v) {
    put_str(kv_bytes_, key);
    put<uint32_t>(kv_bytes_, GGUF_F32);
    put(kv_bytes_, v);
    n_kv_++;
}

void GgufWriter::boolean(const std::string & key, bool v) {
    put_str(kv_bytes_, key);
    put<uint32_t>(kv_bytes_, GGUF_BOOL);
    put<uint8_t>(kv_bytes_, v ? 1 : 0);
    n_kv_++;
}

void GgufWriter::arr_str(const std::string & key, const std::vector<std::string> & v) {
    put_str(kv_bytes_, key);
    put<uint32_t>(kv_bytes_, GGUF_ARR);
    put<uint32_t>(kv_bytes_, GGUF_STR);
    put<uint64_t>(kv_bytes_, v.size());
    for (const auto & s : v) put_str(kv_bytes_, s);
    n_kv_++;
}

void GgufWriter::arr_i32(const std::string & key, const std::vector<int32_t> & v) {
    put_str(kv_bytes_, key);
    put<uint32_t>(kv_bytes_, GGUF_ARR);
    put<uint32_t>(kv_bytes_, GGUF_I32);
    put<uint64_t>(kv_bytes_, v.size());
    put(kv_bytes_, v.data(), v.size() * 4);
    n_kv_++;
}

void GgufWriter::copy(const GgufKV & kv) {
    put_str(kv_bytes_, kv.key);
    put<uint32_t>(kv_bytes_, kv.type);
    put(kv_bytes_, kv.raw, kv.raw_size);
    n_kv_++;
}

void GgufWriter::tensor(const std::string & name, uint32_t ggml_type, const std::vector<int64_t> & ne,
                        const void * data, size_t nbytes) {
    tensors_.push_back({name, ggml_type, ne, data, nbytes});
}

std::vector<uint8_t> GgufWriter::header() const {
    std::vector<uint8_t> b;
    put(b, "GGUF", 4);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, tensors_.size());
    put<uint64_t>(b, n_kv_);
    put(b, kv_bytes_.data(), kv_bytes_.size());
    uint64_t off = 0;
    for (const auto & t : tensors_) {
        put_str(b, t.name);
        put<uint32_t>(b, static_cast<uint32_t>(t.ne.size()));
        for (int64_t e : t.ne) put<uint64_t>(b, static_cast<uint64_t>(e));
        put<uint32_t>(b, t.type);
        put<uint64_t>(b, off);
        off = pad_to(off + t.nbytes, alignment_);
    }
    b.resize(pad_to(b.size(), alignment_), 0);
    return b;
}

bool GgufWriter::write(const std::string & path, std::string & err) const {
    const std::string tmp = path + ".tmp";
    FILE *            f   = fopen_utf8(tmp, "wb");
    if (!f) {
        err = "cannot write " + tmp + ": " + std::strerror(errno);
        return false;
    }
    bool       ok  = true;
    const auto hdr = header();
    ok             = ok && std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    static const uint8_t zeros[4096] = {};
    for (const auto & t : tensors_) {
        if (!ok) break;
        ok             = std::fwrite(t.data, 1, t.nbytes, f) == t.nbytes;
        size_t padding = static_cast<size_t>(pad_to(t.nbytes, alignment_) - t.nbytes);
        if (ok && padding) ok = std::fwrite(zeros, 1, padding, f) == padding;
    }
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) err = "write failed for " + path + ": " + std::strerror(errno);
    if (!ok || !replace_file(tmp, path, err)) {
        std::error_code ec;
        std::filesystem::remove(u8path(tmp), ec);
        return false;
    }
    return true;
}

// ------------------------------------------------------------ vocab cache

std::vector<uint8_t> vocab_gguf_bytes(const Gguf & m) {
    if (m.str("general.architecture") != "littlebit") throw std::runtime_error("not a LittleBit GGUF");
    const std::string base = m.str("littlebit.base_architecture");
    if (base != "qwen3" && base != "llama" && base != "qwen2")
        throw std::runtime_error("unsupported base architecture " + base);
    GgufWriter w;
    w.str("general.architecture", base);
    w.str("general.type", "vocab");
    w.str("general.name", (m.kv("general.name") ? m.str("general.name") : std::string("littlebit")) + " tokenizer");
    w.u32("general.alignment", 32);
    for (const char * k : {"block_count", "context_length", "embedding_length", "feed_forward_length",
                           "attention.head_count", "attention.head_count_kv", "attention.key_length",
                           "attention.value_length"})
        w.u32(base + "." + k, m.u32(std::string("littlebit.") + k));
    w.f32(base + ".rope.freq_base", m.f32("littlebit.rope.freq_base"));
    w.f32(base + ".attention.layer_norm_rms_epsilon", m.f32("littlebit.attention.layer_norm_rms_epsilon"));
    bool has_tokens = false;
    for (const GgufKV & kv : m.kvs())
        if (kv.key.rfind("tokenizer.", 0) == 0) {
            w.copy(kv);
            has_tokens = has_tokens || kv.key == "tokenizer.ggml.tokens";
        }
    if (!has_tokens) throw std::runtime_error("the model has no embedded tokenizer");
    return w.header();
}

std::string default_cache_dir() {
    return (u8path(user_cache_root()) / "rokaiko" / "littlebit").u8string();
}

bool gguf_architecture(const std::string & path, std::string & arch, std::string & err) {
    arch.clear();
    MappedFile file;
    if (!file.open(path, err)) return false;
    const size_t size = file.size();
    if (size < 24) {
        err = "not a GGUF file (too small)";
        return false;
    }
    bool ok = true;
    try {
        Cursor c{static_cast<const uint8_t *>(file.data()), size};
        if (std::memcmp(c.take(4), "GGUF", 4) != 0) throw std::runtime_error("missing GGUF magic");
        const uint32_t version = c.get<uint32_t>();
        if (version != 2 && version != 3) throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
        c.get<uint64_t>();  // tensor count
        const uint64_t n_kv = c.get<uint64_t>();
        if (n_kv > (1u << 20)) throw std::runtime_error("implausible GGUF key count");
        for (uint64_t i = 0; i < n_kv; i++) {
            const std::string key  = c.string();
            const uint32_t    type = c.get<uint32_t>();
            if (key == "general.architecture") {
                if (type != GGUF_STR) throw std::runtime_error("general.architecture is not a string");
                arch = c.string();
                break;
            }
            if (type == GGUF_ARR) {
                const uint32_t at = c.get<uint32_t>();
                const uint64_t n  = c.get<uint64_t>();
                if (at == GGUF_STR) {
                    for (uint64_t j = 0; j < n; j++) c.string();
                } else {
                    const size_t s = scalar_size(at);
                    if (s == 0 || n > size / s) throw std::runtime_error("invalid GGUF array: " + key);
                    c.take(n * s);
                }
            } else {
                c.skip_value(type);
            }
        }
    } catch (const std::exception & e) {
        err = e.what();
        ok  = false;
    }
    return ok;
}

std::string ensure_vocab_cache(const Gguf & m, const std::string & dir, std::string & err) {
    std::vector<uint8_t> bytes;
    try {
        bytes = vocab_gguf_bytes(m);
    } catch (const std::exception & e) {
        err = e.what();
        return "";
    }
    const std::string path =
        (u8path(dir) / ("vocab-" + lb::sha256_hex(bytes.data(), bytes.size()) + ".gguf")).u8string();
    if (file_has_size(path, bytes.size())) return path;
    if (!make_dirs(dir, err)) return "";
    const std::string tmp = path + ".tmp";
    FILE *            f   = fopen_utf8(tmp, "wb");
    bool              ok  = f != nullptr;
    if (ok) {
        ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        ok = (std::fclose(f) == 0) && ok;
    }
    if (!ok) err = "cannot write " + path + ": " + std::strerror(errno);
    if (!ok || !replace_file(tmp, path, err)) {
        std::error_code ec;
        std::filesystem::remove(u8path(tmp), ec);
        return "";
    }
    return path;
}

}  // namespace rokaiko::lb

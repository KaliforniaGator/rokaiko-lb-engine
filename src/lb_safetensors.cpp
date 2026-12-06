// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#include "lb_safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace rokaiko::lb {

namespace {
size_t dtype_size(const std::string & d) {
    if (d == "BF16" || d == "F16" || d == "I16") return 2;
    if (d == "F32" || d == "I32") return 4;
    if (d == "F64" || d == "I64") return 8;
    if (d == "I8" || d == "U8" || d == "BOOL") return 1;
    return 0;
}

std::string shape_str(const std::vector<int64_t> & s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); i++) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}
}  // namespace

int64_t Tensor::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

Safetensors::~Safetensors() {
    if (map_) munmap(map_, size_);
}

bool Safetensors::open(const std::string & path, std::string & err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        err = "not a safetensors file (too small): " + path;
        return false;
    }
    size_ = static_cast<size_t>(st.st_size);
    map_  = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        err  = "mmap failed: " + std::string(std::strerror(errno));
        return false;
    }
    const auto * base = static_cast<const uint8_t *>(map_);
    uint64_t     hlen = 0;
    std::memcpy(&hlen, base, 8);  // little-endian on arm64
    if (hlen == 0 || hlen > size_ - 8 || hlen > (100u << 20)) {
        err = "invalid safetensors header length";
        return false;
    }
    nlohmann::json h;
    try {
        h = nlohmann::json::parse(base + 8, base + 8 + hlen);
    } catch (const std::exception & e) {
        err = std::string("invalid safetensors header JSON: ") + e.what();
        return false;
    }
    const uint8_t * data      = base + 8 + hlen;
    const size_t    data_size = size_ - 8 - hlen;
    for (auto it = h.begin(); it != h.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        Tensor t;
        try {
            t.dtype            = it.value().at("dtype").get<std::string>();
            t.shape            = it.value().at("shape").get<std::vector<int64_t>>();
            const auto offsets = it.value().at("data_offsets").get<std::vector<uint64_t>>();
            const size_t es    = dtype_size(t.dtype);
            if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > data_size || es == 0) throw 0;
            for (int64_t d : t.shape)
                if (d < 0) throw 0;
            t.nbytes = offsets[1] - offsets[0];
            if (t.nbytes != static_cast<size_t>(t.numel()) * es) throw 0;
            t.data = data + offsets[0];
        } catch (...) {
            err = "invalid tensor entry: " + it.key();
            return false;
        }
        tensors_.emplace(it.key(), std::move(t));
    }
    return true;
}

const Tensor * Safetensors::find(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const Tensor & Safetensors::get(const std::string & name, const std::string & dtype,
                                std::vector<int64_t> shape) const {
    const Tensor * t = find(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    if (t->dtype != dtype || t->shape != shape)
        throw std::runtime_error("tensor " + name + " is " + t->dtype + shape_str(t->shape) + ", expected " + dtype +
                                 shape_str(shape));
    return *t;
}

}  // namespace rokaiko::lb

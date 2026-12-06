// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Read-only, memory-mapped .safetensors reader for the LittleBit engine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace rokaiko::lb {

struct Tensor {
    std::string          dtype;  // "BF16", "I32", "I64", ...
    std::vector<int64_t> shape;
    const uint8_t *      data   = nullptr;
    size_t               nbytes = 0;

    int64_t numel() const;
};

class Safetensors {
  public:
    Safetensors() = default;
    ~Safetensors();
    Safetensors(const Safetensors &)             = delete;
    Safetensors & operator=(const Safetensors &) = delete;

    // Maps the file and validates every tensor's dtype, shape and byte range.
    bool open(const std::string & path, std::string & err);

    // nullptr if absent.
    const Tensor * find(const std::string & name) const;
    // Throws std::runtime_error naming the tensor and the mismatch.
    const Tensor & get(const std::string & name, const std::string & dtype, std::vector<int64_t> shape) const;
    const std::map<std::string, Tensor> & tensors() const { return tensors_; }
    // The whole file mapping (page-aligned), for zero-copy GPU buffers.
    const void * map_base() const { return map_; }
    size_t       map_size() const { return size_; }

  private:
    void *                        map_  = nullptr;
    size_t                        size_ = 0;
    std::map<std::string, Tensor> tensors_;
};

}  // namespace rokaiko::lb

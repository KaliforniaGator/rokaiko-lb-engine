// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#pragma once
// SHA-256 (FIPS 180-4), portable: the same code on macOS, Linux and Windows.
// Used for content-addressed cache file names, not for security decisions.
#include <cstddef>
#include <cstdint>
#include <string>

namespace rokaiko::lb {

// Lower-case hex digest of the bytes.
std::string sha256_hex(const void * data, size_t n);

}  // namespace rokaiko::lb

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// The operating-system layer: memory-mapped files, UTF-8 paths, atomic file
// replacement and the per-user cache folder. POSIX (macOS, Linux) and Windows.
// Every path in the engine's API is UTF-8; on Windows it is converted to UTF-16
// here, so names outside the ANSI code page work.
#pragma once

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <string>

namespace rokaiko::lb {

// A UTF-8 path as a filesystem path (UTF-16 on Windows).
std::filesystem::path u8path(const std::string & utf8);

// std::fopen with a UTF-8 path.
std::FILE * fopen_utf8(const std::string & path, const char * mode);

// Rename `from` over `to`, replacing `to` if it exists (std::rename does not on Windows).
bool replace_file(const std::string & from, const std::string & to, std::string & err);

// mkdir -p.
bool make_dirs(const std::string & dir, std::string & err);

// True if `path` is a regular file of exactly `size` bytes.
bool file_has_size(const std::string & path, size_t size);

// The per-user cache root: ~/Library/Caches on macOS, $XDG_CACHE_HOME or
// ~/.cache on Linux, %LOCALAPPDATA% on Windows.
std::string user_cache_root();

// A read-only memory map of a whole file.
class MappedFile {
  public:
    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile &)             = delete;
    MappedFile & operator=(const MappedFile &) = delete;

    // Fails on a missing or empty file, with the reason in err.
    bool open(const std::string & path, std::string & err);
    void close();

    const void * data() const { return data_; }
    size_t       size() const { return size_; }

  private:
    void * data_ = nullptr;
    size_t size_ = 0;
};

}  // namespace rokaiko::lb

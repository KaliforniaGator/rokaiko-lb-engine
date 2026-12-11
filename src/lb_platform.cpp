// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#include "lb_platform.hpp"

#include <cstring>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdlib>
#else
#include <fcntl.h>
#include <pwd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#endif

namespace rokaiko::lb {

namespace fs = std::filesystem;

fs::path u8path(const std::string & utf8) {
    return fs::u8path(utf8);
}

namespace {
#if defined(_WIN32)
std::string win_error(DWORD code) {
    return std::system_category().message(static_cast<int>(code));
}
#endif
}  // namespace

std::FILE * fopen_utf8(const std::string & path, const char * mode) {
#if defined(_WIN32)
    const std::wstring wmode(mode, mode + std::strlen(mode));
    return _wfopen(u8path(path).c_str(), wmode.c_str());
#else
    return std::fopen(path.c_str(), mode);
#endif
}

bool replace_file(const std::string & from, const std::string & to, std::string & err) {
#if defined(_WIN32)
    if (MoveFileExW(u8path(from).c_str(), u8path(to).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        return true;
    err = "cannot replace " + to + ": " + win_error(GetLastError());
    return false;
#else
    if (std::rename(from.c_str(), to.c_str()) == 0) return true;
    err = "cannot replace " + to + ": " + std::strerror(errno);
    return false;
#endif
}

bool make_dirs(const std::string & dir, std::string & err) {
    std::error_code ec;
    fs::create_directories(u8path(dir), ec);
    if (ec) {
        err = "cannot create " + dir + ": " + ec.message();
        return false;
    }
    return true;
}

bool file_has_size(const std::string & path, size_t size) {
    std::error_code ec;
    const auto      p = u8path(path);
    if (!fs::is_regular_file(p, ec)) return false;
    const auto n = fs::file_size(p, ec);
    return !ec && n == size;
}

std::string user_cache_root() {
#if defined(_WIN32)
    const wchar_t * local = _wgetenv(L"LOCALAPPDATA");
    if (local != nullptr && local[0] != L'\0') return fs::path(local).u8string();
    std::error_code ec;
    return fs::temp_directory_path(ec).u8string();
#else
    const char * home = std::getenv("HOME");
    if (home == nullptr || home[0] != '/') {
        const struct passwd * pw = getpwuid(getuid());
        home = pw != nullptr && pw->pw_dir != nullptr ? pw->pw_dir : nullptr;
    }
#if defined(__APPLE__)
    return std::string(home ? home : "/tmp") + "/Library/Caches";
#else
    const char * xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg != nullptr && xdg[0] == '/') return std::string(xdg);
    return std::string(home ? home : "/tmp") + "/.cache";
#endif
#endif
}

// ------------------------------------------------------------- MappedFile

void MappedFile::close() {
    if (data_ == nullptr) return;
#if defined(_WIN32)
    UnmapViewOfFile(data_);
#else
    munmap(data_, size_);
#endif
    data_ = nullptr;
    size_ = 0;
}

bool MappedFile::open(const std::string & path, std::string & err) {
    close();
#if defined(_WIN32)
    HANDLE f = CreateFileW(u8path(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "cannot open " + path + ": " + win_error(GetLastError());
        return false;
    }
    LARGE_INTEGER n{};
    if (!GetFileSizeEx(f, &n) || n.QuadPart <= 0) {
        CloseHandle(f);
        err = "empty or unreadable file: " + path;
        return false;
    }
    // The view keeps the mapping and the file open; both handles can close now.
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(f);
    if (m == nullptr) {
        err = "cannot map " + path + ": " + win_error(GetLastError());
        return false;
    }
    void * p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    const DWORD code = GetLastError();
    CloseHandle(m);
    if (p == nullptr) {
        err = "cannot map " + path + ": " + win_error(code);
        return false;
    }
    data_ = p;
    size_ = static_cast<size_t>(n.QuadPart);
    return true;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        err = "empty or unreadable file: " + path;
        return false;
    }
    void * p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    const int code = errno;
    ::close(fd);
    if (p == MAP_FAILED) {
        err = "cannot map " + path + ": " + std::strerror(code);
        return false;
    }
    data_ = p;
    size_ = static_cast<size_t>(st.st_size);
    return true;
#endif
}

}  // namespace rokaiko::lb

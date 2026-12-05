#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <csignal>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace strata::platform {

inline int nemo_set_env(const char* name, const char* value, bool overwrite) {
#ifdef _WIN32
    if (!overwrite && std::getenv(name)) return 0;
    return ::_putenv_s(name, value);
#else
    return ::setenv(name, value, overwrite ? 1 : 0);
#endif
}

inline std::ptrdiff_t nemo_read(int fd, char* buffer, std::size_t size) {
#ifdef _WIN32
    return ::_read(fd, buffer, static_cast<unsigned int>(size));
#else
    return ::read(fd, buffer, size);
#endif
}

inline void nemo_ignore_sigpipe() {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
}

}  // namespace strata::platform

#ifndef ROAR_LOG_H
#define ROAR_LOG_H

#include "roar.h"

namespace roar {

#if defined(__GNUC__) || defined(__clang__)
#  define ROAR_PRINTF_FMT(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#  define ROAR_PRINTF_FMT(fmt_idx, arg_idx)
#endif

bool log_enabled() noexcept;
void log_line(roar_log_level level, const char *line) noexcept;
void log_info(const char *fmt, ...) noexcept ROAR_PRINTF_FMT(1, 2);
void log_warn(const char *fmt, ...) noexcept ROAR_PRINTF_FMT(1, 2);

#undef ROAR_PRINTF_FMT

} // namespace roar

#endif

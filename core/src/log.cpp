#include "log.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>

namespace {

std::atomic<roar_log_fn> g_fn{nullptr};
void *g_user = nullptr;

// Never destroyed: a line logged while the process exits must not lock a destroyed mutex (Android aborts on that).
std::mutex &log_mutex() {
  static std::mutex *mu = new std::mutex();
  return *mu;
}

void log_vfmt(roar_log_level level, const char *fmt, va_list ap) noexcept {
  if (!roar::log_enabled() || !fmt) return;
  char stack_buf[512];
  va_list ap_copy;
  va_copy(ap_copy, ap);
  int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
  if (n < 0) {
    va_end(ap_copy);
    return;
  }
  if (static_cast<size_t>(n) < sizeof(stack_buf)) {
    va_end(ap_copy);
    roar::log_line(level, stack_buf);
    return;
  }
  try {
    std::string dyn(static_cast<size_t>(n) + 1, '\0');
    std::vsnprintf(dyn.data(), dyn.size(), fmt, ap_copy);
    va_end(ap_copy);
    roar::log_line(level, dyn.c_str());
  } catch (...) {
    va_end(ap_copy);
    roar::log_line(level, stack_buf);
  }
}

} // namespace

namespace roar {

bool log_enabled() noexcept {
  return g_fn.load(std::memory_order_acquire) != nullptr;
}

void log_line(roar_log_level level, const char *line) noexcept {
  if (!line || !log_enabled()) return;
  roar_log_fn fn = nullptr;
  void *user = nullptr;
  {
    std::lock_guard<std::mutex> lock(log_mutex());
    fn = g_fn.load(std::memory_order_relaxed);
    user = g_user;
  }
  if (fn) {
    try {
      fn(level, line, user);
    } catch (...) {
    }
  }
}

void log_info(const char *fmt, ...) noexcept {
  if (!log_enabled()) return;
  va_list ap;
  va_start(ap, fmt);
  log_vfmt(ROAR_LOG_INFO, fmt, ap);
  va_end(ap);
}

void log_warn(const char *fmt, ...) noexcept {
  if (!log_enabled()) return;
  va_list ap;
  va_start(ap, fmt);
  log_vfmt(ROAR_LOG_WARN, fmt, ap);
  va_end(ap);
}

} // namespace roar

extern "C" ROAR_API void roar_log_set(roar_log_fn fn, void *user) {
  std::lock_guard<std::mutex> lock(log_mutex());
  g_user = user;
  g_fn.store(fn, std::memory_order_release);
}

/* Tiny C++17 test helper: no dependencies, no framework download.
 *
 * Usage:
 *   #include "test.h"
 *   TEST(my_case) {
 *     CHECK(1 + 1 == 2);
 *     CHECK_EQ(foo(), 42);
 *     CHECK_NEAR(val, 0.5, 1e-3);
 *     CHECK_STREQ(str, "hello");
 *   }
 *   ROAR_TEST_MAIN()
 */
#ifndef ROAR_TEST_H
#define ROAR_TEST_H

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace roar_test {

struct Fail {
  std::string message;
};

struct Case {
  const char *name;
  void (*fn)();
};

inline std::vector<Case> &cases() {
  static std::vector<Case> list;
  return list;
}

struct Registrar {
  Registrar(const char *name, void (*fn)()) { cases().push_back({name, fn}); }
};

template <typename A, typename B>
inline bool values_equal(const A &a, const B &b) {
  if constexpr (std::is_integral_v<A> && std::is_integral_v<B> &&
                std::is_signed_v<A> != std::is_signed_v<B>) {
    if constexpr (std::is_signed_v<A>) {
      return a >= 0 && static_cast<std::make_unsigned_t<A>>(a) == b;
    } else {
      return b >= 0 && a == static_cast<std::make_unsigned_t<B>>(b);
    }
  } else {
    return a == b;
  }
}

template <typename T>
inline std::string to_str(const T &v) {
  if constexpr (std::is_same_v<std::decay_t<T>, std::nullptr_t>) {
    return "nullptr";
  } else if constexpr (std::is_same_v<std::decay_t<T>, bool>) {
    return v ? "true" : "false";
  } else if constexpr (std::is_array_v<T> && std::is_same_v<std::remove_cv_t<std::remove_extent_t<T>>, char>) {
    return std::string("\"") + v + "\"";
  } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> ||
                       std::is_same_v<std::decay_t<T>, char *>) {
    return v ? std::string("\"") + v + "\"" : "nullptr";
  } else if constexpr (std::is_pointer_v<std::decay_t<T>>) {
    std::ostringstream os;
    os << static_cast<const void *>(v);
    return os.str();
  } else if constexpr (std::is_enum_v<std::decay_t<T>>) {
    return std::to_string(static_cast<long long>(v));
  } else {
    std::ostringstream os;
    os << v;
    return os.str();
  }
}

[[noreturn]] inline void fail(const char *file, int line, const std::string &msg) {
  std::ostringstream os;
  os << file << ":" << line << ": " << msg;
  throw Fail{os.str()};
}

inline int run(int argc = 0, char **argv = nullptr) {
  const char *filter = (argc > 1 && argv && argv[1]) ? argv[1] : nullptr;
  int ran = 0;
  int failed = 0;
  for (const auto &c : cases()) {
    if (filter && std::strstr(c.name, filter) == nullptr) continue;
    ++ran;
    try {
      c.fn();
    } catch (const Fail &f) {
      ++failed;
      std::fprintf(stderr, "FAIL %s\n  %s\n", c.name, f.message.c_str());
    } catch (const std::exception &e) {
      ++failed;
      std::fprintf(stderr, "FAIL %s\n  uncaught exception: %s\n", c.name, e.what());
    } catch (...) {
      ++failed;
      std::fprintf(stderr, "FAIL %s\n  uncaught unknown exception\n", c.name);
    }
  }
  if (failed > 0) {
    std::fprintf(stderr, "%d/%d tests failed\n", failed, ran);
    return 1;
  }
  std::fprintf(stdout, "%d tests passed\n", ran);
  return 0;
}

} // namespace roar_test

#define ROAR_TEST_CAT2(a, b) a##b
#define ROAR_TEST_CAT(a, b) ROAR_TEST_CAT2(a, b)

#define TEST(name)                                                                           \
  static void roar_test_fn_##name();                                                         \
  static ::roar_test::Registrar roar_test_reg_##name(#name, &roar_test_fn_##name);           \
  static void roar_test_fn_##name()

#define CHECK(cond)                                                                          \
  do {                                                                                       \
    if (!(cond)) ::roar_test::fail(__FILE__, __LINE__, "CHECK(" #cond ") failed");           \
  } while (0)

#define CHECK_MSG(cond, msg)                                                                 \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::ostringstream _roar_os;                                                           \
      _roar_os << "CHECK(" #cond ") failed: " << msg;                                        \
      ::roar_test::fail(__FILE__, __LINE__, _roar_os.str());                                 \
    }                                                                                        \
  } while (0)

#define CHECK_EQ(a, b)                                                                       \
  do {                                                                                       \
    const auto &_roar_a = (a);                                                               \
    const auto &_roar_b = (b);                                                               \
    if (!::roar_test::values_equal(_roar_a, _roar_b)) {                                      \
      ::roar_test::fail(__FILE__, __LINE__,                                                  \
                        "CHECK_EQ(" #a ", " #b ") failed: got " +                            \
                            ::roar_test::to_str(_roar_a) + " != " +                          \
                            ::roar_test::to_str(_roar_b));                                   \
    }                                                                                        \
  } while (0)

#define CHECK_NE(a, b)                                                                       \
  do {                                                                                       \
    const auto &_roar_a = (a);                                                               \
    const auto &_roar_b = (b);                                                               \
    if (::roar_test::values_equal(_roar_a, _roar_b)) {                                       \
      ::roar_test::fail(__FILE__, __LINE__,                                                  \
                        "CHECK_NE(" #a ", " #b ") failed: both " +                           \
                            ::roar_test::to_str(_roar_a));                                   \
    }                                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, eps)                                                                \
  do {                                                                                       \
    double _roar_a = static_cast<double>(a);                                                 \
    double _roar_b = static_cast<double>(b);                                                 \
    double _roar_e = static_cast<double>(eps);                                               \
    if (!(std::fabs(_roar_a - _roar_b) <= _roar_e)) {                                        \
      std::ostringstream _roar_os;                                                           \
      _roar_os << "CHECK_NEAR(" #a ", " #b ", " #eps ") failed: " << _roar_a << " vs "       \
               << _roar_b << " (diff " << std::fabs(_roar_a - _roar_b) << ")";               \
      ::roar_test::fail(__FILE__, __LINE__, _roar_os.str());                                 \
    }                                                                                        \
  } while (0)

#define CHECK_STREQ(a, b)                                                                    \
  do {                                                                                       \
    const char *_roar_sa = (a);                                                              \
    const char *_roar_sb = (b);                                                              \
    if (!_roar_sa || !_roar_sb || std::strcmp(_roar_sa, _roar_sb) != 0) {                    \
      ::roar_test::fail(__FILE__, __LINE__,                                                  \
                        "CHECK_STREQ(" #a ", " #b ") failed: got " +                         \
                            ::roar_test::to_str(_roar_sa) + " != " +                         \
                            ::roar_test::to_str(_roar_sb));                                  \
    }                                                                                        \
  } while (0)

#define ROAR_TEST_MAIN()                                                                     \
  int main(int argc, char **argv) { return ::roar_test::run(argc, argv); }

#endif

/* Thread-safe, isolate-exit-safe C log shim for roar_dart.
 *
 * Roar invokes its log callback synchronously from arbitrary native threads
 * with a `const char *line` pointer that is only valid during that call.
 *
 * Instead of NativeCallable.listener (which aborts the Dart VM if the
 * registering isolate exits without clearing the callback, e.g. on Flutter
 * hot restart), this shim posts a Dart_CObject array `[int32 level, Uint8List]`
 * to a Dart ReceivePort via Dart_PostCObject_DL:
 *  1. Dart_PostCObject_DL copies the byte payload synchronously on the calling
 *     thread and may be called from any thread.
 *  2. If the receiving port was closed or its isolate exited, Dart_PostCObject_DL
 *     simply returns false (never aborts), and the shim clears g_port under
 *     its static mutex/SRWLOCK (no C++ static destructors).
 *  3. Sending raw bytes lets Dart decode with `utf8.decode(..., allowMalformed: true)`
 *     so malformed UTF-8 never crashes the log listener.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "roar.h"

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  define ROAR_DART_LOG_API __declspec(dllexport)
static SRWLOCK g_log_lock = SRWLOCK_INIT;
static void lock_acquire(void) { AcquireSRWLockExclusive(&g_log_lock); }
static void lock_release(void) { ReleaseSRWLockExclusive(&g_log_lock); }
#else
#  include <pthread.h>
#  define ROAR_DART_LOG_API __attribute__((visibility("default")))
static pthread_mutex_t g_log_lock = PTHREAD_MUTEX_INITIALIZER;
static void lock_acquire(void) { pthread_mutex_lock(&g_log_lock); }
static void lock_release(void) { pthread_mutex_unlock(&g_log_lock); }
#endif

/* Minimal ABI-exact declarations matching Dart SDK dart_api_dl.h / dart_native_api.h
 * (DART_API_DL_MAJOR_VERSION == 2). */
#define ROAR_DART_API_DL_MAJOR_VERSION 2

typedef int64_t RoarDartPort;
typedef void (*RoarDartFinalizer)(void *isolate_callback_data, void *peer);

typedef struct {
  const char *name;
  void (*function)(void);
} RoarDartApiEntry;

typedef struct {
  const int major;
  const int minor;
  const RoarDartApiEntry *const functions;
} RoarDartApi;

typedef enum {
  RoarDartCObject_kNull = 0,
  RoarDartCObject_kBool = 1,
  RoarDartCObject_kInt32 = 2,
  RoarDartCObject_kInt64 = 3,
  RoarDartCObject_kDouble = 4,
  RoarDartCObject_kString = 5,
  RoarDartCObject_kArray = 6,
  RoarDartCObject_kTypedData = 7,
  RoarDartCObject_kExternalTypedData = 8,
  RoarDartCObject_kSendPort = 9,
  RoarDartCObject_kCapability = 10,
  RoarDartCObject_kNativePointer = 11,
  RoarDartCObject_kUnsupported = 12,
  RoarDartCObject_kUnmodifiableExternalTypedData = 13,
  RoarDartCObject_kNumberOfTypes = 14
} RoarDartCObjectType;

typedef enum {
  RoarDartTypedData_kByteData = 0,
  RoarDartTypedData_kInt8 = 1,
  RoarDartTypedData_kUint8 = 2
} RoarDartTypedDataType;

typedef struct _RoarDartCObject {
  RoarDartCObjectType type;
  union {
    bool as_bool;
    int32_t as_int32;
    int64_t as_int64;
    double as_double;
    const char *as_string;
    struct {
      RoarDartPort id;
      RoarDartPort origin_id;
    } as_send_port;
    struct {
      int64_t id;
    } as_capability;
    struct {
      intptr_t length;
      struct _RoarDartCObject **values;
    } as_array;
    struct {
      RoarDartTypedDataType type;
      intptr_t length;
      const uint8_t *values;
    } as_typed_data;
    struct {
      RoarDartTypedDataType type;
      intptr_t length;
      uint8_t *data;
      void *peer;
      RoarDartFinalizer callback;
    } as_external_typed_data;
    struct {
      intptr_t ptr;
      intptr_t size;
      RoarDartFinalizer callback;
    } as_native_pointer;
  } value;
} RoarDartCObject;

typedef bool (*RoarDartPostCObjectFn)(RoarDartPort port_id, RoarDartCObject *message);

static RoarDartPostCObjectFn g_post_cobject = NULL;
static RoarDartPort g_port = 0;

static void roar_dart_log_trampoline(roar_log_level level, const char *line, void *user) {
  (void)user;
  if (line == NULL) {
    return;
  }

  lock_acquire();
  RoarDartPort port = g_port;
  RoarDartPostCObjectFn post = g_post_cobject;
  if (port != 0 && post != NULL) {
    RoarDartCObject obj_level;
    memset(&obj_level, 0, sizeof(obj_level));
    obj_level.type = RoarDartCObject_kInt32;
    obj_level.value.as_int32 = (int32_t)level;

    RoarDartCObject obj_bytes;
    memset(&obj_bytes, 0, sizeof(obj_bytes));
    obj_bytes.type = RoarDartCObject_kTypedData;
    obj_bytes.value.as_typed_data.type = RoarDartTypedData_kUint8;
    obj_bytes.value.as_typed_data.length = (intptr_t)strlen(line);
    obj_bytes.value.as_typed_data.values = (const uint8_t *)line;

    RoarDartCObject *elements[2];
    elements[0] = &obj_level;
    elements[1] = &obj_bytes;

    RoarDartCObject msg;
    memset(&msg, 0, sizeof(msg));
    msg.type = RoarDartCObject_kArray;
    msg.value.as_array.length = 2;
    msg.value.as_array.values = elements;

    if (!post(port, &msg)) {
      /* Target port was closed or its isolate exited (e.g. hot restart). */
      g_port = 0;
    }
  }
  lock_release();
}

ROAR_DART_LOG_API intptr_t roar_dart_log_init(void *initialize_api_dl_data) {
  if (initialize_api_dl_data == NULL) {
    return -1;
  }
  const RoarDartApi *api = (const RoarDartApi *)initialize_api_dl_data;
  if (api->major != ROAR_DART_API_DL_MAJOR_VERSION || api->functions == NULL) {
    return -1;
  }

  RoarDartPostCObjectFn found = NULL;
  for (const RoarDartApiEntry *entry = api->functions; entry->name != NULL; ++entry) {
    if (strcmp(entry->name, "Dart_PostCObject") == 0) {
      found = (RoarDartPostCObjectFn)entry->function;
      break;
    }
  }
  if (found == NULL) {
    return -1;
  }

  lock_acquire();
  g_post_cobject = found;
  lock_release();
  return 0;
}

ROAR_DART_LOG_API void roar_dart_log_set_port(int64_t port) {
  lock_acquire();
  g_port = (RoarDartPort)port;
  lock_release();
}

ROAR_DART_LOG_API void *roar_dart_log_trampoline_ptr(void) {
  return (void *)&roar_dart_log_trampoline;
}

package roar

/*
#include "roar.h"

extern void roarGoLogTrampoline(roar_log_level level, char *line, void *user);

static void roar_go_log_trampoline_c(roar_log_level level, const char *line, void *user) {
    roarGoLogTrampoline(level, (char *)line, user);
}

static void roar_go_log_enable(void) {
    roar_log_set(roar_go_log_trampoline_c, NULL);
}

static void roar_go_log_disable(void) {
    roar_log_set(NULL, NULL);
}
*/
import "C"

import (
	"fmt"
	"sync"
	"sync/atomic"
)

// LogLevel mirrors C roar_log_level.
type LogLevel int32

const (
	LogInfo LogLevel = C.ROAR_LOG_INFO
	LogWarn LogLevel = C.ROAR_LOG_WARN
)

func (l LogLevel) String() string {
	switch l {
	case LogInfo:
		return "info"
	case LogWarn:
		return "warn"
	default:
		return fmt.Sprintf("log_level(%d)", int32(l))
	}
}

// LogFunc receives status and timing lines from the native library.
// Roar never passes spoken words to this callback.
type LogFunc func(level LogLevel, line string)

var (
	// loggerSetMu serializes SetLogger calls so storing currentLogger and
	// calling roar_log_set happen together without racing. roarGoLogTrampoline
	// never acquires loggerSetMu, so callbacks cannot deadlock if they invoke
	// SetLogger or overlap with a concurrent SetLogger call.
	loggerSetMu   sync.Mutex
	currentLogger atomic.Pointer[LogFunc]
)

// SetLogger installs or clears the process-wide native log callback.
// Passing nil disables logging. Panics inside fn are recovered before returning
// to C. SetLogger is safe to call concurrently; any in-flight native log call
// after SetLogger(nil) is ignored safely.
func SetLogger(fn LogFunc) {
	if checkABI() != nil {
		return
	}
	loggerSetMu.Lock()
	defer loggerSetMu.Unlock()
	if fn == nil {
		currentLogger.Store(nil)
		C.roar_go_log_disable()
		return
	}
	f := fn
	currentLogger.Store(&f)
	C.roar_go_log_enable()
}

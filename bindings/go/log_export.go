package roar

/*
#include "roar.h"
*/
import "C"

import "unsafe"

//export roarGoLogTrampoline
func roarGoLogTrampoline(level C.roar_log_level, line *C.char, _ unsafe.Pointer) {
	defer func() {
		_ = recover()
	}()
	fnPtr := currentLogger.Load()
	if fnPtr == nil || *fnPtr == nil {
		return
	}
	var msg string
	if line != nil {
		msg = C.GoString(line)
	}
	(*fnPtr)(LogLevel(level), msg)
}

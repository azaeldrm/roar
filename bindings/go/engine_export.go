package roar

/*
#include "roar.h"
#include <stdint.h>
*/
import "C"

//export roarGoTranscribeTrampoline
func roarGoTranscribeTrampoline(committed, partial *C.char, user C.uintptr_t) C.int32_t {
	defer func() {
		_ = recover()
	}()
	id := uintptr(user)
	transcribeCbMu.Lock()
	fn := transcribeCbMap[id]
	transcribeCbMu.Unlock()
	if fn == nil {
		return 1
	}
	var cStr, pStr string
	if committed != nil {
		cStr = C.GoString(committed)
	}
	if partial != nil {
		pStr = C.GoString(partial)
	}
	if fn(cStr, pStr) {
		return 1
	}
	return 0
}

//export roarGoHardwareTrampoline
func roarGoHardwareTrampoline(ev *C.roar_hardware_event, user C.uintptr_t) {
	defer func() {
		_ = recover()
	}()
	if ev == nil {
		return
	}
	id := uintptr(user)
	hwCbMu.Lock()
	fn := hwCbMap[id]
	hwCbMu.Unlock()
	if fn == nil {
		return
	}
	fn(HardwareEvent{
		Type:     HardwareEventType(ev._type),
		Route:    Route(ev.route),
		Reason:   HardwareReason(ev.reason),
		Job:      int64(ev.job),
		WaitedMs: float64(ev.waited_ms),
	})
}

package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import "unsafe"

func modelInfoFromC(info *C.roar_model_info) ModelInfo {
	m := ModelInfo{
		MemoryBytes: uint64(info.memory_bytes),
		Size:        uint64(info.size),
		GPU:         info.gpu != 0,
		Hints:       info.hints != 0,
		Strict:      info.strict != 0,
		NPU:         info.npu != 0,
	}
	if info.id != nil {
		m.ID = C.GoString(info.id)
	}
	if info.name != nil {
		m.Name = C.GoString(info.name)
	}
	if info.family != nil {
		m.Family = C.GoString(info.family)
	}
	if info.license != nil {
		m.License = C.GoString(info.license)
	}
	if info.file_name != nil {
		m.FileName = C.GoString(info.file_name)
	}
	if info.sha256 != nil {
		m.SHA256 = C.GoString(info.sha256)
	}
	if info.url != nil {
		m.URL = C.GoString(info.url)
	}
	return m
}

// Models returns all entries in Roar's built-in model catalog, in catalog order.
func Models() ([]ModelInfo, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	count := int(C.roar_model_count())
	if count <= 0 {
		return nil, nil
	}
	info := (*C.roar_model_info)(C.calloc(1, C.sizeof_roar_model_info))
	if info == nil {
		return nil, newError(ErrorOutOfMemory, "models", "calloc failed", nil)
	}
	defer C.free(unsafe.Pointer(info))

	out := make([]ModelInfo, 0, count)
	for i := 0; i < count; i++ {
		C.roar_model_info_init(info, C.sizeof_roar_model_info)
		if err := callWithLastError("models", func() C.roar_status {
			return C.roar_model_at(C.int32_t(i), info)
		}); err != nil {
			return nil, err
		}
		out = append(out, modelInfoFromC(info))
	}
	return out, nil
}

// FindModel looks up a catalog entry by its model ID (such as "whisper" or "nano").
func FindModel(id string) (ModelInfo, error) {
	if err := checkABI(); err != nil {
		return ModelInfo{}, err
	}
	cID, err := cStringChecked("find_model", "id", id)
	if err != nil {
		return ModelInfo{}, err
	}
	defer C.free(unsafe.Pointer(cID))

	info := (*C.roar_model_info)(C.calloc(1, C.sizeof_roar_model_info))
	if info == nil {
		return ModelInfo{}, newError(ErrorOutOfMemory, "find_model", "calloc failed", nil)
	}
	defer C.free(unsafe.Pointer(info))

	C.roar_model_info_init(info, C.sizeof_roar_model_info)
	if err := callWithLastError("find_model", func() C.roar_status {
		return C.roar_model_find(cID, info)
	}); err != nil {
		return ModelInfo{}, err
	}
	return modelInfoFromC(info), nil
}

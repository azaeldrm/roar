package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import (
	"math"
	"runtime"
	"unsafe"
)

// DecodeWAV decodes a 16 kHz mono WAV (16-bit PCM or 32-bit float) into float32 samples.
func DecodeWAV(data []byte) ([]float32, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	var errBuf [256]C.char
	var dataPtr *C.uint8_t
	if len(data) > 0 {
		dataPtr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	n := C.roar_wav_samples(dataPtr, C.size_t(len(data)), &errBuf[0], C.size_t(len(errBuf)))
	runtime.KeepAlive(data)
	if n < 0 {
		return nil, newError(ErrorInput, "decode_wav", C.GoString(&errBuf[0]), nil)
	}
	if n == 0 {
		return []float32{}, nil
	}
	if uint64(n) > uint64(math.MaxInt) {
		return nil, newError(ErrorOutOfMemory, "decode_wav", "WAV sample count exceeds addressable memory", nil)
	}

	samples := make([]float32, int(n))
	errBuf[0] = 0
	err := callWithLastError("decode_wav", func() C.roar_status {
		return C.roar_wav_read(
			dataPtr,
			C.size_t(len(data)),
			(*C.float)(unsafe.Pointer(&samples[0])),
			C.size_t(len(samples)),
			&errBuf[0],
			C.size_t(len(errBuf)),
		)
	})
	runtime.KeepAlive(data)
	runtime.KeepAlive(samples)
	if err != nil {
		if msg := C.GoString(&errBuf[0]); msg != "" {
			if re, ok := err.(*Error); ok {
				re.Detail = msg
			}
		}
		return nil, err
	}
	return samples, nil
}

// EncodeWAV encodes 16 kHz mono float32 samples into a 16-bit PCM WAV byte slice.
// Passing an empty or nil slice writes a valid 44-byte empty WAV header.
func EncodeWAV(samples []float32) ([]byte, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	size := C.roar_wav_size_pcm16(C.size_t(len(samples)))
	if size == 0 {
		return nil, newError(ErrorInvalidUse, "encode_wav", "audio exceeds 4 GB WAV limit", nil)
	}
	if uint64(size) > uint64(math.MaxInt) {
		return nil, newError(ErrorOutOfMemory, "encode_wav", "buffer exceeds addressable memory", nil)
	}
	out := make([]byte, int(size))
	var srcPtr *C.float
	if len(samples) > 0 {
		srcPtr = (*C.float)(unsafe.Pointer(&samples[0]))
	}
	err := callWithLastError("encode_wav", func() C.roar_status {
		return C.roar_wav_write_pcm16(
			srcPtr,
			C.size_t(len(samples)),
			(*C.uint8_t)(unsafe.Pointer(&out[0])),
			size,
		)
	})
	runtime.KeepAlive(samples)
	runtime.KeepAlive(out)
	if err != nil {
		return nil, err
	}
	return out, nil
}

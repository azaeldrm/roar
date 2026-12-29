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
		return nil, &Error{
			Status: StatusFormat,
			Op:     "decode_wav",
			Detail: C.GoString(&errBuf[0]),
		}
	}
	if n == 0 {
		return []float32{}, nil
	}
	if uint64(n) > uint64(math.MaxInt) {
		return nil, &Error{Status: StatusOOM, Op: "decode_wav", Detail: "WAV sample count exceeds addressable memory"}
	}

	samples := make([]float32, int(n))
	errBuf[0] = 0
	st := C.roar_wav_read(
		dataPtr,
		C.size_t(len(data)),
		(*C.float)(unsafe.Pointer(&samples[0])),
		C.size_t(len(samples)),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	runtime.KeepAlive(data)
	runtime.KeepAlive(samples)
	if st != C.ROAR_OK {
		return nil, statusError("decode_wav", st, C.GoString(&errBuf[0]))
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
		return nil, &Error{
			Status: StatusInvalidArg,
			Op:     "encode_wav",
			Detail: "audio exceeds 4 GB WAV limit",
		}
	}
	if uint64(size) > uint64(math.MaxInt) {
		return nil, &Error{Status: StatusOOM, Op: "encode_wav"}
	}
	out := make([]byte, int(size))
	var srcPtr *C.float
	if len(samples) > 0 {
		srcPtr = (*C.float)(unsafe.Pointer(&samples[0]))
	}
	st := C.roar_wav_write_pcm16(
		srcPtr,
		C.size_t(len(samples)),
		(*C.uint8_t)(unsafe.Pointer(&out[0])),
		size,
	)
	runtime.KeepAlive(samples)
	runtime.KeepAlive(out)
	if st != C.ROAR_OK {
		return nil, statusError("encode_wav", st, "")
	}
	return out, nil
}

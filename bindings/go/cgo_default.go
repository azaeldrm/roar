//go:build !roar_pkgconfig

package roar

/*
#cgo LDFLAGS: -lroar
#include "roar.h"
*/
import "C"

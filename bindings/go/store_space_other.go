//go:build !unix

package roar

import "math"

func defaultUsableSpace(dir string) (int64, error) {
	return math.MaxInt64, nil
}

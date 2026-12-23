//go:build unix

package roar

import "syscall"

func defaultUsableSpace(dir string) (int64, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return 0, err
	}
	avail := uint64(st.Bavail) * uint64(st.Bsize)
	const maxInt64 = 1<<63 - 1
	if avail > maxInt64 {
		return maxInt64, nil
	}
	return int64(avail), nil
}

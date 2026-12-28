package activity

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"syscall"
	"time"
	"unicode/utf8"
)

// Each record ends with two decimal numbers and a NUL byte. JSON cannot
// contain a literal NUL. Readers can identify a complete write and read
// backward from any record boundary without parsing earlier records.
const (
	minObjectBytes = 2
	timeDigits     = 13 // Nanoseconds since the start of the UTC hour.
	sizeDigits     = 19 // Byte length of the original JSON.
	footerSize     = timeDigits + sizeDigits + 1
)

func validObject(raw []byte) bool {
	return json.Valid(raw) && utf8.Valid(raw) && bytes.TrimSpace(raw)[0] == '{'
}

func openSegment(path string, flags int) (*os.File, error) {
	file, err := os.OpenFile(path, flags|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0o600)
	if err != nil {
		if flags == os.O_RDONLY && errors.Is(err, os.ErrNotExist) {
			return nil, os.ErrNotExist
		}

		return nil, storageError("open activity segment", err)
	}

	info, err := file.Stat()
	if err != nil {
		_ = file.Close()

		return nil, storageError("inspect activity segment", err)
	}

	if !info.Mode().IsRegular() || info.Mode().Perm()&privateMask != 0 {
		_ = file.Close()

		storageLog.Error("check activity segment", "path", path, "err", errPermissions)

		return nil, fmt.Errorf("%w: expected a private regular file at %s", errPermissions, path)
	}

	return file, nil
}

func appendRecord(path string, offset time.Duration, raw []byte) (bool, error) {
	file, err := openSegment(path, os.O_CREATE|os.O_RDWR|os.O_APPEND)
	if err != nil {
		return false, err
	}

	first, writeErr := writeRecord(file, offset, raw)

	if closeErr := file.Close(); closeErr != nil {
		storageLog.Error("close activity segment", "path", path, "err", closeErr)

		return false, errors.Join(writeErr, closeErr)
	}

	return first, writeErr
}

func writeRecord(file *os.File, offset time.Duration, raw []byte) (bool, error) {
	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX); err != nil {
		return false, storageError("lock activity segment", err)
	}

	end, err := completeEnd(file, true)
	if err != nil {
		return false, err
	}

	if _, err := file.Write(raw); err != nil {
		return false, storageError("write activity record", err)
	}

	if _, err := fmt.Fprintf(
		file,
		"%0*d%0*d\x00",
		timeDigits,
		offset.Nanoseconds(),
		sizeDigits,
		len(raw),
	); err != nil {
		return false, storageError("write activity footer", err)
	}

	return end == 0, nil
}

// A process can stop between writing a record and committing its footer.
// Only the writer with the exclusive lock may discard that partial write.
func completeEnd(file *os.File, repair bool) (int64, error) {
	size, err := file.Seek(0, io.SeekEnd)
	if err != nil {
		return 0, storageError("seek to end of activity segment", err)
	}

	if size == 0 {
		return 0, nil
	}

	var last [1]byte
	if _, err := file.ReadAt(last[:], size-1); err != nil {
		return 0, storageError("read activity terminator", err)
	}

	if last[0] == 0 {
		return size, nil
	}

	end, err := previousEnd(file, size)
	if err != nil {
		return 0, err
	}

	if repair {
		if err := file.Truncate(end); err != nil {
			return 0, storageError("discard incomplete activity record", err)
		}
	}

	return end, nil
}

func previousEnd(file *os.File, size int64) (int64, error) {
	var block [32 * 1024]byte

	for size > 0 {
		count := min(size, int64(len(block)))
		size -= count
		if _, err := file.ReadAt(block[:count], size); err != nil {
			return 0, storageError("read incomplete activity record", err)
		}

		if index := bytes.LastIndexByte(block[:count], 0); index >= 0 {
			return size + int64(index) + 1, nil
		}
	}

	return 0, nil
}

func readFooter(file *os.File, end int64) (time.Duration, int64, error) {
	var footer [footerSize]byte
	if end < footerSize {
		storageLog.Error("check activity cursor", "offset", end, "err", errRecord)

		return 0, 0, fmt.Errorf("%w boundary at cursor byte %d", errRecord, end)
	}

	if _, err := file.ReadAt(footer[:], end-footerSize); err != nil {
		return 0, 0, storageError("read activity footer", err)
	}

	offset, timeErr := strconv.ParseInt(string(footer[:timeDigits]), 10, 64)
	size, sizeErr := strconv.ParseInt(string(footer[timeDigits:footerSize-1]), 10, 64)
	if footer[footerSize-1] != 0 || timeErr != nil || sizeErr != nil ||
		offset < 0 || offset >= int64(time.Hour) || size < minObjectBytes || size > end-footerSize {
		storageLog.Error("check activity footer", "offset", end, "err", errRecord)

		return 0, 0, fmt.Errorf("%w footer at cursor byte %d", errRecord, end)
	}

	return time.Duration(offset), size, nil
}

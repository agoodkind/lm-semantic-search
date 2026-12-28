// Package activity stores raw JSON activity records in hourly UTC segments.
package activity

import (
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	privateMask = 0o077
	maxYear     = 9999
	retention   = 7 * 24 * time.Hour
	hourLayout  = "2006010215"
	suffix      = ".activity"
)

// The daemon may send its default log output to Append. Report storage
// errors separately to avoid writing those errors back into this history.
var storageLog = slog.New(slog.NewJSONHandler(os.Stderr, nil)).With("component", "activity")

var (
	errStateDirectory = errors.New("specify the daemon state directory")
	errTimestamp      = errors.New("specify a valid activity timestamp")
	errObject         = errors.New("supply one UTF-8 JSON object for each activity record")
	errCursor         = errors.New("invalid activity cursor")
	errPage           = errors.New("specify a time, nonnegative duration and positive page size")
	errPermissions    = errors.New("unsafe activity storage")
	errRecord         = errors.New("invalid activity record")
)

func storageError(operation string, cause error) error {
	storageLog.Error(operation, "err", cause)

	return fmt.Errorf("%s: %w", operation, cause)
}

func directory(root string, create bool) (string, error) {
	if strings.TrimSpace(root) == "" {
		return "", errStateDirectory
	}

	path := filepath.Join(root, "activity")
	if create {
		if err := os.MkdirAll(path, 0o700); err != nil {
			return "", storageError("create activity directory", err)
		}
	}

	info, err := os.Lstat(path)
	if err != nil {
		if !create && errors.Is(err, os.ErrNotExist) {
			return "", os.ErrNotExist
		}

		return "", storageError("inspect activity directory", err)
	}

	if !info.IsDir() || info.Mode().Perm()&privateMask != 0 {
		storageLog.Error("check activity directory", "path", path, "err", errPermissions)

		return "", fmt.Errorf("%w: expected a private directory at %s", errPermissions, path)
	}

	return path, nil
}

// Append records one JSON object exactly as the caller supplied it.
//
// Writers serialize only the append to the current hour. Each daemon
// supplies its own state directory and the event timestamp.
//
// Example input:
//
//	{"time":"2026-12-27T08:00:00Z","msg":"daemon.maintenance.skipped"}
func Append(root string, timestamp time.Time, raw []byte) error {
	if timestamp.IsZero() || timestamp.UTC().Year() < 1 || timestamp.UTC().Year() > maxYear {
		return errTimestamp
	}

	if !validObject(raw) {
		return errObject
	}

	dir, err := directory(root, true)
	if err != nil {
		return err
	}

	hour := timestamp.UTC().Truncate(time.Hour)
	path := filepath.Join(dir, hour.Format(hourLayout)+suffix)
	first, err := appendRecord(path, timestamp.Sub(hour), raw)
	if err != nil || !first {
		return err
	}

	return prune(dir, timestamp.Add(-retention))
}

// Readers apply the exact cutoff within the oldest hour. The next new
// segment removes the whole hour after its last record expires.
func prune(dir string, cutoff time.Time) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		storageLog.Error("list activity segments", "path", dir, "err", err)

		return fmt.Errorf("list activity segments: %w", err)
	}

	for _, entry := range entries {
		base, ok := strings.CutSuffix(entry.Name(), suffix)
		if !ok || !entry.Type().IsRegular() {
			continue
		}

		hour, err := time.Parse(hourLayout, base)
		if err != nil || !hour.Before(cutoff.UTC().Truncate(time.Hour)) {
			continue
		}

		path := filepath.Join(dir, entry.Name())
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return storageError("remove expired activity segment", err)
		}
	}

	return nil
}

type position struct {
	hour time.Time
	end  int64
}

func parsePosition(cursor string, now time.Time) (position, error) {
	current := now.UTC().Truncate(time.Hour)
	if cursor == "" {
		return position{hour: current, end: 0}, nil
	}

	name, offset, found := strings.Cut(cursor, ":")
	hour, hourErr := time.Parse(hourLayout, name)
	end, offsetErr := strconv.ParseInt(offset, 10, 64)
	if !found || hourErr != nil || offsetErr != nil || end < footerSize || hour.After(current) ||
		hour.Before(current.Add(-retention)) {
		return position{}, errCursor
	}

	return position{hour: hour, end: end}, nil
}

type page struct {
	start   time.Time
	now     time.Time
	limit   int
	records []string
	next    string
}

// Read returns the newest hours first, in reverse append order within
// each hour.
//
// A zero duration requests the full seven days. Pass the next cursor to
// continue before newer appends. An empty next cursor ends the list.
//
// Example result:
//
//	[]string{`{"time":"2026-12-27T08:00:00Z","msg":"daemon.started"}`}
func Read(
	root string,
	now time.Time,
	since time.Duration,
	cursor string,
	limit int,
) ([]string, string, error) {
	if now.IsZero() || since < 0 || limit <= 0 {
		return nil, "", errPage
	}

	if since == 0 || since > retention {
		since = retention
	}

	pos, err := parsePosition(cursor, now)
	if err != nil {
		return nil, "", err
	}

	dir, err := directory(root, false)
	if errors.Is(err, os.ErrNotExist) {
		if cursor != "" {
			return nil, "", errCursor
		}

		return nil, "", nil
	}

	if err != nil {
		return nil, "", err
	}

	result := page{start: now.Add(-since), now: now, limit: limit, records: nil, next: ""}

	for pos.hour.Add(time.Hour).After(result.start) {
		path := filepath.Join(dir, pos.hour.Format(hourLayout)+suffix)
		if err := result.readSegment(path, pos); err != nil {
			return nil, "", err
		}

		if result.next != "" {
			break
		}

		pos = position{hour: pos.hour.Add(-time.Hour), end: 0}
	}

	return result.records, result.next, nil
}

func (p *page) readSegment(path string, pos position) error {
	file, err := openSegment(path, os.O_RDONLY)
	if errors.Is(err, os.ErrNotExist) {
		if pos.end != 0 {
			return errCursor
		}

		return nil
	}

	if err != nil {
		return err
	}

	defer func() {
		if err := file.Close(); err != nil {
			storageLog.Warn("close activity segment", "path", path, "err", err)
		}
	}()

	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_SH); err != nil {
		return storageError("lock activity segment for reading", err)
	}

	end, err := completeEnd(file, false)
	if err != nil {
		return err
	}

	// Writers never change complete records. Release the lock before reading the page.
	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_UN); err != nil {
		return storageError("unlock activity segment", err)
	}

	if pos.end > end {
		storageLog.Error("check cursor", "offset", pos.end, "size", end, "err", errCursor)

		return fmt.Errorf("%w: offset exceeds the segment length", errCursor)
	}

	if pos.end > 0 {
		end = pos.end
	}

	return p.collect(file, pos.hour, end)
}

func (p *page) collect(file *os.File, hour time.Time, end int64) error {
	for end > 0 {
		offset, size, err := readFooter(file, end)
		if err != nil {
			return err
		}

		at := hour.Add(offset)
		start := end - footerSize - size
		if !at.Before(p.start) && !at.After(p.now) {
			if len(p.records) == p.limit {
				p.next = hour.Format(hourLayout) + ":" + strconv.FormatInt(end, 10)

				break
			}

			raw := make([]byte, size)
			if _, err := file.ReadAt(raw, start); err != nil {
				return storageError("read activity record", err)
			}

			if !validObject(raw) {
				storageLog.Error("read activity record", "offset", start, "err", errRecord)

				return fmt.Errorf("%w at byte %d", errRecord, start)
			}

			p.records = append(p.records, string(raw))
		}

		end = start
	}

	return nil
}

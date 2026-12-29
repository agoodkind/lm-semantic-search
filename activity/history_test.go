package activity_test

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"goodkind.io/lm-semantic-search/activity"
)

const (
	week  = 7 * 24 * time.Hour
	first = `{"job":"first"}`
	last  = `{"job":"last"}`
)

func eventTime() time.Time {
	return time.Date(2026, time.December, 27, 12, 15, 0, 123, time.UTC)
}

func appendEvent(t *testing.T, root string, at time.Time, raw string) {
	t.Helper()
	if err := activity.Append(root, at, []byte(raw)); err != nil {
		t.Fatalf("append event at %s: %v", at, err)
	}
}

func readPage(
	t *testing.T,
	root string,
	now time.Time,
	since time.Duration,
	cursor string,
	limit int,
	want ...string,
) string {
	t.Helper()
	got, next, err := activity.Read(root, now, since, cursor, limit)
	if err != nil {
		t.Fatalf("read activity: %v", err)
	}

	if !slices.Equal(got, want) {
		t.Fatalf("page %q did not match the %d expected records", cursor, len(want))
	}

	return next
}

func TestReadResumesAcrossAppendsAndHourBoundaries(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	at := eventTime()
	if next := readPage(t, root, at, 0, "", 2); next != "" {
		t.Fatalf("empty history returned cursor %q", next)
	}

	duplicate := " {\n \"state\": \"skipped\", \"id\": 123456789012345678901\n}\n"
	appendEvent(t, root, at.Add(-2*time.Hour), first)
	appendEvent(t, root, at, duplicate)
	appendEvent(t, root, at, duplicate)
	appendEvent(t, root, at, last)

	cursor := readPage(t, root, at, 0, "", 2, last, duplicate)
	if cursor == "" {
		t.Fatal("first page did not report more records")
	}

	appendEvent(t, root, at, `{"job":"new"}`)
	cursor = readPage(t, root, at, 0, cursor, 1, duplicate)
	if cursor == "" {
		t.Fatal("second page did not report the older hour")
	}

	if next := readPage(t, root, at, 0, cursor, 1, first); next != "" {
		t.Fatalf("last page returned cursor %q", next)
	}
}

func TestRetentionAfterRestartAndIdleTime(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	at := eventTime()
	appendEvent(t, root, at.Add(-week-time.Hour), first)
	appendEvent(t, root, at.Add(-week-time.Nanosecond), first)
	appendEvent(t, root, at.Add(-week), last)
	appendEvent(t, root, at, first)
	appendEvent(t, root, at.Add(time.Nanosecond), last)

	dir := filepath.Join(root, "activity")
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 2 {
		t.Fatalf("expected only the two active hours, got %d: %v", len(entries), err)
	}

	reopened := t.TempDir()

	for _, entry := range entries {
		path := filepath.Join(dir, entry.Name())
		info, err := os.Stat(path)
		if err != nil || info.Mode().Perm() != 0o600 {
			t.Fatalf("expected a private segment at %q: %v", path, err)
		}
	}

	info, err := os.Stat(dir)
	if err != nil || info.Mode().Perm() != 0o700 {
		t.Fatalf("expected a private activity directory: %v", err)
	}

	if err := os.Rename(dir, filepath.Join(reopened, "activity")); err != nil {
		t.Fatal(err)
	}

	readPage(t, reopened, at, 0, "", 10, first, last)
	readPage(t, reopened, at, time.Hour, "", 10, first)
	readPage(t, reopened, at.Add(week+time.Second), 0, "", 10)
}

func TestLargeRecordAndInterruptedAppend(t *testing.T) {
	t.Parallel()
	at := eventTime()
	root := t.TempDir()
	large := `{"text":"` + strings.Repeat("x", 5<<20) + `"}`
	appendEvent(t, root, at, large)
	dir := filepath.Join(root, "activity")
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("expected one segment: %v", err)
	}

	path := filepath.Join(dir, entries[0].Name())
	file, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}

	if _, err := file.WriteString(large[:len(large)-2]); err != nil {
		t.Fatal(err)
	}

	if err := file.Close(); err != nil {
		t.Fatal(err)
	}

	readPage(t, root, at, 0, "", 2, large)
	appendEvent(t, root, at, last)
	readPage(t, root, at, 0, "", 2, last, large)
}

func TestInvalidRecordsAndCursors(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	at := eventTime()

	for _, raw := range []string{"", "null", "[]", "42", "{", "{}{}", "{\"invalid\":\"\xff\"}"} {
		if err := activity.Append(root, at, []byte(raw)); err == nil {
			t.Errorf("Append accepted %q", raw)
		}
	}

	if err := activity.Append("", at, []byte(first)); err == nil {
		t.Fatal("Append accepted an empty state directory")
	}

	if err := activity.Append(root, time.Time{}, []byte(first)); err == nil {
		t.Fatal("Append accepted an empty timestamp")
	}

	appendEvent(t, root, at, first)

	for _, cursor := range []string{
		"../escape",
		"2026122712:-1",
		"2026122712:999999",
		"2026122712:34",
		"1970010100:40",
	} {
		if _, _, err := activity.Read(root, at, 0, cursor, 1); err == nil {
			t.Errorf("Read accepted invalid cursor %q", cursor)
		}
	}

	if _, _, err := activity.Read(root, at, 0, "", 0); err == nil {
		t.Fatal("Read accepted an empty page size")
	}

	if _, _, err := activity.Read(root, at, -time.Hour, "", 1); err == nil {
		t.Fatal("Read accepted a negative duration")
	}
}

func TestActivityRejectsDirectoryAndSegmentSymlinks(t *testing.T) {
	t.Parallel()
	at := eventTime()
	root := t.TempDir()
	dir := filepath.Join(root, "activity")
	if err := os.Symlink(t.TempDir(), dir); err != nil {
		t.Fatal(err)
	}

	if err := activity.Append(root, at, []byte(first)); err == nil {
		t.Fatal("Append followed a directory symlink")
	}

	root = t.TempDir()
	appendEvent(t, root, at, first)
	dir = filepath.Join(root, "activity")
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("expected one segment: %v", err)
	}

	path := filepath.Join(dir, entries[0].Name())
	target := filepath.Join(root, "private")
	if err := os.Rename(path, target); err != nil {
		t.Fatal(err)
	}

	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}

	if err := activity.Append(root, at, []byte(last)); err == nil {
		t.Fatal("Append followed a segment symlink")
	}

	if _, _, err := activity.Read(root, at, 0, "", 1); err == nil {
		t.Fatal("Read followed a segment symlink")
	}
}

func TestConcurrentWritersRetainEveryEvent(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	at := eventTime()
	const count = 100
	var writers sync.WaitGroup

	want := make([]string, count)
	for i := range count {
		raw := fmt.Sprintf(`{"event":%d}`, i)
		want[i] = raw
		writers.Go(func() {
			if err := activity.Append(root, at, []byte(raw)); err != nil {
				t.Errorf("append %s: %v", raw, err)
			}
		})
	}

	writers.Wait()

	got, next, err := activity.Read(root, at, 0, "", count)
	if err != nil || next != "" {
		t.Fatalf("read all events: next=%q, err=%v", next, err)
	}

	slices.Sort(got)
	slices.Sort(want)
	if !slices.Equal(got, want) {
		t.Fatalf(
			"writers recorded %d events, expected each of %d events exactly once",
			len(got),
			count,
		)
	}
}

package localvec

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func seededCollection(t *testing.T) *collection {
	t.Helper()
	stored := newCollection("sample", filepath.Join(t.TempDir(), "sample"))
	rows := make([]row, minimumRows)

	for i := range rows {
		rows[i].ID = string(rune('a' + i))
		rows[i].Vector = []float32{1, 0}
	}

	if err := stored.persistLocked(rows); err != nil {
		t.Fatal(err)
	}

	return stored
}

func replaceFirst(t *testing.T, stored *collection, value string) {
	t.Helper()
	rows := cloneRows(stored.rows)
	rows[0].Content = value
	rows[0].Vector = []float32{-1, 0}
	if err := stored.persistLocked(rows); err != nil {
		t.Fatal(err)
	}
}

func reopen(t *testing.T, stored *collection, want string) *collection {
	t.Helper()
	if err := recoverCollectionDirectory(stored.path); err != nil {
		t.Fatal(err)
	}

	fresh := newCollection(stored.name, stored.path)
	matches, _, _, err := fresh.nearest([]float32{-1, 0}, 1)
	if err != nil || len(matches) == 0 || matches[0].Content != want {
		t.Fatalf("reopened search returned %v, %v", matches, err)
	}

	return fresh
}

func TestInterruptedJournal(t *testing.T) {
	t.Parallel()
	stored := seededCollection(t)
	replaceFirst(t, stored, "committed")
	tmp := filepath.Join(stored.path, segmentName(2)+".tmp")
	if err := os.WriteFile(tmp, []byte("partial"), 0o600); err != nil {
		t.Fatal(err)
	}

	stored = reopen(t, stored, "committed")
	replaceFirst(t, stored, "second")
	stored = reopen(t, stored, "second")
	path := filepath.Join(stored.path, segmentName(1))
	if err := os.Truncate(path, 5); err != nil {
		t.Fatal(err)
	}

	fresh := newCollection(stored.name, stored.path)
	if err := fresh.loadLocked(); !errors.Is(err, errJournal) {
		t.Fatalf("damaged journal: %v", err)
	}
}

func TestJournalAppendAndDelete(t *testing.T) {
	t.Parallel()
	stored := seededCollection(t)
	existing := stored.rows[0]
	added := existing
	added.Label = 0
	added.ID = "replacement"
	added.Content = "added"
	added.Vector = []float32{-1, 0}
	if err := stored.appendLocked([]row{added}); err != nil {
		t.Fatal(err)
	}

	stored = reopen(t, stored, "added")
	kept := make([]row, 0, len(stored.rows))

	for _, item := range stored.rows {
		if item.Label != existing.Label {
			kept = append(kept, item)
		}
	}

	if err := stored.persistLocked(kept); err != nil {
		t.Fatal(err)
	}

	stored = reopen(t, stored, "added")
	if stored.index.Contains(existing.Label) || len(stored.rows) != minimumRows {
		t.Fatal("replay restored a deleted row")
	}

	if err := os.Remove(filepath.Join(stored.path, segmentName(1))); err != nil {
		t.Fatal(err)
	}

	fresh := newCollection(stored.name, stored.path)
	if err := fresh.loadLocked(); !errors.Is(err, errJournal) {
		t.Fatalf("missing journal entry: %v", err)
	}
}

func TestSnapshotSwapRecovery(t *testing.T) {
	t.Parallel()
	stored := seededCollection(t)

	for i := range journalLimit - 1 {
		replaceFirst(t, stored, strconv.Itoa(i))
	}

	stored = reopen(t, stored, stored.rows[0].Content)
	backup := stored.path + backupCollectionSuffix
	if err := os.Rename(stored.path, backup); err != nil {
		t.Fatal(err)
	}

	stored = reopen(t, stored, stored.rows[0].Content)
	replaceFirst(t, stored, "compact")
	if _, err := os.Stat(filepath.Join(stored.path, segmentName(1))); !errors.Is(
		err,
		os.ErrNotExist,
	) {
		t.Fatalf("journal survived compaction: %v", err)
	}

	if err := os.Mkdir(backup, 0o700); err != nil {
		t.Fatal(err)
	}

	stored = reopen(t, stored, "compact")
	replaceFirst(t, stored, "next")
	reopen(t, stored, "next")
}

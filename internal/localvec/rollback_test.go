package localvec

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestFailedReplacementKeepsCommittedGraph(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	saved := filepath.Join(root, "saved")
	stored := newCollection("sample", saved)
	rows := make([]row, 20)

	for i := range rows {
		rows[i].ID = string(rune('a' + i))
		rows[i].Vector = []float32{1, float32(i)}
	}

	if err := stored.persistLocked(rows); err != nil {
		t.Fatal(err)
	}

	// Cosine distance can round away from zero even for identical vectors.
	query := []float32{1, 0}
	before, baseline, exists, err := stored.nearest(query, 1)
	if err != nil || !exists || len(before) != 1 || before[0].ID != "a" ||
		!slices.Equal(before[0].Vector, query) || len(baseline) != 1 {
		t.Fatalf("unexpected initial match: %v %v %v", before, baseline, err)
	}

	// A regular file in place of a parent directory prevents any write.
	blocker := filepath.Join(root, "blocker")
	if err := os.WriteFile(blocker, nil, 0o600); err != nil {
		t.Fatal(err)
	}

	stored.path = filepath.Join(blocker, "collection")
	rows[0].Vector = []float32{-1, 0}
	if err := stored.persistLocked(rows); err == nil {
		t.Fatal("expected a write failure")
	}

	stored.path = saved
	keys, distances, exists, err := stored.nearest(query, 1)
	if err != nil || !exists || len(keys) != 1 || keys[0].ID != "a" ||
		!slices.Equal(keys[0].Vector, query) || !slices.Equal(distances, baseline) {
		t.Fatalf("committed match missing after failed write: %v %v %v", keys, distances, err)
	}
}

package localvec

import (
	"os"
	"path/filepath"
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
	keys, distances, exists, err := stored.nearest([]float32{1, 0}, 1)
	if err != nil || !exists || len(keys) != 1 || keys[0].ID != "a" || distances[0] != 0 {
		t.Fatalf("committed match missing after failed write: %v %v %v", keys, distances, err)
	}
}

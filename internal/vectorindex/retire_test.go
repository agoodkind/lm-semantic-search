package vectorindex

import (
	"path/filepath"
	"slices"
	"testing"
)

func TestRetiredKeysAfterReload(t *testing.T) {
	t.Parallel()

	index, err := New(2)
	if err != nil {
		t.Fatal(err)
	}

	for key := range uint64(20) {
		if err := index.Add(key, []float32{1, float32(key)}); err != nil {
			t.Fatal(err)
		}
	}

	if err := index.Add(20, []float32{1, 0}); err != nil {
		t.Fatal(err)
	}

	if !index.Retire([]uint64{0, 1}) {
		t.Fatal("small update requested a rebuild")
	}

	if err := index.Add(0, []float32{-1, 0}); err != nil {
		t.Fatal(err)
	}

	path := filepath.Join(t.TempDir(), "graph")
	if err := index.Save(path); err != nil {
		t.Fatal(err)
	}

	loaded, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}

	if loaded.Retire([]uint64{2, 3}) || !loaded.Contains(2) || !loaded.Contains(3) {
		t.Fatal("exceeding a retirement budget must preserve every active key")
	}

	for _, query := range []struct {
		vector []float32
		want   uint64
	}{
		{vector: []float32{1, 0}, want: 20},
		{vector: []float32{-1, 0}, want: 0},
	} {
		keys, _, err := loaded.Search(query.vector, 20)
		if err != nil || len(keys) != 20 || keys[0] != query.want ||
			slices.Contains(keys, uint64(1)) {
			t.Fatalf("search got %v, %v", keys, err)
		}
	}
}

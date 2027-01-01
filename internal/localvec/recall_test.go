//go:build graphbench && (darwin || linux)

package localvec

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"syscall"
	"testing"
	"time"
)

// Use a copy of a local metadata file. Each run excludes initial indexing
// and compares both strategies on identical vectors and replacement labels.
func TestGraphComparison(t *testing.T) {
	const size = 5000
	const queries = 200
	const width = 96
	const edits = 3
	rows, _, _, err := readRows(os.Getenv("LMS_BENCH_ROWS"))
	if err != nil || len(rows) < size+queries+edits*width {
		t.Fatalf("need more input rows: %d, %v", len(rows), err)
	}
	rng := rand.New(rand.NewPCG(12, 34))
	rng.Shuffle(len(rows), func(i, j int) { rows[i], rows[j] = rows[j], rows[i] })
	current := slices.Clone(rows[:size])
	root := t.TempDir()
	seed := newCollection("seed", filepath.Join(root, "seed"))
	if err := seed.persistLocked(current); err != nil {
		t.Fatal(err)
	}
	stores := []*collection{
		newCollection("incremental", filepath.Join(root, "incremental")),
		newCollection("full", filepath.Join(root, "full")),
	}
	for _, store := range stores {
		if err := os.CopyFS(store.path, os.DirFS(seed.path)); err != nil {
			t.Fatal(err)
		}
		if err := store.loadLocked(); err != nil {
			t.Fatal(err)
		}
	}
	for round := range edits {
		start := round * width
		copy(current[start:start+width], rows[size+start:size+start+width])
		for i := range stores {
			store := stores[(round+i)%2]
			if store.name == "full" {
				store.index.Close()
				store.index = nil
			}
			cpu := processTime(t)
			began := time.Now()
			if err := store.persistLocked(current); err != nil {
				t.Fatal(err)
			}
			wall := time.Since(began)
			t.Logf("%s round=%d elapsed=%s cpu=%s", store.name, round+1, wall, processTime(t)-cpu)
		}
	}
	for _, store := range stores {
		store.discardLoadedLocked()
		if err := store.loadLocked(); err != nil {
			t.Fatal(err)
		}
	}
	compareRecall(t, stores, current, rows[len(rows)-queries:])
}

func processTime(t *testing.T) time.Duration {
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		t.Fatal(err)
	}
	return time.Duration(usage.Utime.Nano() + usage.Stime.Nano())
}

func compareRecall(t *testing.T, stores []*collection, current, queries []row) {
	const k = 10
	hits := make([]int, len(stores))
	elapsed := make([]time.Duration, len(stores))
	for _, query := range queries {
		exact, err := scoreExactRows(t.Context(), "reference", current, query.Vector)
		if err != nil {
			t.Fatal(err)
		}
		sortScoredRows(exact)
		for i, store := range stores {
			started := time.Now()
			found, err := scoreApproximateRowsAdaptive(
				store,
				query.Vector,
				len(current),
				k,
				func(matches []scoredRow, limit int) []scoredRow {
					return matches[:min(limit, len(matches))]
				},
			)
			if err != nil {
				t.Fatal(err)
			}
			elapsed[i] += time.Since(started)
			for _, hit := range found {
				for _, target := range exact[:k] {
					if target.stored.Label == hit.stored.Label {
						hits[i]++
						break
					}
				}
			}
		}
	}
	for i, store := range stores {
		t.Logf("%s recall@10=%d/%d lookup=%s", store.name, hits[i], len(queries)*k, elapsed[i])
	}
}

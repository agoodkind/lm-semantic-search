//go:build graphbench && (darwin || linux)

package localvec

import (
	"cmp"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"
)

// Run with a private copy of LMS_BENCH_ROWS and a separate test volume.
func TestPersistenceComparison(t *testing.T) {
	const size = 6085
	const rounds = 5
	const edits = 33
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	all, _, _, err := readRows(os.Getenv("LMS_BENCH_ROWS"))
	must(err)
	if len(all) < size+rounds*104+edits {
		t.Fatal("insufficient benchmark rows")
	}
	random := rand.New(rand.NewPCG(15, 71))
	random.Shuffle(len(all), func(i, j int) { all[i], all[j] = all[j], all[i] })
	root := t.TempDir()
	seed := newCollection("seed", filepath.Join(root, "seed"))
	must(seed.persistLocked(all[:size]))
	stores := []*collection{
		newCollection("full", filepath.Join(root, "full")),
		newCollection("journal", filepath.Join(root, "journal")),
	}
	for _, s := range stores {
		must(os.CopyFS(s.path, os.DirFS(seed.path)))
		must(s.loadLocked())
	}
	next := slices.Clone(all[:size])
	pos := 0
	for step := 1; step <= edits; step++ {
		width := 1
		if step <= rounds*3 {
			width = []int{1, 7, 96}[(step-1)%3]
		}
		copy(next[pos:pos+width], all[size+pos:size+pos+width])
		pos += width
		for i := range stores {
			s := stores[(i+step)%2]
			// Staging collections always persist complete replacement snapshots.
			s.staging = s.name == "full"
			cpu := processTime(t)
			started := time.Now()
			must(s.persistLocked(next))
			elapsed := time.Since(started)
			cost := processTime(t) - cpu
			files := []string{metadataFileName, indexFileName}
			if s.journal.count > 0 {
				files = []string{segmentName(s.journal.count)}
			}
			var written int64
			for _, name := range files {
				info, err := os.Stat(filepath.Join(s.path, name))
				must(err)
				written += info.Size()
			}
			fmt.Printf(
				"WRITE %d %d %s %.6f %.6f %d %d\n",
				step,
				width,
				s.name,
				elapsed.Seconds(),
				cost.Seconds(),
				written,
				s.journal.count,
			)
		}
		if step == 15 || step == 31 || step == 32 || step == 33 {
			expected := slices.Clone(next)
			slices.SortFunc(expected, func(a, b row) int { return cmp.Compare(a.Label, b.Label) })
			for _, s := range stores {
				s.discardLoadedLocked()
				cpu := processTime(t)
				started := time.Now()
				must(s.loadLocked())
				fmt.Printf(
					"OPEN %d %s %.6f %.6f\n",
					step,
					s.name,
					time.Since(started).Seconds(),
					(processTime(t) - cpu).Seconds(),
				)
				if !reflect.DeepEqual(s.rows, expected) {
					t.Fatal("replayed rows differ from expected values")
				}
				must(validateVectorIndexRows(s.name, s.rows, s.index))
			}
		}
	}
}

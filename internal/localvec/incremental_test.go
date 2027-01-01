package localvec

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

func BenchmarkStageReindexAddFiles(b *testing.B) {
	for _, size := range []int{512, 4096} {
		for _, replace := range []bool{false, true} {
			if replace {
				b.Run(
					fmt.Sprintf("rows=%d/grouped", size),
					func(b *testing.B) { benchmarkChanges(b, size, true, true) },
				)
			}

			b.Run(
				fmt.Sprintf("rows=%d/replace=%t", size, replace),
				func(b *testing.B) { benchmarkChanges(b, size, replace, false) },
			)
		}
	}
}

func benchmarkChanges(b *testing.B, seedCount int, replace, grouped bool) {
	const (
		addedFiles    = 24
		chunksPerFile = 4
		dimensions    = 768
	)
	totalRows := seedCount + addedFiles*chunksPerFile
	want := totalRows
	if replace {
		want = seedCount
	}

	source := rand.New(rand.NewPCG(1, 2))
	reuse := make(map[string]model.ReuseVector, totalRows)

	rows := make([]model.StoredChunk, totalRows)

	for index := range rows {
		vector := make([]float32, dimensions)

		for position := range vector {
			vector[position] = source.Float32() - 0.5
		}

		content := fmt.Sprintf("const Value = %d", index)
		path := "seed.go"
		if replace && index < addedFiles*chunksPerFile {
			path = fmt.Sprintf("file-%d.go", index/chunksPerFile)
		}

		if index >= seedCount {
			path = fmt.Sprintf("file-%d.go", (index-seedCount)/chunksPerFile)
		}

		reuse[semantic.ContentVectorKey(content)] = model.ReuseVector{Vector: vector}
		rows[index] = model.StoredChunk{RelativePath: path, Content: content}
	}

	ctx := b.Context()
	root := b.TempDir()
	stage := func(store *Store, chunks []model.StoredChunk) {
		b.Helper()
		var paths []string

		for _, chunk := range chunks {
			if len(paths) == 0 || paths[len(paths)-1] != chunk.RelativePath {
				paths = append(paths, chunk.RelativePath)
			}
		}

		removal := semantic.RemovePaths(paths)
		if err := store.StageReindex(
			ctx,
			root,
			chunks,
			removal,
			nil,
			reuse,
			semantic.CodeColumns(),
		); err != nil {
			b.Fatal(err)
		}
	}

	b.ReportAllocs()

	for b.Loop() {
		b.StopTimer()
		store, err := newStoreWithProvider(
			config.Config{StateRoot: b.TempDir()},
			&fakeEmbeddingProvider{},
		)
		if err != nil {
			b.Fatal(err)
		}

		stage(store, rows[:seedCount])
		b.StartTimer()

		if grouped {
			stage(store, rows[seedCount:])
		} else {
			for start := seedCount; start < totalRows; start += chunksPerFile {
				stage(store, rows[start:start+chunksPerFile])
			}
		}

		if err := store.PromoteStaging(ctx, root); err != nil {
			b.Fatal(err)
		}

		b.StopTimer()
		if count, err := store.Count(ctx, root); err != nil || int(count) != want {
			b.Fatalf("promoted %d rows, want %d: %v", count, want, err)
		}

		b.StartTimer()
	}
}

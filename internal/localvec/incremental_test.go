package localvec

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

// BenchmarkStageReindexAddFiles measures 24 file writes and promotion.
// Each iteration starts with 4096 rows and reuses all precomputed vectors.
func BenchmarkStageReindexAddFiles(b *testing.B) {
	const (
		seedCount     = 4096
		addedFiles    = 24
		chunksPerFile = 4
		dimensions    = 768
		totalRows     = seedCount + addedFiles*chunksPerFile
	)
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
		removal := semantic.RemovePaths([]string{chunks[0].RelativePath})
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

		for start := seedCount; start < totalRows; start += chunksPerFile {
			stage(store, rows[start:start+chunksPerFile])
		}

		if err := store.PromoteStaging(ctx, root); err != nil {
			b.Fatal(err)
		}

		b.StopTimer()
		if count, err := store.Count(ctx, root); err != nil || count != totalRows {
			b.Fatalf("promoted %d rows, want %d: %v", count, totalRows, err)
		}

		b.StartTimer()
	}
}

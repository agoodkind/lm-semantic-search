package localvec

import (
	"errors"
	"strings"
	"testing"

	"goodkind.io/gksyntax/chunk"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

func TestRustNestedCallsStageOnce(t *testing.T) {
	ctx := t.Context()
	const path = "case.rs"
	source := "fn example() { outer(middle(inner({\n" + strings.Repeat("work();\n", 500) + "}))) }"
	result, err := chunk.NewDispatcher().SplitFileWithType(ctx, path, []byte(source), "ast")
	if err != nil {
		t.Fatal(err)
	}

	var chunks []model.StoredChunk

	for _, part := range result.Chunks {
		if part.Content == ")\n)" {
			chunks = append(
				chunks,
				model.StoredChunk{
					RelativePath: path,
					StartLine:    safeInt32(part.StartLine),
					EndLine:      safeInt32(part.EndLine),
					Content:      part.Content,
				},
			)
		}
	}

	if len(chunks) != 2 {
		t.Fatalf("got %d repeated closers, want 2", len(chunks))
	}

	cfg := config.Config{StateRoot: t.TempDir()}
	provider := &recordingEmbeddingProvider{}
	open := func() *Store {
		t.Helper()
		store, err := newStoreWithProvider(cfg, provider)
		if err != nil {
			t.Fatal(err)
		}

		return store
	}
	store := open()
	root := t.TempDir()
	seed := []model.StoredChunk{{RelativePath: "other.rs", Content: "seed"}}
	columns := semantic.CodeColumns()
	if err := store.StageReindex(
		ctx,
		root,
		seed,
		semantic.Removal{},
		nil,
		nil,
		columns,
	); err != nil {
		t.Fatal(err)
	}

	removal := semantic.RemovePaths([]string{path})
	var progress semantic.Progress
	report := func(p semantic.Progress) { progress = p }
	if err := store.StageReindex(ctx, root, chunks, removal, report, nil, columns); err != nil {
		t.Fatal(err)
	}

	if len(provider.embedded) != 2 || progress.ChunksEmbedded != 1 ||
		progress.CollectionRowsWritten != 1 {
		t.Fatalf("inputs %v, progress %+v", provider.embedded, progress)
	}

	store = open()
	if err := store.PromoteStaging(ctx, root); err != nil {
		t.Fatal(err)
	}

	if err := store.Reindex(ctx, root, chunks, removal, report, nil, columns); err != nil {
		t.Fatal(err)
	}

	hits, err := open().Search(ctx, root, ")\n)", 5, nil, path)
	if err != nil || len(hits) != 1 || hits[0].Content != ")\n)" {
		t.Fatalf("hits %v, error %v", hits, err)
	}
}

func TestDistinctPositionsAndConflicts(t *testing.T) {
	ctx := t.Context()
	provider := &recordingEmbeddingProvider{}
	store, err := newStoreWithProvider(config.Config{StateRoot: t.TempDir()}, provider)
	if err != nil {
		t.Fatal(err)
	}

	root := t.TempDir()
	chunks := []model.StoredChunk{
		{RelativePath: "main.go", Content: "same", StartLine: 1},
		{RelativePath: "main.go", Content: "same", StartLine: 2},
		{RelativePath: "main.go", Content: "same", StartLine: 2, SplitPart: 1},
	}
	chunks = append(chunks, chunks[0])
	stage := func() error {
		return store.StageReindex(
			ctx,
			root,
			chunks,
			semantic.Removal{},
			nil,
			nil,
			semantic.CodeColumns(),
		)
	}
	if err := stage(); err != nil {
		t.Fatal(err)
	}

	chunks[3].Language = "other"
	if err := stage(); !errors.Is(err, errConflictingChunk) {
		t.Fatal("accepted conflicting language for one identifier")
	}

	if len(provider.embedded) != 3 {
		t.Fatalf("embedded %d inputs, want 3", len(provider.embedded))
	}

	// An unsplit "1:same" and split part 1 of "same" share a legacy ID.
	chunks = []model.StoredChunk{{RelativePath: "main.go", Content: "1:same", StartLine: 2}}
	if err := stage(); !errors.Is(err, errConflictingChunk) {
		t.Fatal("overwrote a different stored chunk")
	}

	if err := store.PromoteStaging(ctx, root); err != nil {
		t.Fatal(err)
	}

	hits, err := store.Search(ctx, root, "same", 5, nil, "")
	if err != nil || len(hits) != 3 {
		t.Fatalf("hits %v, error %v", hits, err)
	}
}

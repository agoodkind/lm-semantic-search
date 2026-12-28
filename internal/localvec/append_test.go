package localvec

import (
	"os"
	"path/filepath"
	"testing"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
	"goodkind.io/lm-semantic-search/internal/vectorindex"
)

func TestStageReindexAppendsRowsUntilPromotion(t *testing.T) {
	t.Parallel()

	for _, restart := range []bool{false, true} {
		name := "continuous"
		if restart {
			name = "restart before promotion"
		}

		t.Run(
			name,
			func(t *testing.T) {
				testAppendAndPromote(t, restart)
			},
		)
	}
}

func testAppendAndPromote(t *testing.T, restart bool) {
	t.Helper()

	ctx := t.Context()
	cfg := config.Config{StateRoot: t.TempDir()}
	provider := &fakeEmbeddingProvider{
		vectors: map[string][]float32{
			"first":  {1, 0},
			"second": {0, 1},
			"third":  {0.5, 0.5},
		},
	}
	openStore := func() *Store {
		t.Helper()
		store, err := newStoreWithProvider(cfg, provider)
		if err != nil {
			t.Fatal(err)
		}

		return store
	}

	store := openStore()
	root := t.TempDir()
	live := filepath.Join(store.root, store.CollectionName(root))
	staging := live + stagingCollectionSuffix
	stage := func(content string) {
		t.Helper()
		path := content + ".go"
		chunks := []model.StoredChunk{{Content: content, RelativePath: path}}
		removal := semantic.RemovePaths([]string{path})
		if err := store.StageReindex(
			ctx,
			root,
			chunks,
			removal,
			nil,
			nil,
			semantic.CodeColumns(),
		); err != nil {
			t.Fatal(err)
		}
	}

	stage("first")
	metadata := filepath.Join(staging, metadataFileName)
	before, err := os.Stat(metadata)
	if err != nil {
		t.Fatal(err)
	}

	stage("second")
	after, err := os.Stat(metadata)
	if err != nil {
		t.Fatal(err)
	}

	if !os.SameFile(before, after) || after.Size() <= before.Size() {
		t.Fatal("staging a new file must append to the existing row file")
	}

	// A restart must recover the second vector from the durable rows.
	assertSavedIndexSize(t, staging, 1)
	if restart {
		// Simulate an interruption after the JSON object but before its newline.
		if err := os.Truncate(metadata, after.Size()-1); err != nil {
			t.Fatal(err)
		}

		store = openStore()
	}

	if err := store.PromoteStaging(ctx, root); err != nil {
		t.Fatal(err)
	}

	assertSavedIndexSize(t, live, 2)
	added := []model.StoredChunk{{Content: "third", RelativePath: "third.go"}}
	if err := store.Reindex(
		ctx,
		root,
		added,
		semantic.Removal{},
		nil,
		nil,
		semantic.CodeColumns(),
	); err != nil {
		t.Fatal(err)
	}

	assertSavedIndexSize(t, live, 3)
	reuse, err := store.LoadReuseVectorsForContents(ctx, store.CollectionName(root), added)
	if err != nil {
		t.Fatal(err)
	}

	if _, found := reuse[semantic.ContentVectorKey("third")]; !found {
		t.Fatal("the new vector is missing from the live reuse index")
	}

	hits, err := openStore().Search(ctx, root, "second", 1, nil, "")
	if err != nil {
		t.Fatal(err)
	}

	if len(hits) != 1 || hits[0].Content != "second" {
		t.Fatalf("search after restart returned %v, want the appended row", hits)
	}
}

func assertSavedIndexSize(t *testing.T, directory string, expected int) {
	t.Helper()
	index, err := vectorindex.Load(filepath.Join(directory, indexFileName))
	if err != nil {
		t.Fatal(err)
	}

	defer index.Close()
	if size := index.Size(); size != expected {
		t.Fatalf("the saved graph contains %d keys, want %d", size, expected)
	}
}

package localvec

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

func localTestStore(t *testing.T, dir string) *Store {
	t.Helper()
	provider := &fakeEmbeddingProvider{
		vectors: map[string][]float32{"first": {1, 0}, "find": {1, 0}},
	}

	store, err := newStoreWithProvider(config.Config{StateRoot: dir}, provider)
	if err != nil {
		t.Fatal(err)
	}

	return store
}

func stageOneFile(t *testing.T, store *Store, path string) {
	t.Helper()
	files := []model.StoredChunk{{Content: "first", RelativePath: "one.go"}}
	err := store.StageReindex(
		t.Context(),
		path,
		files,
		semantic.Removal{},
		nil,
		nil,
		semantic.CodeColumns(),
	)
	if err != nil {
		t.Fatal(err)
	}
}

func assertState(t *testing.T, store *Store, path string, want semantic.CollectionState) {
	t.Helper()
	observation, err := store.ObserveCollection(t.Context(), path)
	if err != nil || observation.State != want {
		t.Fatalf("observation = %+v, %v, want %s", observation, err, want)
	}

	exists, loaded, err := store.CollectionState(t.Context(), path)
	if err != nil || exists != (want != semantic.CollectionStateAbsent) ||
		loaded != (want == semantic.CollectionStateReady) {
		t.Fatalf("exists=%t loaded=%t err=%v, want %s", exists, loaded, err, want)
	}
}

func TestStatusDoesNotLoadOrRefreshLocalIndex(t *testing.T) {
	synctest.Test(
		t,
		func(t *testing.T) {
			dir := t.TempDir()
			store := localTestStore(t, dir)
			root := t.TempDir()
			ctx := t.Context()
			name := store.CollectionName(root)
			assertState(t, store, root, semantic.CollectionStateAbsent)
			stageOneFile(t, store, root)
			if err := store.PromoteStaging(ctx, root); err != nil {
				t.Fatal(err)
			}

			assertState(t, store, root, semantic.CollectionStateReady)
			<-time.After(localIdleTimeout / 2)
			facts, err := store.InspectCollection(ctx, name)
			if err != nil || !facts.RowsKnown || facts.Rows != 1 {
				t.Fatalf("inspect = %+v, %v", facts, err)
			}

			<-time.After(localIdleTimeout / 2)
			synctest.Wait()
			assertState(t, store, root, semantic.CollectionStateIdle)

			store = localTestStore(t, dir)
			facts, err = store.InspectCollection(ctx, name)
			if err != nil || !facts.Exists || facts.RowsKnown {
				t.Fatalf("cold inspect = %+v, %v", facts, err)
			}

			count, err := store.Count(ctx, root)
			if err != nil || count != 1 {
				t.Fatalf("count = %d, %v", count, err)
			}

			assertState(t, store, root, semantic.CollectionStateIdle)

			search := func() {
				t.Helper()
				hits, err := store.Search(ctx, root, "find", 1, nil, "")
				if err != nil || len(hits) != 1 || hits[0].Content != "first" {
					t.Fatalf("search = %+v, %v", hits, err)
				}
			}

			search()
			<-time.After(localIdleTimeout / 2)
			search()
			<-time.After(localIdleTimeout / 2)
			synctest.Wait()
			assertState(t, store, root, semantic.CollectionStateReady)
			lease, err := store.AcquireCollection(ctx, name)
			if err != nil {
				t.Fatal(err)
			}

			<-time.After(localIdleTimeout)
			synctest.Wait()
			assertState(t, store, root, semantic.CollectionStateReady)
			lease.Release()
			<-time.After(localIdleTimeout)
			synctest.Wait()
			assertState(t, store, root, semantic.CollectionStateIdle)
			search()
		},
	)
}

func TestStagingPinSurvivesDiscardAndPromotion(t *testing.T) {
	synctest.Test(
		t,
		func(t *testing.T) {
			store := localTestStore(t, t.TempDir())
			root := t.TempDir()
			ctx := t.Context()
			pin, err := store.PinStaging(ctx, root)
			if err != nil {
				t.Fatal(err)
			}

			if err := store.DropStaging(ctx, root); err != nil {
				t.Fatal(err)
			}

			stageOneFile(t, store, root)
			<-time.After(localIdleTimeout)
			synctest.Wait()
			stage, err := store.observe(ctx, store.CollectionName(root), true)
			if err != nil || stage.State != semantic.CollectionStateReady {
				t.Fatalf("pinned build = %+v, %v", stage, err)
			}

			if err := store.PromoteStaging(ctx, root); err != nil {
				t.Fatal(err)
			}

			pin.ReleaseContext(ctx)
			if exists, err := store.HasStaging(ctx, root); err != nil || exists {
				t.Fatalf("staging exists=%t, %v", exists, err)
			}

			<-time.After(localIdleTimeout)
			synctest.Wait()
			assertState(t, store, root, semantic.CollectionStateIdle)
		},
	)
}

func TestColdInspectionDistinguishesEmptyAndIncomplete(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	store := localTestStore(t, dir)
	root := t.TempDir()
	name := store.CollectionName(root)
	stored, err := store.collectionForName(name, false)
	if err != nil {
		t.Fatal(err)
	}

	if err := stored.ensure(2); err != nil {
		t.Fatal(err)
	}

	cold := localTestStore(t, dir)
	facts, err := cold.InspectCollection(t.Context(), name)
	if err != nil || !facts.Exists || !facts.RowsKnown || facts.Rows != 0 {
		t.Fatalf("empty index = %+v, %v", facts, err)
	}

	if err := os.Remove(filepath.Join(stored.path, metadataFileName)); err != nil {
		t.Fatal(err)
	}

	if _, err := cold.InspectCollection(t.Context(), name); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing metadata returned %v", err)
	}
}

func TestColdCountReplaysJournalLabels(t *testing.T) {
	t.Parallel()
	stored := seededCollection(t)
	replaceFirst(t, stored, "replacement")
	rows := cloneRows(stored.rows[:len(stored.rows)-1])

	for _, id := range []string{"new", "another"} {
		rows = append(rows, row{ID: id, Content: id, Vector: []float32{0, 1}})
	}

	if err := stored.persistLocked(rows); err != nil {
		t.Fatal(err)
	}

	cold := newCollection(stored.name, stored.path)
	count, exists, err := cold.rowCount()
	if err != nil || !exists || int(count) != len(rows) {
		t.Fatalf("count = %d, exists=%t, err=%v", count, exists, err)
	}

	if cold.loaded || cold.index != nil || cold.rows != nil {
		t.Fatal("count loaded the index")
	}

	if err := os.Truncate(filepath.Join(stored.path, segmentName(1)), 1); err != nil {
		t.Fatal(err)
	}

	fresh := newCollection(stored.name, stored.path)
	if _, _, err := fresh.rowCount(); !errors.Is(err, errJournal) {
		t.Fatalf("corrupt journal returned %v", err)
	}
}

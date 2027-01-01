package daemon

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"goodkind.io/lm-semantic-search/internal/merkle"
	"goodkind.io/lm-semantic-search/internal/model"
)

func TestLocalReplacementsCheckpointTogether(t *testing.T) {
	for _, fail := range []bool{false, true} {
		name := "success"
		if fail {
			name = "failure"
		}

		t.Run(
			name,
			func(t *testing.T) {
				manager, cfg, root := newTestManager(t)
				store := &fakeSemantic{}
				manager.semantic = store
				write := func(content string) {
					for _, path := range []string{"main.go", "other.go"} {
						if err := os.WriteFile(
							filepath.Join(root, path),
							[]byte(content),
							0o600,
						); err != nil {
							t.Fatal(err)
						}
					}
				}

				write("package main\n")
				_, _, _, _, err := manager.StartIndex(
					t.Context(),
					root,
					testClientInfo(),
					defaultIndexConfig(),
					false,
					emptyAdmissionBudget,
				)
				if err != nil {
					t.Fatal(err)
				}

				waitForCodebaseStatus(t, manager, root, model.CodebaseStatusIndexed)
				base, _, _, _, err := manager.GetIndex(t.Context(), root)
				if err != nil {
					t.Fatal(err)
				}

				snapshot := func() map[string]string {
					s, err := merkle.ReadSnapshot(
						t.Context(),
						filepath.Join(cfg.MerkleDir, base.ID+".json"),
					)
					if err != nil {
						t.Fatal(err)
					}

					return s.Files
				}

				before := snapshot()
				store.reindexCalls = nil
				want := model.CodebaseStatusIndexed
				if fail {
					want = model.CodebaseStatusFailed
					store.reindex = func(context.Context, string, []model.StoredChunk, []string) error {
						return errors.New("write failed")
					}
				}

				write("package main\nconst Updated = 1\n")
				NewBackgroundSync(cfg, manager).runSyncAll(t.Context(), "test")
				waitForCodebaseStatus(t, manager, root, want)
				after := snapshot()
				store.mu.Lock()
				defer store.mu.Unlock()
				if len(store.reindexCalls) != 1 || len(store.reindexCalls[0].Removed) != 2 {
					t.Fatalf("writes: %+v", store.reindexCalls)
				}

				for _, path := range []string{"main.go", "other.go"} {
					if after[path] == "" || (after[path] == before[path]) != fail {
						t.Errorf("wrong checkpoint for %s", path)
					}
				}
			},
		)
	}
}

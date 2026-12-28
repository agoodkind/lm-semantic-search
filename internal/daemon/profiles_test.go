package daemon

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
	"goodkind.io/lm-semantic-search/internal/store"
)

func setupProfileSwitch(t *testing.T) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CONTEXTD_CONFIG_ROOT", t.TempDir())
	t.Setenv("CLAUDE_CONTEXTD_STATE_ROOT", t.TempDir())
	t.Setenv("CLAUDE_CONTEXTD_CONTEXT_ROOT", t.TempDir())
	t.Setenv("EMBEDDING_PROVIDER", "OpenAI")
	t.Setenv("EMBEDDING_MODEL", "standard-test-model")
}

func TestProfileSwitchSharesTrackingAndPreservesLegacyState(t *testing.T) {
	setupProfileSwitch(t)
	t.Setenv("CLAUDE_CONTEXT_PROFILE", config.ProfileOffline)
	cfg, err := config.Default()
	if err != nil {
		t.Fatal(err)
	}

	ctx := t.Context()
	newRepo := func() model.Codebase {
		t.Helper()
		path, err := canonicalizePath(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}

		return newCodebaseRecord(path)
	}
	repo := newRepo()
	repo.Status = model.CodebaseStatusIndexed
	repo.EffectiveConfig.VectorBackend = model.VectorBackendMilvus
	repo.AutoIndexingPaused = true
	doc := newCodebaseRecord("chat:///history")
	doc.Kind = model.CodebaseKindDocument
	removed := newRepo()
	removed.AutoIndexingPaused = true
	legacy := model.RegistryFile{Codebases: []model.Codebase{repo, doc, removed}}
	if err := store.WriteRegistry(cfg.RegistryPath, legacy); err != nil {
		t.Fatal(err)
	}

	start := func(cfg config.Config) *Manager {
		t.Helper()
		manager, err := newManagerWithSemanticFactory(
			ctx,
			cfg,
			func(context.Context, config.Config) (semanticIndex, error) {
				return &fakeSemantic{backendName: cfg.IndexBackend}, nil
			},
		)
		if err != nil {
			t.Fatal(err)
		}

		return manager
	}

	offline := start(cfg)
	NewBackgroundSync(cfg, offline).runSyncAll(ctx, "test")
	if len(offline.ListIndexes(ctx)) != 2 || len(offline.ListJobs("")) != 0 {
		t.Fatal("offline must track only the two paused repositories without scheduling builds")
	}

	priority := model.JobPriorityHigh
	patch := model.SchedulingPolicyPatch{Priority: &priority}
	if _, err := offline.UpdateCodebasePolicy(ctx, repo.CanonicalPath, patch); err != nil {
		t.Fatal(err)
	}

	if _, err := offline.ClearIndex(ctx, removed.CanonicalPath, testClientInfo()); err != nil {
		t.Fatal(err)
	}

	if err := offline.Close(ctx); err != nil {
		t.Fatal(err)
	}

	t.Setenv("CLAUDE_CONTEXT_PROFILE", config.ProfileStandard)
	cfg, err = config.Default()
	if err != nil {
		t.Fatal(err)
	}

	standard := start(cfg)
	defer func() {
		if err := standard.Close(ctx); err != nil {
			t.Error(err)
		}
	}()

	indexes := standard.ListIndexes(ctx)
	if len(indexes) != 2 {
		t.Fatalf("expected the retained repo and document collection, got %v", indexes)
	}

	for _, index := range indexes {
		switch index.ID {
		case repo.ID:
			if !index.AutoIndexingPaused || index.SchedulingPolicy.Priority != priority ||
				index.Status != model.CodebaseStatusIndexed {
				t.Fatalf("standard lost the pause, updated priority or prior index: %v", index)
			}
		case doc.ID:
			if index.Kind != model.CodebaseKindDocument {
				t.Fatalf("expected a document collection, got %v", index)
			}
		default:
			t.Fatalf("unexpected registration after the switch: %v", index)
		}
	}
}

func TestProfileSwitchSyncsOnlyChangesSinceLastBuildPerProfile(t *testing.T) {
	setupProfileSwitch(t)

	repo := t.TempDir()
	writeDeltaFixtureFile(t, repo, "stable.go", "package example\nconst Stable = 1\n")
	writeDeltaFixtureFile(t, repo, "edit.go", "package example\nconst Version = 1\n")
	writeDeltaFixtureFile(t, repo, "remove.go", "package example\nconst Obsolete = 1\n")

	standard := &fakeSemantic{
		backendName:           config.IndexBackendMilvus,
		embeddingProviderName: config.EmbeddingProviderOpenAI,
	}
	offline := &fakeSemantic{
		backendName:           config.IndexBackendLocal,
		embeddingProviderName: config.EmbeddingProviderONNX,
	}
	initial := []string{"edit.go", "remove.go", "stable.go"}
	checkProfileSync(t, repo, config.ProfileStandard, standard, true, initial, nil)
	checkProfileSync(t, repo, config.ProfileOffline, offline, false, initial, nil)

	writeDeltaFixtureFile(t, repo, "edit.go", "package example\nconst Version = 20\n")
	checkProfileSync(t, repo, config.ProfileStandard, standard, false, []string{"edit.go"}, nil)

	writeDeltaFixtureFile(t, repo, "add.go", "package example\nconst Added = 3\n")
	if err := os.Remove(filepath.Join(repo, "remove.go")); err != nil {
		t.Fatal(err)
	}

	// The standard index already includes the edit. Both indexes need the addition and deletion.
	removed := []string{"remove.go"}
	offlineChanges := []string{"add.go", "edit.go"}
	checkProfileSync(t, repo, config.ProfileOffline, offline, false, offlineChanges, removed)
	checkProfileSync(t, repo, config.ProfileStandard, standard, false, []string{"add.go"}, removed)
	checkProfileSync(t, repo, config.ProfileOffline, offline, false, nil, nil)
	checkProfileSync(t, repo, config.ProfileStandard, standard, false, nil, nil)
}

func checkProfileSync(
	t *testing.T,
	repo string,
	profile string,
	backend *fakeSemantic,
	register bool,
	wantWrites []string,
	wantDeletions []string,
) {
	t.Helper()
	t.Setenv("CLAUDE_CONTEXT_PROFILE", profile)
	cfg, err := config.Default()
	if err != nil {
		t.Fatal(err)
	}

	var writes, deletions []string
	backend.reindexWithReuse = func(
		_ context.Context,
		_ string,
		chunks []model.StoredChunk,
		removed []string,
		_ func(semantic.Progress),
		_ map[string]model.ReuseVector,
	) error {
		if len(chunks) == 0 {
			deletions = append(deletions, removed...)
		}

		for _, chunk := range chunks {
			writes = append(writes, chunk.RelativePath)
		}

		return nil
	}
	staged := false
	backend.stageReindexWithReuse = func(
		ctx context.Context,
		path string,
		chunks []model.StoredChunk,
		removed []string,
		progress func(semantic.Progress),
		reuse map[string]model.ReuseVector,
	) error {
		staged = true

		return backend.reindexWithReuse(ctx, path, chunks, removed, progress, reuse)
	}
	backend.hasStaging = func(context.Context, string) (bool, error) {
		return staged, nil
	}
	backend.collectionState = func(context.Context, string) (bool, bool, error) {
		exists := len(backend.promotedSnapshot()) > 0

		return exists, exists, nil
	}
	backend.hasCollectionForPath = func(context.Context, string) (bool, error) {
		return len(backend.promotedSnapshot()) > 0, nil
	}
	backend.listCollections = func(context.Context) ([]string, error) {
		if len(backend.promotedSnapshot()) == 0 {
			return nil, nil
		}

		return []string{backend.CollectionName(repo)}, nil
	}

	ctx := t.Context()
	manager, err := newManagerWithDependencies(
		ctx,
		cfg,
		managerDependencies{
			semanticFactory: func(context.Context, config.Config) (semanticIndex, error) {
				return backend, nil
			},
		},
	)
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		if closeErr := manager.Close(ctx); closeErr != nil {
			t.Error(closeErr)
		}
	}()

	before := len(manager.ListJobs(""))
	if register {
		_, _, _, _, err = manager.StartIndex(
			ctx,
			repo,
			testClientInfo(),
			defaultIndexConfig(),
			false,
			emptyAdmissionBudget,
		)
		if err != nil {
			t.Fatal(err)
		}
	} else {
		NewBackgroundSync(cfg, manager).runSyncAll(ctx, "test")
	}

	manager.mu.Lock()
	done := slices.Collect(maps.Values(manager.done))
	manager.mu.Unlock()

	for _, finished := range done {
		<-finished
	}

	indexes := manager.ListIndexes(ctx)
	if len(indexes) != 1 || indexes[0].Status != model.CodebaseStatusIndexed {
		t.Fatalf("%s did not finish indexing the repository: %+v", profile, manager.ListJobs(""))
	}

	if got := indexes[0].EffectiveConfig.VectorBackend; got != cfg.IndexBackend {
		t.Fatalf("%s reports backend %s, want %s", profile, got, cfg.IndexBackend)
	}

	if got := len(backend.promotedSnapshot()); got != 1 {
		t.Fatalf("%s performed %d full builds, want exactly one", profile, got)
	}

	if wantWrites == nil && wantDeletions == nil && len(manager.ListJobs("")) != before {
		t.Fatalf("%s scheduled work for an unchanged repository", profile)
	}

	slices.Sort(writes)
	if !slices.Equal(writes, wantWrites) || !slices.Equal(deletions, wantDeletions) {
		t.Fatalf(
			"%s wrote %v and deleted %v, want writes %v and deletions %v",
			profile,
			writes,
			deletions,
			wantWrites,
			wantDeletions,
		)
	}
}

package daemon

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"goodkind.io/lm-semantic-search/internal/adapterr"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/merkle"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
	"goodkind.io/lm-semantic-search/internal/store"
)

type coverageIndex struct{ *fakeSemantic }

func (index coverageIndex) CoveredChunks(
	_ context.Context,
	_ string,
	rows []model.StoredChunk,
) ([]bool, error) {
	covered := make([]bool, len(rows))
	for i, row := range rows {
		covered[i] = row.RelativePath == "covered.go"
	}

	return covered, nil
}

func TestDualSearchRetainsPrimaryRankAndRejectsStaleResults(t *testing.T) {
	setupProfileSwitch(t)
	t.Setenv("CLAUDE_CONTEXT_PROFILE", config.ProfileDual)
	cfg, err := config.Default()
	if err != nil {
		t.Fatal(err)
	}

	cfg.MilvusAddress = "localhost:19530"
	ctx := t.Context()
	dir, err := canonicalizePath(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	repo := newCodebaseRecord(dir)
	repo.Status = model.CodebaseStatusIndexed
	repo.EffectiveConfig.VectorBackend = model.VectorBackendLocal
	repo.EffectiveConfig.IgnoreDigest = digestIndexConfig(repo.EffectiveConfig)
	if err = store.WriteRegistry(
		cfg.RegistryPath,
		model.RegistryFile{Codebases: []model.Codebase{repo}},
	); err != nil {
		t.Fatal(err)
	}

	primary := &fakeSemantic{backendName: model.VectorBackendMilvus}
	local := &fakeSemantic{backendName: model.VectorBackendLocal}
	owner, err := newManagerWithSemanticFactory(
		ctx,
		cfg,
		func(_ context.Context, current config.Config) (semanticIndex, error) {
			if current.IndexBackend == model.VectorBackendMilvus {
				return coverageIndex{primary}, nil
			}

			return local, nil
		},
	)
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		if err := owner.Close(ctx); err != nil {
			t.Error(err)
		}
	}()
	a := model.StoredChunk{
		RelativePath: "first.go",
		StartLine:    1,
		EndLine:      1,
		Content:      "package first",
	}
	b := model.StoredChunk{
		RelativePath: "covered.go",
		StartLine:    1,
		EndLine:      1,
		Content:      "package covered",
	}
	c := model.StoredChunk{
		RelativePath: "extra.go",
		StartLine:    1,
		EndLine:      1,
		Content:      "package extra",
	}
	files := map[string]string{}

	for _, hit := range []model.StoredChunk{a, b, c} {
		data := []byte(hit.Content)
		if err := os.WriteFile(filepath.Join(dir, hit.RelativePath), data, 0o600); err != nil {
			t.Fatal(err)
		}

		files[hit.RelativePath] = merkle.ContentHash(data)
	}

	for _, side := range []*Manager{owner, owner.companion} {
		record := side.codebases[repo.ID]
		snapshot := merkle.Snapshot{Files: files, ConfigDigest: record.EffectiveConfig.IgnoreDigest}
		if err := merkle.WriteSnapshot(side.merklePath(repo.ID), snapshot); err != nil {
			t.Fatal(err)
		}
	}

	if owner.merklePath(repo.ID) == owner.companion.merklePath(repo.ID) {
		t.Fatal("profiles shared a checkpoint")
	}

	var primaryErr, localErr error
	calls := 0
	primary.search = func(context.Context, string, string, int32, []string, string) (
		[]model.StoredChunk,
		error,
	) {
		return []model.StoredChunk{a}, primaryErr
	}
	local.search = func(
		_ context.Context,
		_ string,
		_ string,
		limit int32,
		filter []string,
		_ string,
	) ([]model.StoredChunk, error) {
		calls++
		if len(filter) != 1 || filter[0] != ".go" {
			t.Fatalf("unexpected filter %v", filter)
		}

		return []model.StoredChunk{b, c}[:min(2, limit)], localErr
	}
	search := func(limit int32) (SearchOutcome, error) {
		return owner.SearchCode(ctx, dir, "package", limit, []string{".go"})
	}
	full, err := search(1)
	if err != nil || len(full.Results) != 1 || calls != 0 {
		t.Fatalf("full page: %v, calls %d, %v", full.Results, calls, err)
	}

	mixed, err := search(2)
	if err != nil || len(mixed.Results) != 2 ||
		mixed.Results[0].SearchBackend != model.VectorBackendMilvus ||
		mixed.Results[1].SearchBackend != model.VectorBackendLocal ||
		mixed.Results[1].RelativePath != c.RelativePath {
		t.Fatalf("supplement: %v, %v", mixed.Results, err)
	}

	primaryErr = adapterr.NewInvalidArgument("invalid")
	if _, err := search(1); !errors.Is(err, primaryErr) || calls != 1 {
		t.Fatalf("invalid request: %v, calls %d", err, calls)
	}

	primary.probe = func(probe context.Context) error {
		if _, ok := probe.Deadline(); !ok {
			t.Fatal("availability probe lacks a deadline")
		}

		return semantic.ErrUnavailable
	}

	offline, err := search(1)
	if err != nil || len(offline.Results) != 1 ||
		offline.Results[0].SearchBackend != model.VectorBackendLocal {
		t.Fatalf("failed health probe: %v, %v", offline.Results, err)
	}

	primary.probe = nil
	primaryErr = semantic.ErrUnavailable
	fallback, err := search(2)
	if err != nil || len(fallback.Results) != 2 ||
		fallback.Results[0].RelativePath != b.RelativePath {
		t.Fatalf("fallback: %v, %v", fallback.Results, err)
	}

	localErr = semantic.ErrCollectionMissing
	if _, err := search(1); !errors.Is(err, localErr) || !errors.Is(err, primaryErr) {
		t.Fatalf("both failures: %v", err)
	}

	primaryErr = nil
	localErr = nil
	recovered, err := search(1)
	if err != nil || len(recovered.Results) != 1 ||
		recovered.Results[0].RelativePath != a.RelativePath {
		t.Fatalf("recovery: %v, %v", recovered.Results, err)
	}

	if err := os.Remove(filepath.Join(dir, a.RelativePath)); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(
		filepath.Join(dir, c.RelativePath),
		[]byte("package changed"),
		0o600,
	); err != nil {
		t.Fatal(err)
	}

	stale, err := search(3)
	if err != nil || len(stale.Results) != 0 {
		t.Fatalf("stale results: %v, %v", stale.Results, err)
	}
}

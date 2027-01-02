package daemon

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"goodkind.io/lm-semantic-search/internal/cbm"
	"goodkind.io/lm-semantic-search/internal/merkle"
	"goodkind.io/lm-semantic-search/internal/model"
)

func TestGraphWorkerSharesSnapshotsAndPreservesPublishedGraph(t *testing.T) {
	owner, _, root := newTestManager(t)
	other, _, _ := newTestManager(t)
	t.Cleanup(owner.CloseGraphEngines)
	t.Cleanup(other.CloseGraphEngines)
	owner.companion = other
	record := newCodebaseRecord(root)

	for manager, digest := range map[*Manager]string{owner: "offline", other: "standard"} {
		record.EffectiveConfig.IgnoreDigest = digest
		manager.mu.Lock()
		manager.codebases[record.ID] = record
		manager.mu.Unlock()
	}

	if err := os.WriteFile(
		filepath.Join(root, "sample.go"),
		[]byte("package test\nfunc WorkerTarget() {}\n"),
		0o600,
	); err != nil {
		t.Fatal(err)
	}

	calls := 0
	owner.UseGraphWorker(func(ctx context.Context, id, dir, path string) error {
		calls++
		engine, err := cbm.Open(id, dir)
		if err != nil {
			return err
		}

		defer engine.Close()

		return engine.Index(ctx, path, "fast")
	})

	snapshot := merkle.Snapshot{
		ConfigDigest: "standard",
		Files:        map[string]string{"sample.go": "v1"},
		Inodes:       nil,
	}
	if err := merkle.WriteSnapshot(other.merklePath(record.ID), snapshot); err != nil {
		t.Fatal(err)
	}

	for _, manager := range []*Manager{other, owner, owner} {
		digest := manager.codebases[record.ID].EffectiveConfig.IgnoreDigest
		hash := snapshotHashForGraph(snapshot, digest)
		if err := manager.buildGraph(t.Context(), record.ID, root, hash); err != nil {
			t.Fatal(err)
		}
	}

	if calls != 1 {
		t.Fatalf("built one snapshot %d times", calls)
	}

	query := func() {
		t.Helper()
		raw, err := owner.GraphTool(
			t.Context(),
			record.ID,
			"query_graph",
			`{"query":"MATCH (f:Function) RETURN f.name LIMIT 25"}`,
		)
		if err != nil || !strings.Contains(raw, "WorkerTarget") {
			t.Fatalf("graph query failed: %v %s", err, raw)
		}
	}

	query()
	original := owner.graphWorker.run
	owner.UseGraphWorker(func(ctx context.Context, id, dir, path string) error {
		_, err := owner.GraphTool(
			ctx,
			id,
			"manage_adr",
			`{"mode":"update","content":"latest decision"}`,
		)
		if err != nil {
			return err
		}

		return original(ctx, id, dir, path)
	})
	if err := owner.buildGraph(t.Context(), record.ID, root, "v2"); err != nil {
		t.Fatal(err)
	}

	raw, err := owner.GraphTool(t.Context(), record.ID, "manage_adr", `{"mode":"get"}`)
	if err != nil || !strings.Contains(raw, "latest decision") {
		t.Fatalf("decision missing: %v %s", err, raw)
	}

	failure := errors.New("worker failed")
	owner.UseGraphWorker(func(ctx context.Context, id, dir, path string) error {
		if err := os.WriteFile(filepath.Join(dir, id+".db"), []byte("partial"), 0o600); err != nil {
			return err
		}

		return failure
	})
	owner.recordGraphIndexNonFatal(t.Context(), record.ID, root, "v3")
	owner.mu.Lock()
	state := owner.codebases[record.ID].GraphState
	owner.mu.Unlock()
	if state != model.GraphStateStale {
		t.Fatalf("failed build state %s", state)
	}

	query()
}

func TestCanceledGraphWorkerReleasesBuildSlot(t *testing.T) {
	manager, cfg, root := newTestManager(t)
	t.Cleanup(manager.CloseGraphEngines)
	record := newCodebaseRecord(root)
	manager.mu.Lock()
	manager.codebases[record.ID] = record
	manager.mu.Unlock()

	ctx, cancel := context.WithCancel(t.Context())
	manager.UseGraphWorker(func(ctx context.Context, id, dir, path string) error {
		cancel()

		return os.WriteFile(filepath.Join(dir, id+".db"), []byte("unfinished"), 0o600)
	})
	manager.recordGraphIndexNonFatal(ctx, record.ID, root, "v1")

	entries, err := os.ReadDir(cfg.GraphDir)
	if err != nil || len(entries) != 0 {
		t.Fatalf("canceled build left %v: %v", entries, err)
	}

	if manager.graphIndexing(record.ID) || len(manager.graphWorker.slot) != 0 {
		t.Fatal("canceled worker kept its build slot")
	}
}

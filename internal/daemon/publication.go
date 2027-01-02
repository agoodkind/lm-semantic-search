package daemon

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"

	"goodkind.io/lm-semantic-search/internal/cbm"
	"goodkind.io/lm-semantic-search/internal/model"
)

var (
	errEmptyGraph   = errors.New("worker produced an empty graph database")
	errGraphJournal = errors.New("outstanding graph journal")
)

type graphWorker struct {
	slot chan struct{}
	run  func(context.Context, string, string, string) error
}

// UseGraphWorker serializes graph builds across profiles.
//
// Configure it before starting background jobs.
//
//	Local: building repo
//	Milvus: waiting for repo
func (manager *Manager) UseGraphWorker(run func(context.Context, string, string, string) error) {
	manager.graphWorker = &graphWorker{slot: make(chan struct{}, 1), run: run}
	if manager.companion != nil {
		manager.companion.graphWorker = manager.graphWorker
	}
}

func (manager *Manager) buildGraph(ctx context.Context, project, path, hash string) error {
	release, operationErr := manager.beginGraphOperation(project)
	if operationErr != nil {
		return operationErr
	}

	defer release()

	select {
	case manager.graphWorker.slot <- struct{}{}:
		defer func() { <-manager.graphWorker.slot }()
	case <-ctx.Done():
		return fmt.Errorf("queue graph: %w", ctx.Err())
	}

	if manager.hasCurrentGraph(project, path, hash) {
		return nil
	}

	directory, err := os.MkdirTemp(manager.config.GraphDir, ".worker-")
	if err != nil {
		return fmt.Errorf("stage graph: %w", err)
	}

	defer func() {
		if err := os.RemoveAll(directory); err != nil {
			slog.WarnContext(ctx, "remove worker directory", "err", err)
		}
	}()
	staged := filepath.Join(directory, project+".db")
	reused, err := manager.seedGraph(ctx, project, path, hash, staged)
	if err != nil {
		return err
	}

	if !reused {
		if err = manager.graphWorker.run(ctx, project, directory, path); err != nil {
			return err
		}
	}

	if err = ctx.Err(); err != nil {
		return fmt.Errorf("publish graph: %w", err)
	}

	if err = manager.publishGraph(ctx, project, staged); err != nil {
		return err
	}

	// Record completion before another profile checks for this snapshot.
	manager.updateGraphState(ctx, project, model.GraphStateReady, hash)

	return nil
}

func (manager *Manager) hasCurrentGraph(project, path, hash string) bool {
	manager.mu.Lock()
	record, found := manager.codebases[project]
	manager.mu.Unlock()
	if !found || record.CanonicalPath != path ||
		record.GraphState != model.GraphStateReady || record.GraphSnapshotHash != hash {
		return false
	}

	info, err := os.Stat(manager.graphPaths(project)[0])

	return err == nil && info.Mode().IsRegular() && info.Size() > 0
}

// Profiles include embedding settings in their checkpoint hashes. Compare
// both hashes against one file set before reusing a graph across profiles.
func (manager *Manager) peerHash(ctx context.Context, peer *Manager, project, hash string) string {
	peer.mu.Lock()
	source := peer.codebases[project]
	peer.mu.Unlock()
	if source.GraphState != model.GraphStateReady || source.GraphSnapshotHash == hash {
		return hash
	}

	manager.mu.Lock()
	target := manager.codebases[project]
	manager.mu.Unlock()
	checkpoint := peer.loadLiveCheckpoint(ctx, source, source.EffectiveConfig.IgnoreDigest)
	if !checkpoint.usable() ||
		snapshotHashForGraph(checkpoint.snapshot, target.EffectiveConfig.IgnoreDigest) != hash {
		return hash
	}

	return snapshotHashForGraph(checkpoint.snapshot, source.EffectiveConfig.IgnoreDigest)
}

func (manager *Manager) seedGraph(
	ctx context.Context,
	project string,
	path string,
	hash string,
	staged string,
) (bool, error) {
	peer := manager.registryOwner
	if peer == nil {
		peer = manager.companion
	}

	if peer != nil {
		release, err := peer.beginGraphOperation(project)
		if err != nil {
			return false, err
		}

		defer release()
		if peer.hasCurrentGraph(project, path, manager.peerHash(ctx, peer, project, hash)) {
			return true, peer.copyGraph(project, staged)
		}
	}

	err := manager.copyGraph(project, staged)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}

	return false, err
}

func (manager *Manager) closeGraphReader(project string) {
	manager.graphMutex.Lock()
	defer manager.graphMutex.Unlock()
	if engine := manager.graphEngines[project]; engine != nil {
		engine.Close()
		delete(manager.graphEngines, project)
	}
}

func (manager *Manager) copyGraph(project, staged string) error {
	manager.graphFiles.Lock()
	defer manager.graphFiles.Unlock()
	manager.closeGraphReader(project)
	path := manager.graphPaths(project)[0]
	if err := checkGraphJournal(path); err != nil {
		return err
	}

	input, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open graph seed: %w", err)
	}

	defer input.Close()
	output, err := os.OpenFile(staged, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return fmt.Errorf("create graph seed: %w", err)
	}

	_, copyErr := io.Copy(output, input)
	if err = errors.Join(copyErr, output.Close()); err != nil {
		slog.Error("copy graph seed", "err", err)

		return fmt.Errorf("copy graph seed: %w", err)
	}

	return nil
}

func checkGraphJournal(path string) error {
	for _, suffix := range []string{"-wal", "-journal"} {
		info, err := os.Stat(path + suffix)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}

		if err != nil {
			slog.Error("inspect graph journal", "err", err)

			return fmt.Errorf("inspect graph journal: %w", err)
		}

		if info.Size() != 0 {
			return fmt.Errorf("%w: %s%s", errGraphJournal, path, suffix)
		}
	}

	return nil
}

func (manager *Manager) publishGraph(ctx context.Context, project, staged string) error {
	if err := checkGraphJournal(staged); err != nil {
		return err
	}

	info, err := os.Stat(staged)
	if err != nil {
		slog.ErrorContext(ctx, "inspect staged graph", "err", err)

		return fmt.Errorf("inspect staged graph: %w", err)
	}

	if !info.Mode().IsRegular() || info.Size() == 0 {
		return errEmptyGraph
	}

	manager.graphFiles.Lock()
	defer manager.graphFiles.Unlock()
	manager.closeGraphReader(project)
	paths := manager.graphPaths(project)
	if _, err = os.Stat(paths[0]); err == nil {
		if err = cbm.PreserveDecisions(
			project,
			manager.config.GraphDir,
			filepath.Dir(staged),
		); err != nil {
			return fmt.Errorf("preserve graph decisions: %w", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("check published graph: %w", err)
	}

	if err = checkGraphJournal(staged); err != nil {
		return err
	}

	if err = checkGraphJournal(paths[0]); err != nil {
		return err
	}

	for _, sidecar := range paths[1:] {
		if err = os.Remove(sidecar); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("remove closed graph sidecar: %w", err)
		}
	}

	if err = ctx.Err(); err != nil {
		return fmt.Errorf("cancel graph publication: %w", err)
	}

	if err = os.Rename(staged, paths[0]); err != nil {
		return fmt.Errorf("publish staged graph: %w", err)
	}

	return nil
}

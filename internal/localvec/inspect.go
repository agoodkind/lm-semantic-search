package localvec

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"

	"goodkind.io/lm-semantic-search/internal/semantic"
)

// InspectCollection reports presence without loading a local index.
//
// An unknown count differs from an empty index. Only a known zero
// lets a caller conclude that a collection is empty.
//
// Example for an existing index before its first search:
//
//	semantic.CollectionFacts{Exists: true, RowsKnown: false}
func (store *Store) InspectCollection(
	ctx context.Context,
	name string,
) (semantic.CollectionFacts, error) {
	observation, err := store.observe(ctx, name, false)
	if err != nil {
		return semantic.CollectionFacts{}, err
	}

	return semantic.CollectionFacts{
		Exists:    observation.State != semantic.CollectionStateAbsent,
		Rows:      observation.Rows,
		RowsKnown: observation.RowsKnown,
	}, nil
}

// HasStaging checks for a saved build without loading its graph.
//
// A missing staging directory means a build cannot resume.
// An incomplete directory returns an error instead.
//
// Example result for a missing directory:
//
//	false, nil
func (store *Store) HasStaging(ctx context.Context, path string) (bool, error) {
	observation, err := store.observe(ctx, store.CollectionName(path), true)

	return err == nil && observation.State != semantic.CollectionStateAbsent, err
}

// CollectionState reports existence and residency separately.
//
// An idle index still exists on disk and can answer the next query.
//
// Example result after eviction:
//
//	true, false, nil
func (store *Store) CollectionState(ctx context.Context, path string) (bool, bool, error) {
	observation, err := store.ObserveCollection(ctx, path)
	if err != nil {
		return false, false, err
	}

	return observation.State != semantic.CollectionStateAbsent,
		observation.State == semantic.CollectionStateReady, nil
}

// ObserveCollection reports readiness without resetting the idle timer.
//
// An index can retain its count after eviction.
//
// Example result after evicting a two-row index:
//
//	semantic.CollectionObservation{State: "idle", Rows: 2, RowsKnown: true}
func (store *Store) ObserveCollection(
	ctx context.Context,
	path string,
) (semantic.CollectionObservation, error) {
	return store.observe(ctx, store.CollectionName(path), false)
}

func (store *Store) observe(
	ctx context.Context,
	name string,
	staging bool,
) (semantic.CollectionObservation, error) {
	if err := operationContextError(ctx, "inspect local collection"); err != nil {
		return semantic.CollectionObservation{}, err
	}

	stored, err := store.collectionForName(name, staging)
	if err != nil {
		return semantic.CollectionObservation{}, err
	}

	return stored.observe()
}

func (stored *collection) observe() (semantic.CollectionObservation, error) {
	stored.mutex.RLock()
	defer stored.mutex.RUnlock()

	return stored.observeLocked()
}

func (stored *collection) observeLocked() (semantic.CollectionObservation, error) {
	if stored.loaded && stored.exists {
		return semantic.CollectionObservation{
			State:     semantic.CollectionStateReady,
			Rows:      safeInt32(len(stored.rows)),
			RowsKnown: true,
		}, nil
	}

	return inspectDisk(stored.path, stored.idleRows)
}

// Only an absent directory proves that a collection is missing. A partial
// directory must not trigger a rebuild over an unreadable index.
func inspectDisk(dir string, count *int32) (semantic.CollectionObservation, error) {
	info, err := os.Stat(dir)
	if errors.Is(err, os.ErrNotExist) {
		return semantic.CollectionObservation{
			State:     semantic.CollectionStateAbsent,
			Rows:      0,
			RowsKnown: false,
		}, nil
	}

	if err != nil {
		slog.Warn("inspect local collection failed", "path", dir, "err", err)

		return semantic.CollectionObservation{}, fmt.Errorf("inspect collection: %w", err)
	}

	if !info.IsDir() {
		return semantic.CollectionObservation{}, &os.PathError{
			Op:   "inspect directory",
			Path: dir,
			Err:  os.ErrInvalid,
		}
	}

	path, err := metadataPathFor(dir)
	if err != nil {
		return semantic.CollectionObservation{}, err
	}

	size, err := regularFileSize(path)
	if err != nil {
		return semantic.CollectionObservation{}, err
	}

	if _, err := regularFileSize(filepath.Join(dir, indexFileName)); err != nil {
		return semantic.CollectionObservation{}, err
	}

	// Journals only apply to nonempty snapshots. A cold nonempty snapshot
	// alone cannot tell us how many rows survived later changes.
	observation := semantic.CollectionObservation{
		State:     semantic.CollectionStateIdle,
		Rows:      0,
		RowsKnown: size == 0,
	}

	if size > 0 && count != nil {
		observation.Rows = *count
		observation.RowsKnown = true
	}

	return observation, nil
}

func regularFileSize(path string) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		slog.Warn("inspect local collection file failed", "path", path, "err", err)

		return 0, fmt.Errorf("inspect local collection file: %w", err)
	}

	if !info.Mode().IsRegular() {
		return 0, &os.PathError{Op: "inspect regular file", Path: path, Err: os.ErrInvalid}
	}

	return info.Size(), nil
}

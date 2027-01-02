package localvec

import (
	"context"
	"sync"
	"time"

	"goodkind.io/lm-semantic-search/internal/semantic"
)

// PrepareCollection completes immediately for local indexes.
//
// Local indexes do not require online schema migration.
//
// Example collection name:
//
//	"local_code_chunks_0123456789abcdef"
func (store *Store) PrepareCollection(context.Context, string) error {
	return nil
}

// SetMaintenance is a no-op because the local backend has no collection loads
// to pause; the daemon's own maintenance gates cover its sweeps and writes.
func (store *Store) SetMaintenance(bool) {
	_ = store
}

const localIdleTimeout = 5 * time.Minute

// A lease protects a search or build across multiple store operations.
type collectionLease func()

func (release collectionLease) Release() { release() }

func (release collectionLease) ReleaseContext(context.Context) { release() }

// PinStaging protects a pending build until promotion or cancellation.
func (store *Store) PinStaging(
	ctx context.Context,
	path string,
) (semantic.CollectionPin, error) {
	lease, err := store.pin(ctx, store.CollectionName(path), true)
	if err != nil {
		return nil, err
	}

	return lease, nil
}

func (store *Store) pin(ctx context.Context, name string, staging bool) (collectionLease, error) {
	if err := operationContextError(ctx, "pin local collection"); err != nil {
		return nil, err
	}

	stored, err := store.collectionForName(name, staging)
	if err != nil {
		return nil, err
	}

	return stored.pin(), nil
}

func (stored *collection) pin() collectionLease {
	stored.mutex.Lock()
	stored.stopIdleLocked()
	stored.pins++
	stored.mutex.Unlock()

	return sync.OnceFunc(func() {
		stored.mutex.Lock()
		stored.pins--
		stored.unlockAfterUse()
	})
}

func (stored *collection) unlockAfterUse() {
	stored.armIdleLocked()
	stored.mutex.Unlock()
}

func (stored *collection) stopIdleLocked() {
	if stored.idle != nil {
		stored.idle.Stop()
		stored.idle = nil
	}
}

func (stored *collection) armIdleLocked() {
	stored.stopIdleLocked()

	if stored.pins != 0 || !stored.loaded || !stored.exists {
		return
	}

	var timer *time.Timer
	timer = time.AfterFunc(
		localIdleTimeout,
		func() {
			stored.mutex.Lock()
			defer stored.mutex.Unlock()

			// A stopped callback may already be waiting for this lock.
			if stored.idle != timer {
				return
			}

			count := safeInt32(len(stored.rows))
			stored.discardLoadedLocked()
			stored.idleRows = &count
		},
	)
	stored.idle = timer
}

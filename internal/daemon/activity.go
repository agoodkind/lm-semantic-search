package daemon

import (
	"maps"
	"sort"
	"time"
)

// WatcherActivity describes admission or queued paths for one codebase.
//
// StatusSnapshot removes an admitted entry once the daemon registers its
// converge job. The status reply then reports the work through the job store.
type WatcherActivity struct {
	CodebaseID   string
	State        string
	PendingPaths int
	StartedAt    time.Time
}

// WatcherActivityReporter lets the manager read file-change work during
// a status request without depending on the syncer.
type WatcherActivityReporter interface {
	WatcherActivity() []WatcherActivity
}

// WatcherActivity reports admitted converge jobs and pending file changes.
//
// An admitted converge stays queued until the worker records its start time.
// Before then, the job may wait for an index slot or the shared advisory lock.
//
// Results:
//   - Each entry records the current converge and pending paths for a codebase.
//   - The method sorts entries by codebase ID.
func (syncer *BackgroundSync) WatcherActivity() []WatcherActivity {
	syncer.convergeMu.Lock()
	admitted := make(map[string]time.Time, len(syncer.converging))
	maps.Copy(admitted, syncer.converging)
	syncer.convergeMu.Unlock()

	// The event queue stores paths during the debounce window. The deferred
	// buffer stores paths while the first build runs. The syncer adds both
	// counts to report all pending paths for each codebase.
	pending := map[string]int{}
	if syncer.queue != nil {
		pending = syncer.queue.PendingCounts()
	}

	for codebaseID, count := range syncer.deferredPathCounts() {
		pending[codebaseID] += count
	}

	activity := make([]WatcherActivity, 0, len(admitted)+len(pending))
	for codebaseID, startedAt := range admitted {
		state := WatcherStateRunning
		if startedAt.IsZero() {
			state = WatcherStateQueued
		}

		activity = append(
			activity,
			WatcherActivity{
				CodebaseID:   codebaseID,
				State:        state,
				PendingPaths: pending[codebaseID],
				StartedAt:    startedAt,
			},
		)
	}

	for codebaseID, count := range pending {
		if _, alreadyAdmitted := admitted[codebaseID]; alreadyAdmitted {
			continue
		}

		activity = append(
			activity,
			WatcherActivity{
				CodebaseID:   codebaseID,
				State:        WatcherStateQueued,
				PendingPaths: count,
				StartedAt:    time.Time{},
			},
		)
	}

	sort.Slice(
		activity,
		func(first int, second int) bool {
			return activity[first].CodebaseID < activity[second].CodebaseID
		},
	)

	return activity
}

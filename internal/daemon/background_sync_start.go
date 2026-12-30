package daemon

import (
	"context"

	"goodkind.io/lm-semantic-search/internal/model"
)

// Start launches background sync when ingestion is enabled.
//
// Each task also checks its own configuration setting.
//
// Tasks:
//   - File watcher for changes in tracked codebases.
//   - Trigger watcher for explicit sync requests.
//   - Periodic sync and store maintenance.
func (syncer *BackgroundSync) Start(ctx context.Context) {
	if syncer.cfg.IngestionDisabled {
		return
	}

	if other := syncer.manager; other != nil && other.companion != nil {
		peer := other.companion
		NewBackgroundSync(peer.config, peer).start(ctx)
	}

	syncer.start(ctx)
}

// runPeriodicMaintenanceOnce runs one tick of the store-maintenance sweep: the
// mmap migration. The migration writes to the store, and the tick is skipped
// while the operator's maintenance mode is on.
func (syncer *BackgroundSync) runPeriodicMaintenanceOnce(ctx context.Context) {
	if syncer.manager != nil && syncer.manager.skipForMaintenance(ctx, "store-maintenance-sweep") {
		return
	}

	syncer.ensureMmapEnabled(ctx)
}

// startSweepSync starts the periodic sweep's sync of an indexed codebase whose
// files changed. A worktree that waits for a sibling's first build is held
// instead, which only happens when its last run indexed no file; the release
// syncs it when that first build ends.
func (syncer *BackgroundSync) startSweepSync(ctx context.Context, codebase model.Codebase) {
	syncer.manager.startAutomaticSync(ctx, codebase, model.ClientInfo{Name: "daemon-sync", PID: 0})
}

// convergeAdmitted reports whether BackgroundSync.converging contains the
// codebase ID. beginConverge adds the entry before watcher job registration,
// and endConverge removes it when the converge ends. The entry remains while
// the converge waits for an index slot.
func (syncer *BackgroundSync) convergeAdmitted(codebaseID string) bool {
	syncer.convergeMu.Lock()
	defer syncer.convergeMu.Unlock()
	_, admitted := syncer.converging[codebaseID]

	return admitted
}

// startBuildAfterEmptyRun starts a sync in place of a watcher converge for a
// codebase whose last completed run indexed no file, and reports whether it
// handled the batch. That run created no collection, so a per-path converge
// would drop every path as collection_missing. A sync routes the missing
// collection to a full build of the whole tree. The caller checks for an active
// job first, so a batch that arrives while that build runs is requeued rather
// than folded into a build whose walk may already have passed its paths. A
// worktree that waits for a sibling's first build is held rather than
// requeued: the sync the release starts walks the whole tree, so it covers
// this batch's paths without the watcher retrying them on every debounce.
func (syncer *BackgroundSync) startBuildAfterEmptyRun(
	ctx context.Context,
	codebase model.Codebase,
) bool {
	if !ranWithoutCreatingACollection(codebase.LastSuccessfulRun) {
		return false
	}

	syncer.manager.startAutomaticSync(
		ctx,
		codebase,
		model.ClientInfo{Name: "daemon-watcher", PID: 0},
	)

	return true
}

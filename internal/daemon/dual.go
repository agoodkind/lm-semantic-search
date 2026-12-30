package daemon

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

var errMissingAddress = errors.New("set milvusAddress before using the dual profile")

// The local profile owns the repository list so discovery and foreground jobs
// remain independent of the primary service. Both profiles use their original
// journals and checkpoints, including when the installation started offline.
func newDualManager(
	ctx context.Context,
	cfg config.Config,
	deps managerDependencies,
) (*Manager, error) {
	if strings.TrimSpace(cfg.MilvusAddress) == "" {
		return nil, errMissingAddress
	}

	local := cfg
	local.Profile = config.ProfileOffline
	owner, err := newIndexManager(ctx, config.ApplyProfile(local), deps, nil)
	if err != nil {
		slog.ErrorContext(ctx, "open foreground index", "err", err)

		return nil, fmt.Errorf("open foreground index: %w", err)
	}

	if err = owner.saveLocked(); err != nil {
		return nil, errors.Join(err, owner.Close(ctx))
	}

	cfg.Profile = config.ProfileStandard
	cfg.FileWatcherEnabled = false
	cfg.TriggerWatcherEnabled = false
	deps.activitySource = nil
	other, err := newIndexManager(ctx, cfg, deps, owner)
	if err != nil {
		slog.ErrorContext(ctx, "open primary index", "err", err)

		return nil, errors.Join(fmt.Errorf("open primary index: %w", err), owner.Close(ctx))
	}

	other.jobScheduler.Close()
	other.jobScheduler = owner.jobScheduler
	other.syncLock = owner.syncLock
	owner.companion = other

	return owner, nil
}

// The companion locks its own state before it locks the registry owner.
func (manager *Manager) saveCompanion(records []model.Codebase) error {
	manager.mu.Lock()
	defer manager.mu.Unlock()
	previous := manager.profiles.Inactive
	manager.profiles.Inactive = records
	if err := manager.saveLocked(); err != nil {
		manager.profiles.Inactive = previous

		return err
	}

	return nil
}

func (manager *Manager) refreshCompanion(ctx context.Context) {
	manager.pairMu.Lock()
	defer manager.pairMu.Unlock()

	for _, repo := range manager.ListIndexes(ctx) {
		if repo.Kind != model.CodebaseKindDocument {
			manager.companion.shareSettings(repo)
		}
	}
}

func (manager *Manager) shareSettings(repo model.Codebase) model.Codebase {
	manager.mu.Lock()
	defer manager.mu.Unlock()
	current, found := manager.codebases[repo.ID]
	if !found || current.CanonicalPath != repo.CanonicalPath {
		current = manager.discoverProfileIndex(repo)
	}

	current = shareRepository(current, repo)
	updated := manager.discoverProfileIndex(repo).EffectiveConfig
	if current.EffectiveConfig.IgnoreDigest != updated.IgnoreDigest && current.ActiveJobID == "" {
		current.EffectiveConfig = updated
		manager.observer.Invalidate(repo.ID)
	}

	manager.codebases[repo.ID] = current

	return current
}

// Sync the companion from its own last completed snapshot. A deferred job
// rereads the tree on admission, so edits during the idle wait coalesce.
func (manager *Manager) scheduleCompanion(ctx context.Context, codebaseID string) {
	if manager.companion == nil {
		return
	}

	manager.pairMu.Lock()
	defer manager.pairMu.Unlock()
	manager.mu.Lock()
	repo, ok := manager.codebases[codebaseID]
	manager.mu.Unlock()
	if !ok || repo.Kind == model.CodebaseKindDocument || manager.config.IngestionDisabled {
		return
	}

	other := manager.companion
	current := other.shareSettings(repo)
	if current.AutoIndexingPaused || current.Status == model.CodebaseStatusQuarantined ||
		other.Maintenance().Enabled || other.semantic.Degraded() {
		return
	}

	job, _, _, err := other.SyncIndex(
		ctx,
		current.CanonicalPath,
		model.ClientInfo{Name: "companion-sync", PID: 0},
	)
	if err != nil {
		slog.WarnContext(
			ctx,
			"schedule companion index failed",
			"job_id",
			job.ID,
			"backend",
			other.reportedVectorBackend(),
			"codebase_id",
			codebaseID,
			"err",
			err,
		)
	}
}

func (manager *Manager) clearCompanion(ctx context.Context, repo model.Codebase) error {
	other := manager.companion
	other.mu.Lock()
	current, found := other.codebases[repo.ID]
	other.mu.Unlock()
	if !found || current.CanonicalPath != repo.CanonicalPath {
		return nil
	}

	if !other.semantic.Available() {
		slog.WarnContext(
			ctx,
			"cannot clear unavailable index",
			"backend",
			other.reportedVectorBackend(),
		)

		return semantic.ErrUnavailable
	}

	if _, err := other.clearIndex(ctx, repo.CanonicalPath, false); err != nil {
		slog.ErrorContext(ctx, "clear companion index", "err", err)

		return fmt.Errorf("clear companion index: %w", err)
	}

	return nil
}

package daemon

import (
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/store"
)

var errInvalidBackend = errors.New("invalid registry backend")

// Older registries recorded the store on each index. Keep the original
// directories for that store, including installations that started offline.
func originalBackend(records []model.Codebase, current model.VectorBackend) model.VectorBackend {
	// An interrupted registration can predate selection of a store.
	// Preserve its status if the registry does not identify a store.
	backend := current

	for _, record := range records {
		switch record.EffectiveConfig.VectorBackend {
		case model.VectorBackendMilvus:
			return model.VectorBackendMilvus
		case model.VectorBackendLocal:
			backend = model.VectorBackendLocal
		}
	}

	return backend
}

func profilePaths(cfg config.Config, profiles model.ProfileState) config.Config {
	if profiles.ActiveBackend == profiles.RootBackend {
		return cfg
	}

	directory := config.ProfileStandard
	if profiles.ActiveBackend == model.VectorBackendLocal {
		directory = config.ProfileOffline
	}

	root := filepath.Join(cfg.StateRoot, "profiles", directory)
	cfg.JobsPath = filepath.Join(root, "jobs.jsonl")
	cfg.MerkleDir = filepath.Join(root, "merkle")
	cfg.ChunksDir = filepath.Join(root, "chunks")
	cfg.GraphDir = filepath.Join(root, "graph")

	return cfg
}

// selectProfile runs before journal recovery. Only the active records decide
// which repositories still exist. The inactive records supply index progress.
func (manager *Manager) selectProfile(registry model.RegistryFile) ([]model.Codebase, bool, error) {
	backend := manager.reportedVectorBackend()
	profiles := registry.Profiles
	if profiles.ActiveBackend == "" && profiles.RootBackend == "" {
		profiles.RootBackend = originalBackend(registry.Codebases, backend)
		profiles.ActiveBackend = profiles.RootBackend
	}

	for _, value := range []model.VectorBackend{profiles.RootBackend, profiles.ActiveBackend} {
		if value != model.VectorBackendMilvus && value != model.VectorBackendLocal {
			slog.Error("read registry backend failed", "backend", value, "err", errInvalidBackend)

			return nil, false, fmt.Errorf("%w: %q", errInvalidBackend, value)
		}
	}

	records := registry.Codebases
	switched := profiles.ActiveBackend != backend
	if switched {
		records = manager.restoreProfile(records, profiles.Inactive)
		profiles.Inactive = registry.Codebases
		profiles.ActiveBackend = backend
	} else if registry.Profiles.ActiveBackend == "" {
		// Older versions could leave records from both stores in one list.
		records = manager.restoreProfile(records, records)
	}

	manager.profiles = profiles
	manager.config = profilePaths(manager.config, profiles)
	if profiles.ActiveBackend != profiles.RootBackend {
		for _, dir := range []string{
			manager.config.MerkleDir,
			manager.config.ChunksDir,
			manager.config.GraphDir,
		} {
			if err := store.EnsureDir(dir); err != nil {
				slog.Error("create profile directory failed", "path", dir, "err", err)

				return nil, false, fmt.Errorf("create profile directory %s: %w", dir, err)
			}
		}
	}

	return records, switched, nil
}

func (manager *Manager) restoreProfile(shared, previous []model.Codebase) []model.Codebase {
	backend := manager.reportedVectorBackend()
	indexes := make(map[string]model.Codebase, len(previous))
	records := make([]model.Codebase, 0, len(shared))

	for _, record := range previous {
		// Document collections use their own ingestion API.
		if record.Kind == model.CodebaseKindDocument {
			records = append(records, record)

			continue
		}

		if stored := record.EffectiveConfig.VectorBackend; stored == "" || stored == backend {
			indexes[record.ID] = record
		}
	}

	for _, repo := range shared {
		if repo.Kind == model.CodebaseKindDocument {
			continue
		}

		record, found := indexes[repo.ID]
		if !found || record.CanonicalPath != repo.CanonicalPath {
			record = manager.discoverProfileIndex(repo)
		}

		record = shareRepository(record, repo)
		records = append(records, record)
	}

	return records
}

func shareRepository(record, repo model.Codebase) model.Codebase {
	record.SchedulingPolicy = repo.SchedulingPolicy
	record.PolicyPendingInitialization = repo.PolicyPendingInitialization
	record.AutoIndexingPaused = repo.AutoIndexingPaused
	record.WorktreeCommonDir = repo.WorktreeCommonDir
	record.WorktreeSourcePath = repo.WorktreeSourcePath
	record.WorktreeSourceID = repo.WorktreeSourceID
	record.WorktreeStartingCommit = repo.WorktreeStartingCommit

	return record
}

func (manager *Manager) discoverProfileIndex(repo model.Codebase) model.Codebase {
	record := newCodebaseRecord(repo.CanonicalPath)
	record.ID = repo.ID
	record.Status = model.CodebaseStatusDiscovered
	settings := repo.EffectiveConfig
	settings.EmbeddingDimension = 0
	record.EffectiveConfig = manager.enrichIndexConfig(settings)
	record.EffectiveConfig.IgnoreDigest = digestIndexConfig(record.EffectiveConfig)

	return record
}

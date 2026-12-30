package config

import (
	"errors"
	"fmt"
	"log/slog"

	"goodkind.io/lm-semantic-search/internal/model"
)

var (
	errSearchMode = errors.New("choose milvus-first, milvus or local")
	errIdleMode   = errors.New("choose none, milvus, local or both")
)

// ProfileDual indexes each tracked repository with both configured profiles.
const ProfileDual = "dual"

// SearchMode selects the readers for a dual profile.
type SearchMode string

const (
	// SearchOrdered uses the secondary index for missing code.
	SearchOrdered SearchMode = "milvus-first"
	// SearchPrimary queries only the primary index.
	SearchPrimary SearchMode = "milvus"
	// SearchLocal queries only the local index.
	SearchLocal SearchMode = "local"
)

// IdleOnly adds idle requirements to the repository schedule.
type IdleOnly string

const (
	// IdleNone preserves the repository schedule.
	IdleNone IdleOnly = "none"
	// IdleBoth defers both indexes.
	IdleBoth IdleOnly = "both"
	// IdlePrimary defers primary indexing.
	IdlePrimary IdleOnly = "milvus"
	// IdleLocal defers local indexing.
	IdleLocal IdleOnly = "local"
)

// RequiresIdle reports whether this backend must wait for user inactivity.
//
// The requirement also applies to high priority work.
//
// Scheduling modes:
//   - Both indexes wait when the policy selects both.
//   - A single backend waits when the policy selects it.
func (policy IdleOnly) RequiresIdle(backend model.VectorBackend) bool {
	return policy == IdleBoth ||
		(policy == IdlePrimary && backend == IndexBackendMilvus) ||
		(policy == IdleLocal && backend == IndexBackendLocal)
}

// ValidatePolicies rejects unknown modes before opening either index.
//
// Empty settings retain the profile defaults.
//
// The daemon validates two settings:
//   - Search mode selects readers.
//   - Idle policy controls job admission.
func ValidatePolicies(search SearchMode, idle IdleOnly) error {
	switch search {
	case "", SearchOrdered, SearchPrimary, SearchLocal:
	default:
		slog.Error("invalid search mode", "mode", search, "err", errSearchMode)

		return fmt.Errorf("invalid searchMode %q: %w", search, errSearchMode)
	}

	switch idle {
	case "", IdleNone, IdleBoth, IdlePrimary, IdleLocal:
		return nil
	default:
		slog.Error("invalid idle policy", "policy", idle, "err", errIdleMode)

		return fmt.Errorf("invalid idleOnly %q: %w", idle, errIdleMode)
	}
}

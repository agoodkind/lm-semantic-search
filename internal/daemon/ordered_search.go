package daemon

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"slices"
	"time"

	"goodkind.io/lm-semantic-search/indexmetrics"

	"goodkind.io/lm-semantic-search/internal/fileio"

	"goodkind.io/lm-semantic-search/internal/adapterr"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/merkle"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

var errMissingCoverage = errors.New("primary index does not support code coverage checks")

type codeQuery struct {
	root, query, prefix string
	limit               int32
	extensions          []string
}

type rankedReader interface {
	read(ctx context.Context, request codeQuery) ([]model.StoredChunk, error)
}

type codeCoverage interface {
	CoveredChunks(ctx context.Context, root string, candidates []model.StoredChunk) ([]bool, error)
}

type profileReader struct {
	manager *Manager
	repo    model.Codebase
	root    *os.Root
}

func (manager *Manager) searchProfiles(
	ctx context.Context,
	repo model.Codebase,
	request codeQuery,
) ([]model.StoredChunk, error) {
	root, err := fileio.Run(ctx, "searchProfiles", repo.CanonicalPath, os.OpenRoot)
	if err != nil {
		slog.ErrorContext(ctx, "open search root", "err", err)

		return nil, fmt.Errorf("open search root: %w", err)
	}
	defer root.Close()
	local := profileReader{manager: manager, repo: repo, root: root}
	if manager.config.SearchMode == config.SearchLocal {
		return local.read(ctx, request)
	}

	other := manager.companion
	other.mu.Lock()
	primaryRepo, found := other.codebases[repo.ID]
	other.mu.Unlock()
	if !found || primaryRepo.CanonicalPath != repo.CanonicalPath {
		primaryRepo = other.discoverProfileIndex(repo)
	}

	first := profileReader{manager: other, repo: primaryRepo, root: root}
	if manager.config.SearchMode == config.SearchPrimary {
		return first.read(ctx, request)
	}

	coverage, ok := other.semantic.(codeCoverage)
	if !ok {
		return nil, errMissingCoverage
	}

	return orderedSearch(ctx, request, first, local, coverage)
}

// Check the file against this index's committed snapshot before serving it.
// A deferred index can still contain a previous version of the file.
func (reader profileReader) read(
	ctx context.Context,
	request codeQuery,
) ([]model.StoredChunk, error) {
	manager := reader.manager
	if manager.registryOwner != nil && manager.config.SearchMode != config.SearchPrimary {
		if err := manager.checkSearchAvailability(ctx); err != nil {
			return nil, err
		}
	}

	rows, err := manager.queryIndex(ctx, request)
	if err != nil {
		manager.noteDependencyFailure(err)
		slog.WarnContext(ctx, "query index failed", "err", err)

		return nil, fmt.Errorf("%s search: %w", manager.reportedVectorBackend(), err)
	}

	manager.noteDependencyHealthy()
	if len(rows) == 0 {
		return rows, nil
	}

	checkpoint := manager.loadLiveCheckpoint(
		ctx,
		reader.repo,
		reader.repo.EffectiveConfig.IgnoreDigest,
	)
	if !checkpoint.usable() {
		slog.WarnContext(
			ctx,
			"index snapshot unavailable",
			"backend",
			manager.reportedVectorBackend(),
		)

		return nil, fmt.Errorf(
			"%s index: %w",
			manager.reportedVectorBackend(),
			semantic.ErrCollectionNotReady,
		)
	}

	current := make(map[string]bool)

	hits := make([]model.StoredChunk, 0, len(rows))
	for _, row := range rows {
		if err := ctx.Err(); err != nil {
			slog.DebugContext(ctx, "search interrupted", "err", err)

			return nil, fmt.Errorf("search interrupted: %w", err)
		}

		path := row.RelativePath
		if _, seen := current[path]; !seen {
			info, statErr := reader.root.Stat(path)
			current[path] = false
			if statErr != nil ||
				!manager.indexability.Decide(
					ctx,
					reader.repo.ID,
					request.root,
					path,
					info,
				).Indexed {
				continue
			}

			data, readErr := fileio.Run(ctx, "profileReader.read", path, reader.root.ReadFile)
			current[path] = readErr == nil &&
				checkpoint.snapshot.Files[path] == merkle.ContentHash(data)
		}

		if current[path] {
			row.SearchBackend = manager.reportedVectorBackend()
			hits = append(hits, row)
		}
	}

	return hits, nil
}

// Probe the store before preparing a collection. A disconnected client can
// otherwise spend the entire search deadline retrying a collection load.
func (manager *Manager) checkSearchAvailability(ctx context.Context) error {
	probe, cancel := context.WithTimeout(ctx, dependencyProbeTimeout)
	defer cancel()

	if err := manager.semantic.ProbeHealth(probe); err != nil {
		manager.noteDependencyFailure(err)
		slog.WarnContext(ctx, "primary search probe failed", "err", err)

		return fmt.Errorf("check primary search availability: %w", err)
	}

	return nil
}

func retrySearch(ctx context.Context, err error) bool {
	if ctx.Err() != nil || errors.Is(err, context.Canceled) {
		return false
	}

	if failure, ok := errors.AsType[*adapterr.AdapterError](err); ok {
		if slices.Contains(
			[]adapterr.Class{
				adapterr.ClassInvalidArgument,
				adapterr.ClassInvalidPath,
				adapterr.ClassMaintenance,
				adapterr.ClassCapabilityDisabled,
				adapterr.ClassEmbedCancelled,
				adapterr.ClassEmbedderRejected,
			},
			failure.Class,
		) {
			return false
		}
	}

	return !slices.Contains(
		[]codes.Code{
			codes.Canceled,
			codes.InvalidArgument,
			codes.OutOfRange,
			codes.Unauthenticated,
			codes.PermissionDenied,
		},
		status.Code(err),
	)
}

// Reserve part of a caller deadline for the next reader if the first stalls.
func primaryContext(ctx context.Context) (context.Context, context.CancelFunc) {
	if deadline, ok := ctx.Deadline(); ok {
		const attempts = 2

		return context.WithTimeout(ctx, time.Until(deadline)/attempts)
	}

	return context.WithCancel(ctx)
}

func orderedSearch(
	ctx context.Context,
	request codeQuery,
	first rankedReader,
	second rankedReader,
	coverage codeCoverage,
) ([]model.StoredChunk, error) {
	if err := ctx.Err(); err != nil {
		slog.DebugContext(ctx, "search interrupted", "err", err)

		return nil, fmt.Errorf("search interrupted: %w", err)
	}

	if request.limit <= 0 {
		request.limit = 10
	}

	defer indexmetrics.Start("search.ordered", "queries", 1)()
	primary, cancel := primaryContext(ctx)
	hits, firstErr := first.read(primary, request)
	cancel()
	if err := ctx.Err(); err != nil {
		slog.DebugContext(ctx, "search interrupted", "err", err)

		return nil, fmt.Errorf("search interrupted: %w", err)
	}

	if firstErr != nil && !retrySearch(ctx, firstErr) {
		return nil, firstErr
	}

	if firstErr != nil {
		indexmetrics.Record("search.primary_failure", "queries", 1, 0)
		slog.WarnContext(ctx, "primary search failed", "err", firstErr)
		hits = nil
	}

	hits = semantic.DeduplicateChunks(hits)
	if len(hits) >= int(request.limit) {
		return hits[:request.limit], nil
	}

	endSupplement := indexmetrics.Start("search.supplement", "queries", 1)
	extras, err := supplement(ctx, request, hits, second, coverage, firstErr == nil)
	endSupplement()
	if err != nil {
		if !retrySearch(ctx, err) {
			return nil, err
		}

		if len(hits) > 0 {
			slog.WarnContext(ctx, "supplemental search failed", "err", err)

			return hits, nil
		}

		if firstErr != nil {
			return nil, &adapterr.AdapterError{
				Class: adapterr.ClassInternal,
				Code:  "search_backends_failed",
				Message: "Both search indexes failed: " + adapterr.Code(
					firstErr,
				) + " and " + adapterr.Code(err),
				Hint:          "Check the daemon log for both index errors.",
				SafeForClient: true,
				Cause:         errors.Join(firstErr, err),
			}
		}

		return nil, err
	}

	indexmetrics.Record("search.supplemental", "hits", max(0, len(extras)-len(hits)), 0)

	return extras, nil
}

func supplement(
	ctx context.Context,
	request codeQuery,
	hits []model.StoredChunk,
	second rankedReader,
	coverage codeCoverage,
	check bool,
) ([]model.StoredChunk, error) {
	target := int(request.limit)
	// A covered result can outrank every uncovered one in the second index.
	// Grow the candidate window until the page fills or the reader is exhausted.
	for {
		rows, err := second.read(ctx, request)
		if err != nil {
			return nil, err
		}

		if err := ctx.Err(); err != nil {
			slog.DebugContext(ctx, "search interrupted", "err", err)

			return nil, fmt.Errorf("search interrupted: %w", err)
		}

		if len(rows) == 0 {
			return hits, nil
		}

		if !check {
			return limitHits(rows, target), nil
		}

		extra, coverageErr := uncovered(ctx, coverage, request.root, rows)
		if coverageErr != nil {
			if !retrySearch(ctx, coverageErr) {
				return nil, coverageErr
			}

			slog.WarnContext(ctx, "coverage failed, using secondary results", "err", coverageErr)

			return limitHits(rows, target), nil
		}

		hits = append(hits, extra...)
		hits = limitHits(hits, target)
		if len(hits) >= target || len(rows) < int(request.limit) || request.limit >= 16384 {
			return hits, nil
		}

		request.limit *= 2
	}
}

func uncovered(
	ctx context.Context,
	coverage codeCoverage,
	root string,
	rows []model.StoredChunk,
) ([]model.StoredChunk, error) {
	covered, err := coverage.CoveredChunks(ctx, root, rows)
	if err != nil {
		slog.WarnContext(ctx, "index coverage unavailable", "err", err)

		return nil, fmt.Errorf("query index coverage: %w", err)
	}

	if len(covered) != len(rows) {
		return nil, semantic.ErrSearchResultIncomplete
	}

	extra := make([]model.StoredChunk, 0, len(rows))

	for i, skip := range covered {
		if !skip {
			extra = append(extra, rows[i])
		}
	}

	return extra, nil
}

func limitHits(hits []model.StoredChunk, target int) []model.StoredChunk {
	hits = semantic.DeduplicateChunks(hits)

	return hits[:min(target, len(hits))]
}

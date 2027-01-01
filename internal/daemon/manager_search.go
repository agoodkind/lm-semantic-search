package daemon

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"goodkind.io/lm-semantic-search/indexmetrics"

	"goodkind.io/lm-semantic-search/internal/adapterr"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
	"goodkind.io/lm-semantic-search/internal/status"
	"goodkind.io/lm-semantic-search/internal/view"
)

// SearchCode performs a semantic search over indexed chunk content.
//
// With ingestion disabled, search reads the existing collection without
// migrating its schema or scheduling a rebuild.
//
// Results:
//   - An existing collection returns matching chunks.
//   - A missing collection returns collection_missing when ingestion is off.
func (manager *Manager) SearchCode(
	ctx context.Context,
	requestedPath string,
	query string,
	limit int32,
	extensionFilter []string,
) (SearchOutcome, error) {
	normalizedExtensions, preconditionErr := manager.searchPreconditions(extensionFilter)
	if preconditionErr != nil {
		return SearchOutcome{}, preconditionErr
	}

	codebase, activeJob, found, _, err := manager.GetIndex(ctx, requestedPath)
	if err != nil {
		return SearchOutcome{}, err
	}

	if !found {
		slog.WarnContext(ctx, "search requires a tracked repository", "path", requestedPath)

		return SearchOutcome{}, fmt.Errorf(
			"search codebase %s: %w",
			requestedPath,
			adapterr.NewNotIndexed(requestedPath, nil),
		)
	}

	// A worktree the daemon just discovered on this read has no collection yet,
	// so there is nothing to search and serving the parent's collection would
	// return wrong-branch content. Return the discovered note with no results; the
	// deferred build (already scheduled by GetIndex) makes it searchable shortly.
	if codebase.Status == model.CodebaseStatusDiscovered {
		if manager.config.IngestionDisabled {
			return SearchOutcome{}, fmt.Errorf(
				"search discovered codebase %s: %w",
				requestedPath,
				adapterr.NewNotIndexed(requestedPath, nil),
			)
		}

		stateNote := heldForSourceSearchNote
		if !manager.waitsForSourceFirstBuild(codebase.CanonicalPath) {
			stateNote = discoveredSearchNote(manager.selectWorktreeReuseSource(codebase))
		}

		return SearchOutcome{
			Codebase:  codebase,
			ActiveJob: activeJob,
			Results:   []model.StoredChunk{},
			StateNote: stateNote,
		}, nil
	}

	stateNote := ""
	if codebase.Status == model.CodebaseStatusQuarantined {
		stateNote = quarantinedSearchNote(codebase.Quarantine)
	}

	// When the query targets a nested directory of a larger covering index, scope
	// the search to that subtree so results come only from the requested path,
	// not the whole parent index.
	relativePathPrefix := subtreePrefix(requestedPath, codebase.CanonicalPath)
	request := codeQuery{
		root:       codebase.CanonicalPath,
		query:      query,
		extensions: normalizedExtensions,
		prefix:     relativePathPrefix,
		limit:      limit,
	}
	if manager.companion != nil {
		results, searchErr := manager.searchProfiles(ctx, codebase, request)
		if searchErr != nil {
			return SearchOutcome{}, searchErr
		}

		return SearchOutcome{
			Codebase:  codebase,
			ActiveJob: activeJob,
			Results:   results,
			StateNote: stateNote,
		}, nil
	}

	if manager.semantic == nil {
		return SearchOutcome{}, fmt.Errorf(
			"search unavailable: %w",
			adapterr.NewMilvusUnavailable(semantic.ErrUnavailable),
		)
	}

	chunks, semanticErr := manager.queryIndex(ctx, request)

	return manager.searchCollectionOutcome(
		ctx,
		codebase,
		activeJob,
		manager.semantic.CollectionName(codebase.CanonicalPath),
		stateNote,
		chunks,
		semanticErr,
	)
}

func (manager *Manager) queryIndex(
	ctx context.Context,
	request codeQuery,
) ([]model.StoredChunk, error) {
	started := time.Now()
	results, err := manager.searchBackend(ctx, request)
	indexmetrics.Search(string(manager.reportedVectorBackend()), started, len(results), err)

	return results, err
}

func (manager *Manager) searchBackend(
	ctx context.Context,
	request codeQuery,
) ([]model.StoredChunk, error) {
	collectionName, err := manager.prepareSearchCollection(ctx, request.root)
	if err != nil {
		return nil, err
	}

	lease, leaseErr := manager.semantic.AcquireCollection(ctx, collectionName)
	if leaseErr != nil {
		manager.noteDependencyFailure(leaseErr)
		slog.ErrorContext(
			ctx,
			"acquire search collection failed",
			"collection",
			collectionName,
			"err",
			leaseErr,
		)

		return nil, fmt.Errorf("acquire search collection %s: %w", collectionName, leaseErr)
	}
	defer lease.Release()

	rows, err := manager.semantic.Search(
		ctx,
		request.root,
		request.query,
		request.limit,
		request.extensions,
		request.prefix,
	)
	if err != nil {
		return nil, fmt.Errorf("query collection %s: %w", collectionName, err)
	}

	return rows, nil
}

func (manager *Manager) prepareSearchCollection(
	ctx context.Context,
	codebasePath string,
) (string, error) {
	if manager.semantic == nil || !manager.semantic.Available() {
		storeErr := adapterr.NewMilvusUnavailable(semantic.ErrUnavailable)
		manager.noteDependencyFailure(storeErr)
		slog.ErrorContext(
			ctx,
			"semantic search unavailable",
			"codebase_path",
			codebasePath,
			"err",
			storeErr,
		)

		return "", fmt.Errorf("search codebase %s: %w", codebasePath, storeErr)
	}

	collectionName := manager.semantic.CollectionName(codebasePath)
	if manager.config.IngestionDisabled {
		return collectionName, nil
	}

	if err := manager.semantic.PrepareCollection(ctx, collectionName); err != nil {
		manager.noteDependencyFailure(err)

		return "", fmt.Errorf("prepare search collection %s: %w", collectionName, err)
	}

	return collectionName, nil
}

func (manager *Manager) searchCollectionOutcome(
	ctx context.Context,
	codebase model.Codebase,
	activeJob *model.Job,
	collectionName string,
	stateNote string,
	chunks []model.StoredChunk,
	semanticErr error,
) (SearchOutcome, error) {
	switch {
	case semanticErr == nil:
		// A search that returns no error exercised both shared dependencies, which
		// is why it may clear any mode rather than only the store's. Both backends
		// read the collection, embed the query against the live endpoint, then run
		// the ranked query, and each step returns its own error, so reaching here
		// is positive evidence that the store answered and the embedder answered.
		// The result count is not part of that evidence: an indexed codebase with
		// no match for this query returns zero rows from a perfectly healthy
		// pipeline. This mirrors the indexing rule that only a real embed clears
		// the banner.
		manager.noteDependencyHealthy()

		return SearchOutcome{
			Codebase:  codebase,
			ActiveJob: activeJob,
			Results:   semantic.DeduplicateChunks(chunks),
			StateNote: stateNote,
		}, nil
	case (errors.Is(semanticErr, semantic.ErrCollectionNotReady) ||
		errors.Is(semanticErr, semantic.ErrSearchResultIncomplete)) &&
		codebase.Status == model.CodebaseStatusIndexing:
		return SearchOutcome{
			Codebase:  codebase,
			ActiveJob: activeJob,
			Results:   []model.StoredChunk{},
			StateNote: stateNote,
		}, nil
	case errors.Is(semanticErr, semantic.ErrCollectionMissing):
		return manager.searchMissingCollection(ctx, codebase, activeJob, semanticErr)
	case errors.Is(semanticErr, semantic.ErrUnavailable):
		storeErr := adapterr.NewMilvusUnavailable(semanticErr)
		manager.noteDependencyFailure(storeErr)
		slog.ErrorContext(
			ctx,
			"semantic search unavailable",
			"codebase_path",
			codebase.CanonicalPath,
			"err",
			storeErr,
		)

		return SearchOutcome{}, fmt.Errorf(
			"query search collection %s: %w",
			collectionName,
			storeErr,
		)
	default:
		// Record a shared-infrastructure outage from the search path too, not
		// only from index jobs, so a failed search trips the same banner. The
		// recorder no-ops for any error that is not a real outage.
		manager.noteDependencyFailure(semanticErr)
		slog.ErrorContext(
			ctx,
			"semantic search failed",
			"codebase_path",
			codebase.CanonicalPath,
			"err",
			semanticErr,
		)

		return SearchOutcome{}, fmt.Errorf(
			"semantic search for %s: %w",
			codebase.CanonicalPath,
			semanticErr,
		)
	}
}

func (manager *Manager) searchMissingCollection(
	ctx context.Context,
	codebase model.Codebase,
	activeJob *model.Job,
	semanticErr error,
) (SearchOutcome, error) {
	mode := decideSearchCollectionMode(codebase, activeJob, collectionPresenceMissing)
	if !manager.config.IngestionDisabled && mode == searchCollectionModeAutomaticRepair {
		return SearchOutcome{
			Codebase:  codebase,
			ActiveJob: activeJob,
			Results:   []model.StoredChunk{},
			StateNote: status.StateNoteFor(status.SearchRepairing),
		}, nil
	}

	missing := adapterr.NewIndexDataLost(codebase.CanonicalPath, semanticErr)
	if manager.config.IngestionDisabled {
		missing.Hint = "set ingestionEnabled to true in config.json and restart the daemon to allow a rebuild"
	}

	slog.WarnContext(
		ctx,
		"search collection missing",
		"codebase_path",
		codebase.CanonicalPath,
		"err",
		missing,
	)

	return SearchOutcome{}, fmt.Errorf(
		"search missing collection for %s: %w",
		codebase.CanonicalPath,
		missing,
	)
}

// searchPreconditions checks what a search needs before it resolves a path:
// a usable extension filter, and a daemon that is not in maintenance mode. The
// maintenance refusal comes before any store call, so a search during a store
// restore neither probes nor loads a collection.
func (manager *Manager) searchPreconditions(
	extensionFilter []string,
) ([]string, *adapterr.AdapterError) {
	normalizedExtensions, err := semantic.ValidateExtensionFilter(extensionFilter)
	if err != nil {
		return nil, adapterr.NewInvalidPath(err.Error(), err)
	}

	if refusal := manager.maintenanceRefusal(); refusal != nil {
		return nil, refusal
	}

	if manager.config.SearchDisabled {
		return nil, adapterr.NewSearchDisabled()
	}

	return normalizedExtensions, nil
}

func discoveredSearchNote(selection worktreeReuseSelection) string {
	note := "This worktree was just discovered and is not indexed yet; its build is starting now"
	switch {
	case selection.unavailable != view.WorktreeReuseAvailable:
		note += fmt.Sprintf(" (source reuse unavailable because of %s)", selection.unavailable)
	case selection.sourcePath != "":
		note += fmt.Sprintf(" (reusing embeddings from %s)", selection.sourcePath)
	}

	return note + ". Search again shortly."
}

const heldForSourceSearchNote = "The build for the discovered, unindexed worktree starts after the recorded source finishes its first index. The next search should run after the worktree build finishes."

func quarantinedSearchNote(quarantine *model.QuarantineState) string {
	if quarantine == nil {
		return "Search is serving the last known-good index while destructive sync is paused after a suspicious large disappearance."
	}

	return fmt.Sprintf(
		"Search is serving the last known-good index while destructive sync is paused after a suspicious large disappearance (%d of %d tracked files in the last %s observation).",
		quarantine.LastMissingCount,
		quarantine.LastTotalCount,
		defaultQuarantineTrigger(quarantine.LastTrigger),
	)
}

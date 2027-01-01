package daemon

import (
	"context"
	"errors"
	"log/slog"

	"goodkind.io/lm-semantic-search/internal/indexer"
	"goodkind.io/lm-semantic-search/internal/model"
)

func (manager *Manager) handleChangedFile(
	ctx context.Context,
	job model.Job,
	state deltaState,
	relativePath string,
	result *indexer.Result,
	pending *fileBatch,
) deltaOutcome {
	fileResult, err := state.source.indexOne(ctx, relativePath)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			manager.updateJobCancelled(ctx, job.ID)
		} else {
			manager.updateJobFailed(ctx, job.ID, err)
		}

		return deltaOutcome{fallback: false, handled: true, progressed: false}
	}

	if fileResult.Removed {
		return manager.handleRemovedFile(ctx, job, state, relativePath, fileResult)
	}

	if fileResult.Skipped {
		switch fileResult.SkipReason {
		case indexer.SkipOversize:
			result.SkippedFiles = append(result.SkippedFiles, relativePath)
			result.SkippedOversize++
		case indexer.SkipPending:
			// Transient, not a permanent skip, so it stays out of SkippedFiles (the
			// ready-view's non-UTF-8 summary) and counts only as pending.
			result.SkippedPending++
		case indexer.SkipUnreadable, indexer.SkipNone:
			result.SkippedFiles = append(result.SkippedFiles, relativePath)
			result.SkippedUnreadable++
		}

		return deltaOutcome{fallback: false, handled: false, progressed: false}
	}

	if pending != nil && !fileResult.RemovalOverride {
		return manager.queueFile(ctx, job, state, relativePath, fileResult, pending)
	}

	if state.semantic {
		removal := effectiveRemoval(state.source, fileResult, relativePath)
		if outcome := manager.applyChangedFileSemantic(
			ctx,
			job,
			state,
			relativePath,
			fileResult,
			removal,
		); outcome.fallback ||
			outcome.handled {
			return outcome
		}
	}

	state.working[relativePath] = fileResult.FileHash
	result.Chunks = append(result.Chunks, fileResult.Chunks...)
	result.TotalChunks += safeInt32(len(fileResult.Chunks))
	result.TotalBytes += storedChunkBytes(fileResult.Chunks)
	result.IndexedFiles++

	return deltaOutcome{fallback: false, handled: false, progressed: true}
}

func (manager *Manager) handleRemovedFile(
	ctx context.Context,
	job model.Job,
	state deltaState,
	relativePath string,
	fileResult indexer.OneFileResult,
) deltaOutcome {
	slog.InfoContext(
		ctx,
		"converge.remove",
		"component",
		"daemon",
		"subcomponent",
		"delta",
		"path",
		relativePath,
		"semantic",
		state.semantic,
	)
	if state.semantic {
		removal := effectiveRemoval(state.source, fileResult, relativePath)
		// Empty removals are valid delete-nothing overrides, so they advance state
		// without a semantic write.
		if !removal.Empty() {
			if outcome := manager.applyReindexForState(
				ctx,
				job,
				state,
				nil,
				removal,
				"per-file removal",
			); outcome.fallback ||
				outcome.handled {
				return outcome
			}
		}
	}

	delete(state.working, relativePath)

	return deltaOutcome{fallback: false, handled: false, progressed: true}
}

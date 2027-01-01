package daemon

import (
	"context"

	"goodkind.io/lm-semantic-search/internal/indexer"
	"goodkind.io/lm-semantic-search/internal/model"
)

// Each replacement rebuilds the local search graph. Group nearby files and
// advance their checkpoints together only after the store accepts the write.
type fileBatch struct {
	paths  []string
	hashes []string
	chunks []model.StoredChunk
	reuse  map[string]model.ReuseVector
}

func (state deltaState) unchanged(path string) bool {
	_, forced := state.forced[path]
	hash, found := state.plan.seedSnapshot.Files[path]

	return found && !forced && hash == state.plan.currentSnapshot.Files[path]
}

func (batch *fileBatch) full() bool {
	const maxFiles = 24
	const maxChunks = 256

	return len(batch.paths) >= maxFiles || len(batch.chunks) >= maxChunks
}

func (manager *Manager) queueFile(
	ctx context.Context,
	job model.Job,
	state deltaState,
	path string,
	file indexer.OneFileResult,
	batch *fileBatch,
) deltaOutcome {
	if len(batch.paths) > 0 {
		state.reuse = batch.reuse
	}

	prepared, err := manager.reuseStateForChangedFile(
		ctx,
		state,
		path,
		file,
		effectiveRemoval(state.source, file, path),
		job.Forced,
	)
	if err != nil {
		manager.finishJobForReuseFailure(ctx, job.ID, err)

		return deltaOutcome{handled: true, fallback: false, progressed: false}
	}

	batch.reuse = prepared.reuse
	batch.paths = append(batch.paths, path)
	batch.hashes = append(batch.hashes, file.FileHash)
	batch.chunks = append(batch.chunks, file.Chunks...)

	return deltaOutcome{handled: false, fallback: false, progressed: false}
}

func (manager *Manager) flushFiles(
	ctx context.Context,
	job model.Job,
	state deltaState,
	result *indexer.Result,
	batch *fileBatch,
) deltaOutcome {
	state.reuse = batch.reuse
	outcome := manager.applyReindexForState(
		ctx,
		job,
		state,
		batch.chunks,
		state.source.removalFor(batch.paths),
		"file batch",
	)
	if outcome.handled || outcome.fallback {
		return outcome
	}

	for i, path := range batch.paths {
		state.working[path] = batch.hashes[i]
	}

	result.Chunks = append(result.Chunks, batch.chunks...)
	result.TotalChunks += safeInt32(len(batch.chunks))
	result.TotalBytes += storedChunkBytes(batch.chunks)
	result.IndexedFiles += safeInt32(len(batch.paths))
	*batch = fileBatch{paths: nil, hashes: nil, chunks: nil, reuse: nil}

	return deltaOutcome{handled: false, fallback: false, progressed: true}
}

func (manager *Manager) newFileBatch(state deltaState) *fileBatch {
	_, code := state.source.(codeItemSource)
	if code && state.semantic && !state.staging && len(state.plan.diff.Modified) > 1 &&
		manager.reportedVectorBackend() == model.VectorBackendLocal {
		return &fileBatch{paths: nil, hashes: nil, chunks: nil, reuse: nil}
	}

	return nil
}

func (manager *Manager) processFile(
	ctx context.Context,
	job model.Job,
	state deltaState,
	changed []string,
	index int,
	result *indexer.Result,
	batch *fileBatch,
) (deltaOutcome, bool) {
	relativePath := changed[index]
	outcome := manager.handleChangedFile(ctx, job, state, relativePath, result, batch)
	if outcome.fallback || outcome.handled {
		return outcome, false
	}

	if batch != nil && len(batch.paths) > 0 {
		if !batch.full() && index+1 < len(changed) &&
			!state.unchanged(changed[index+1]) {
			if err := manager.checkpointJob(ctx); err != nil {
				return deltaOutcome{handled: true, progressed: false, fallback: false}, false
			}

			return outcome, true
		}

		outcome = manager.flushFiles(ctx, job, state, result, batch)
		if outcome.fallback || outcome.handled {
			return outcome, false
		}
	}

	return outcome, false
}

// deltaOutcome reports what happened inside a runDeltaSync step.
// fallback=true tells the caller to drop to full Replace. handled=true
// means the step terminated the job (failed, cancelled, or progressed
// normally and the caller should not run later steps). progressed=true means
// the step changed the working set (an item embedded or removed), which is
// what makes a checkpoint write worthwhile; a skipped item leaves it false so
// the per-item loop does not rewrite an unchanged snapshot.
type deltaOutcome struct {
	fallback   bool
	handled    bool
	progressed bool
}

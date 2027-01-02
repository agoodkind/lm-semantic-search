package daemon

import (
	"context"

	"goodkind.io/lm-semantic-search/internal/batchprogress"

	"goodkind.io/lm-semantic-search/internal/semantic"
)

type writeTotalsJobKey struct{}

func withWriteTotalsJob(ctx context.Context, jobID string) context.Context {
	return context.WithValue(ctx, writeTotalsJobKey{}, jobID)
}

func writeTotalsJobID(ctx context.Context) string {
	jobID, _ := ctx.Value(writeTotalsJobKey{}).(string)
	return jobID
}

// trackJobWrites counts each increase in one call's cumulative progress once.
func (manager *Manager) trackJobWrites(
	ctx context.Context,
	jobID string,
	next func(semantic.Progress),
) (context.Context, func(semantic.Progress)) {
	var reportedRows, reportedBatches int32
	var current batchprogress.Event

	ctx = batchprogress.Observe(
		ctx,
		func(event batchprogress.Event) {
			current = event
			completed := safeInt32(event.Completed)
			change := max(completed-reportedBatches, 0)
			reportedBatches = max(reportedBatches, completed)
			manager.recordJobWork(jobID, 0, int64(change), &event)
		},
	)

	return ctx, func(progress semantic.Progress) {
		rows := max(progress.CollectionRowsWritten-reportedRows, 0)
		batches := max(progress.EmbeddingCallsCompleted-reportedBatches, 0)
		reportedRows = max(reportedRows, progress.CollectionRowsWritten)
		reportedBatches = max(reportedBatches, progress.EmbeddingCallsCompleted)
		manager.addJobWriteTotals(jobID, int64(rows), int64(batches))
		if next != nil {
			if current.Planned > 0 {
				progress.EmbeddingBatchesTotal = safeInt32(current.Planned)
				progress.EmbeddingBatchesCompleted = safeInt32(current.Completed)
			}

			next(progress)
		}
	}
}

func (manager *Manager) addJobWriteTotals(jobID string, rows, batches int64) {
	manager.recordJobWork(jobID, rows, batches, nil)
}

func (manager *Manager) recordJobWork(
	jobID string,
	rows int64,
	batches int64,
	event *batchprogress.Event,
) {
	if jobID == "" || event == nil && rows == 0 && batches == 0 {
		return
	}

	manager.transitionMutex.Lock()
	defer manager.transitionMutex.Unlock()
	manager.mu.Lock()
	defer manager.mu.Unlock()
	job, found := manager.jobs[jobID]
	if !found || isTerminalJobState(job.State) {
		return
	}

	if event != nil {
		reportBatch(&job, *event)
	}

	if job.Progress.WriteTotals != nil {
		totals := *job.Progress.WriteTotals
		totals.CollectionRowsWritten += rows
		totals.EmbeddingBatchesCompleted += batches
		job.Progress.WriteTotals = &totals
	}

	manager.jobs[jobID] = job
	manager.journalJobProgressLocked(job)
}

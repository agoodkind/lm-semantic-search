package daemon

import (
	"strconv"

	"goodkind.io/lm-semantic-search/internal/batchprogress"
	"goodkind.io/lm-semantic-search/internal/clock"
	"goodkind.io/lm-semantic-search/internal/model"
)

func reportBatch(job *model.Job, event batchprogress.Event) {
	if job.State != model.JobStateRunning {
		return
	}

	if event.FirstPath != "" {
		job.Progress.Phase = "Embedding " + strconv.Quote(event.FirstPath)
		if event.LastPath != event.FirstPath {
			job.Progress.Phase += " through " + strconv.Quote(event.LastPath)
		}
	}

	job.UpdatedAt = clock.Now()
	job.Progress.LastEventAt = job.UpdatedAt
	job.Progress.HeartbeatAt = job.UpdatedAt
	if event.Completed == 0 {
		job.Progress.CollectionRowsWritten = 0
	}

	job.Progress.EmbeddingBatchesTotal = safeInt32(event.Planned)
	job.Progress.EmbeddingBatchesCompleted = safeInt32(event.Completed)
}

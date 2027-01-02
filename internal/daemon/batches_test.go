package daemon

import (
	"context"
	"strings"
	"testing"

	"goodkind.io/lm-semantic-search/embedding"
	"goodkind.io/lm-semantic-search/internal/clock"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

func TestBatchProgressBeforeWrite(t *testing.T) {
	t.Parallel()
	manager, _, root := newTestManager(t)
	job := newQueuedJob(
		"batch",
		root,
		root,
		testClientInfo(),
		string(jobOperationIndex),
		false,
		defaultIndexConfig(),
		emptyAdmissionBudget,
		clock.Now(),
	)
	job.State = model.JobStateRunning
	job.Progress.CollectionRowsWritten = 1
	manager.mu.Lock()
	manager.jobs[job.ID] = job
	manager.mu.Unlock()
	ctx, write := manager.trackJobWrites(t.Context(), job.ID, nil)
	chunks := []model.StoredChunk{
		{RelativePath: "large.go", Content: "first"},
		{RelativePath: "large.go", Content: "second"},
	}
	calls := 0
	embed := func(context.Context, []string) (embedding.BatchResult, error) {
		current, _ := manager.GetJob(job.ID)
		p := current.Progress
		if !strings.Contains(p.Phase, "large.go") || int(p.EmbeddingBatchesCompleted) != calls ||
			p.EmbeddingBatchesTotal != 2 ||
			p.CollectionRowsWritten != 0 ||
			p.WriteTotals.CollectionRowsWritten != 0 ||
			p.FilesProcessed != 0 {
			t.Fatalf("before request %d: %+v", calls, p)
		}

		calls++

		return embedding.BatchResult{Vectors: [][]float32{{1}}, Skipped: nil}, nil
	}
	_, _, _, err := semantic.EmbedChunksSplittingOversize(
		ctx,
		chunks,
		512,
		semantic.NewChunkPacker(1, 512),
		embed,
	)
	if err != nil {
		t.Fatal(err)
	}

	current, _ := manager.GetJob(job.ID)
	if current.Progress.WriteTotals.EmbeddingBatchesCompleted != 2 ||
		current.Progress.WriteTotals.CollectionRowsWritten != 0 {
		t.Fatalf("before commit: %+v", current.Progress.WriteTotals)
	}

	var committed semantic.Progress
	committed.CollectionRowsWritten = 2
	committed.EmbeddingCallsCompleted = 2
	write(committed)
	current, _ = manager.GetJob(job.ID)
	if current.Progress.WriteTotals.EmbeddingBatchesCompleted != 2 ||
		current.Progress.WriteTotals.CollectionRowsWritten != 2 {
		t.Fatalf("after commit: %+v", current.Progress.WriteTotals)
	}
}

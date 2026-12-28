package daemon

import (
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/jobscheduler"
	"goodkind.io/lm-semantic-search/internal/model"
)

func TestGetStatusReportsDaemonRootAndRawMetrics(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	manager := &Manager{
		config: config.Config{
			StateRoot:  root,
			SocketPath: filepath.Join(t.TempDir(), "custom.sock"),
		},
		startedAt: time.Unix(1700000000, 0),
		codebases: map[string]model.Codebase{
			"code": {
				ID:                 "code",
				LiveFileTotal:      15,
				LiveChunkTotal:     35,
				AutoIndexingPaused: true,
				LastFailedRun:      &model.IndexRunFailure{JobID: "failed", TraceID: "trace"},
				LastSuccessfulRun: &model.IndexRunSummary{
					IndexedFiles: 14,
					SkippedFiles: []string{"binary"},
					TotalChunks:  31,
					TotalBytes:   600,
				},
			},
		},
		jobs: map[string]model.Job{
			"active": {
				ID:            "active",
				State:         model.JobStateRunning,
				QueueSequence: 19,
				Progress: model.Progress{
					FilesSkippedOversize:   2,
					FilesSkippedUnreadable: 3,
					ChunksProcessed:        24,
				},
			},
			"done": {ID: "done", State: model.JobStateCompleted},
		},
		jobScheduler: jobscheduler.New(t.Context(), 1, nil),
	}
	server := &GRPCServer{manager: manager}
	reply, err := server.GetStatus(t.Context(), &pb.GetStatusRequest{})
	if err != nil {
		t.Fatal(err)
	}

	if reply.GetStateRoot() != root || len(reply.GetActivity()) != 1 {
		t.Fatalf("root = %q, active rows = %d", reply.GetStateRoot(), len(reply.GetActivity()))
	}

	for _, record := range []string{
		"scheduler.yields 0 yields",
		"codebases.code.last_successful_run.indexed_files 14 files",
		"codebases.code.last_successful_run.skipped_files[0] binary",
		"codebases.code.last_successful_run.total_chunks 31 chunks",
		"codebases.code.last_successful_run.total_bytes 600 bytes",
		"codebases.code.id code",
		"codebases.code.auto_indexing_paused true",
		"codebases.code.last_failed_run.job_id failed",
		"codebases.code.last_failed_run.trace_id trace",
		"codebases.code.liveFileTotal 15 files",
		"codebases.code.liveChunkTotal 35 chunks",
		"activity.0.state running",
		"activity.0.files_skipped_oversize 2 files",
		"activity.0.files_skipped_unreadable 3 files",
		"activity.0.chunks_processed 24 chunks",
		"activity.0.queue_sequence 19",
	} {
		if !strings.Contains(reply.GetDisplayText(), record) {
			t.Errorf("status omitted %q", record)
		}
	}
}

func TestAllocatorMetricsPreserveRawNumbers(t *testing.T) {
	t.Parallel()

	var mem runtime.MemStats
	mem.PauseNs[255] = 123456
	mem.PauseEnd[255] = 1700000000000000001
	mem.BySize[1].Size = 8
	mem.BySize[1].Mallocs = 17
	mem.BySize[1].Frees = 11

	values := make(map[string]int64)

	for _, metric := range allocatorMetrics(&mem) {
		values[metric.GetName()] = metric.GetIntValue()
	}

	for name, want := range map[string]int64{
		"memstats.PauseNs[255]":      123456,
		"memstats.PauseEnd[255]":     1700000000000000001,
		"memstats.BySize[1].Size":    8,
		"memstats.BySize[1].Mallocs": 17,
		"memstats.BySize[1].Frees":   11,
	} {
		if values[name] != want {
			t.Errorf("%s = %d, want %d", name, values[name], want)
		}
	}
}

func TestWatcherRecordsInflightSkip(t *testing.T) {
	logs := captureLogs(t)
	const id = "watcher-overlap"
	manager := &Manager{
		codebases: map[string]model.Codebase{
			id: {
				ID:                id,
				Status:            model.CodebaseStatusIndexed,
				LastSuccessfulRun: &model.IndexRunSummary{IndexedFiles: 1},
			},
		},
	}
	syncer := NewBackgroundSync(config.Config{}, manager)
	if !syncer.beginConverge(id) {
		t.Fatal("expected first converge to start")
	}

	defer syncer.endConverge(id)
	syncer.convergeViaWatcher(t.Context(), id, nil)
	lines := logs.linesContaining(
		"sync_skipped_inflight_total=",
		"codebase_id="+id,
		"operation=converge",
	)
	if len(lines) != 1 || strings.Contains(lines[0], "job_id=") {
		t.Fatalf("expected one skip without a job ID, got %v", lines)
	}
}

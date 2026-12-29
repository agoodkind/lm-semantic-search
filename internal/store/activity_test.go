package store

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"goodkind.io/lm-semantic-search/activity"
	"goodkind.io/lm-semantic-search/internal/model"
)

func TestJobActivityPreservesJournalRecordsAcrossCompaction(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "jobs.jsonl")
	started := time.Unix(1700000000, 0)
	event := model.JobEvent{
		Event:      "job_running",
		OccurredAt: started,
		Job:        model.Job{ID: "job-1", State: model.JobStateRunning, CanonicalPath: "/a & b"},
	}
	if err := AppendJobEvent(path, event); err != nil {
		t.Fatal(err)
	}

	event.Event = "job_completed"
	event.OccurredAt = started.Add(time.Second)
	event.Job.State = model.JobStateCompleted
	if err := AppendJobEventSync(path, event); err != nil {
		t.Fatal(err)
	}

	journal, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	if err := WriteJobEvents(path, []model.JobEvent{event}); err != nil {
		t.Fatal(err)
	}

	records, _, err := activity.Read(root, event.OccurredAt, 0, "", 10)
	if err != nil {
		t.Fatal(err)
	}

	lines := strings.Split(strings.TrimSuffix(string(journal), "\n"), "\n")
	if len(records) != 2 || records[0] != lines[1] || records[1] != lines[0] {
		t.Fatalf("activity differs from the original journal records: %v", records)
	}
}

func TestActivityFailureDoesNotRepeatCommittedJob(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "jobs.jsonl")
	if err := os.WriteFile(filepath.Join(root, "activity"), nil, 0o600); err != nil {
		t.Fatal(err)
	}

	event := model.JobEvent{
		Event:      "job_running",
		OccurredAt: time.Unix(1700000000, 0),
		Job:        model.Job{ID: "job-1", State: model.JobStateRunning},
	}
	if err := AppendJobEventSync(path, event); err != nil {
		t.Fatal(err)
	}

	journal, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	if strings.Count(string(journal), "\n") != 1 ||
		!strings.Contains(string(journal), event.Job.ID) {
		t.Fatal("expected one committed job record despite the activity failure")
	}
}

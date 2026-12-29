//go:build live

package live

import (
	"os"
	"path/filepath"
	"testing"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/config"
)

func TestProfileSwitchAutomaticSync(t *testing.T) {
	live := newHarness(t)
	repo := t.TempDir()
	live.trackCodebasePath(repo)
	write := func(name, content string) {
		t.Helper()
		writeRenameQueueFile(t, filepath.Join(repo, name), "package example\n"+content+"\n")
	}
	write("stable.go", "const Stable = 1")
	write("edit.go", "const Edited = 2")
	write("remove.go", "const Removed = 3")
	initial := startPublicCodebaseIndex(t, live, repo)
	checkProfileJob(t, live, initial, 3, 0)

	standard := live.config
	standard.BackgroundSyncEnabled = true
	offline := standard
	offline.Profile = config.ProfileOffline
	offline = config.ApplyProfile(offline)

	known := map[string]bool{initial.GetId(): true}
	switchTo := func(next config.Config, embedded, removed int32) {
		t.Helper()
		live.restart(func() { live.config = next })
		if embedded == 0 {
			waitForRenameQueueSweep(t)
			for _, job := range live.manager.ListJobs("") {
				if !known[job.ID] {
					t.Fatalf("unchanged %s repository started %s", next.Profile, job.Operation)
				}
			}
			t.Logf("%s started zero jobs after the unchanged sweep", next.Profile)
			return
		}

		var id string
		waitForRenameQueueCondition(t, "automatic profile sync", func() bool {
			for _, job := range live.manager.ListJobs("") {
				if !known[job.ID] {
					id = job.ID
					return true
				}
			}
			return false
		})
		known[id] = true
		checkProfileJob(t, live, waitForPublicJob(t, live, id), embedded, removed)
	}

	switchTo(offline, 3, 0)
	write("edit.go", "const Edited = 222")
	switchTo(standard, 1, 0)
	write("add.go", "const Extra = 4")
	if err := os.Remove(filepath.Join(repo, "remove.go")); err != nil {
		t.Fatal(err)
	}
	switchTo(offline, 2, 1)
	switchTo(standard, 1, 1)
	switchTo(offline, 0, 0)
	switchTo(standard, 0, 0)
}

func checkProfileJob(t *testing.T, live *harness, job *pb.Job, embedded, removed int32) {
	t.Helper()
	current, found := live.manager.GetJob(job.GetId())
	if !found {
		t.Fatalf("missing job %s", job.GetId())
	}
	progress := current.Progress
	t.Logf("%s %s embedded %d chunks and removed %d files",
		job.GetConfig().GetEmbeddingModel(), job.GetOperation(), progress.ChunksEmbedded, progress.FilesRemoved)
	if job.GetState() != "completed" || progress.ChunksEmbedded != embedded ||
		progress.FilesRemoved != removed {
		t.Fatalf("wanted %d embeddings and %d removals, got %v", embedded, removed, job)
	}
}

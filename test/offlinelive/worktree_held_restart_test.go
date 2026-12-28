//go:build offlinelive

package offlinelive

import (
	"os"
	"testing"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/model"
)

const (
	// restartedConcurrentIndexJobs lets a worktree build run beside its sibling's
	// first build, which is the condition under which starting it early embeds
	// content the sibling is about to hold.
	restartedConcurrentIndexJobs = 2

	// crashAfterFiles is how many files each build checkpoints before the
	// daemon is killed.
	crashAfterFiles = 10

	unreadableDirectoryMode = 0o000
	readableDirectoryMode   = 0o755
)

// TestRestartedInterruptedWorktreeWaitsForSiblingFirstBuild proves the repair
// pass of a restarted daemon does not resume a worktree's interrupted build
// while its sibling's first build is running, and that the worktree builds from
// the sibling's vectors once that first build completes.
func TestRestartedInterruptedWorktreeWaitsForSiblingFirstBuild(t *testing.T) {
	harness := newHarness(t)
	repository, worktree := newCommittedRepositoryWithWorktree(t, heldParentFileCount)

	// An operator indexes both checkouts; the daemon exits before either build
	// finishes, which leaves both registered without a completed run.
	harness.startIndexAt(repository)
	harness.startIndexWithSourceAt(worktree, repository)
	harness.restart(restartedHeldOptions())

	harness.requireWorktreeBuildWaitsForSibling(repository, worktree, nil)
}

// TestRestartedFailedWorktreeRetryWaitsForSiblingFirstBuild proves the failed
// build retry of a restarted daemon does not rebuild a worktree while its
// sibling's first build is running, and that the worktree builds from the
// sibling's vectors once that first build completes.
func TestRestartedFailedWorktreeRetryWaitsForSiblingFirstBuild(t *testing.T) {
	harness := newHarness(t)
	repository, worktree := newCommittedRepositoryWithWorktree(t, heldParentFileCount)

	declaringJobID := harness.startIndexWithSourceAt(worktree, repository)
	if _, err := harness.client.CancelJob(
		correlatedContext(),
		&pb.CancelJobRequest{JobId: declaringJobID, Client: harnessClientInfo()},
	); err != nil {
		t.Fatalf("Cancellation of build %s that declared the source failed with error %v.", declaringJobID, err)
	}
	harness.waitForJob(declaringJobID)

	// An unreadable checkout makes the worktree's build fail; the permission is
	// restored before the retry, so only the hold can keep the retry waiting.
	setDirectoryMode(t, worktree, unreadableDirectoryMode)
	t.Cleanup(func() {
		setDirectoryMode(t, worktree, readableDirectoryMode)
	})
	failedRun := harness.waitForJob(harness.startIndexAt(worktree))
	if failedRun.GetState() != string(model.JobStateFailed) {
		t.Fatalf("unreadable worktree build ended %q, want %q", failedRun.GetState(), model.JobStateFailed)
	}
	setDirectoryMode(t, worktree, readableDirectoryMode)
	harness.restart(restartedHeldOptions())

	harness.requireWorktreeBuildWaitsForSibling(repository, worktree, nil)
}

// TestCrashResumedWorktreeWaitsForSiblingFirstBuild proves boot resume does not
// resume a worktree's interrupted build while its sibling's first build, which
// boot resume also restarted, is running. The worktree builds from the sibling's
// vectors once that first build completes.
func TestCrashResumedWorktreeWaitsForSiblingFirstBuild(t *testing.T) {
	harness := newUnstartedHarness(t)
	repository, worktree := newCommittedRepositoryWithWorktree(t, heldParentFileCount)
	options := harnessOptions{
		fileWatcher:            false,
		backgroundSync:         false,
		maxConcurrentIndexJobs: restartedConcurrentIndexJobs,
		resumeOnBoot:           true,
	}

	// Both first builds checkpoint some files, then the daemon dies without
	// shutting down, which leaves both resumable from their checkpoints.
	crash := harness.startCrashableDaemon(options)
	harness.startIndexAt(repository)
	harness.startIndexWithSourceAt(worktree, repository)
	harness.waitForBuildUnderway(repository)
	harness.waitForBuildUnderway(worktree)
	crash()

	harness.start(options, false)
	t.Cleanup(harness.teardown)
	harness.requireWorktreeBuildWaitsForSibling(repository, worktree, nil)
}

// waitForBuildUnderway waits until the build of path has checkpointed files.
func (harness *harness) waitForBuildUnderway(path string) {
	harness.t.Helper()

	harness.waitForStatusWithin(path, jobPollTimeout, "build did not get under way", func(status *pb.GetIndexResponse) bool {
		job := status.GetActiveJob()
		return job.GetState() == string(model.JobStateRunning) &&
			job.GetProgress().GetFilesProcessed() >= crashAfterFiles
	})
}

func restartedHeldOptions() harnessOptions {
	return harnessOptions{
		fileWatcher:            false,
		backgroundSync:         true,
		maxConcurrentIndexJobs: restartedConcurrentIndexJobs,
		resumeOnBoot:           false,
	}
}

// Check recorded job times so a fast source build can finish before the
// first sweep and a short worktree build cannot escape detection between polls.
func (harness *harness) requireWorktreeBuildWaitsForSibling(repository string, worktree string, afterSiblingStarts func()) {
	harness.t.Helper()

	registered, found := harness.codebaseAt(worktree)
	if !found {
		harness.t.Fatalf("worktree %s is not registered", worktree)
	}
	earlierJobs := harness.jobIDsFor(registered.GetId())

	parentJobID := harness.startIndexAt(repository)
	if afterSiblingStarts != nil {
		afterSiblingStarts()
	}
	parentRun := harness.waitForJob(parentJobID)
	requireCompleted(harness.t, parentRun)
	if parentRun.GetCompletedAt() == nil {
		harness.t.Fatal("The source build did not report its completion time.")
	}

	harness.waitForStatusWithin(worktree, worktreeJobAppearTimeout, "The worktree did not start a build after the source finished", func(*pb.GetIndexResponse) bool {
		_, started := harness.newJobFor(registered.GetId(), earlierJobs)
		return started
	})

	for _, job := range harness.jobsFor(registered.GetId()) {
		if _, earlier := earlierJobs[job.GetId()]; earlier {
			continue
		}
		if job.GetStartedAt().AsTime().Before(parentRun.GetCompletedAt().AsTime()) {
			harness.t.Fatalf("The worktree started at %s before the source finished at %s.", job.GetStartedAt().AsTime(), parentRun.GetCompletedAt().AsTime())
		}
		worktreeRun := harness.waitForJob(job.GetId())
		requireCompleted(harness.t, worktreeRun)
		requireReusedWithoutEmbedding(harness.t, worktreeRun)
	}
}

func (harness *harness) jobIDsFor(codebaseID string) map[string]struct{} {
	harness.t.Helper()

	ids := make(map[string]struct{})
	for _, job := range harness.jobsFor(codebaseID) {
		ids[job.GetId()] = struct{}{}
	}
	return ids
}

// newJobFor returns a job for the codebase that is not among earlierJobs.
func (harness *harness) newJobFor(codebaseID string, earlierJobs map[string]struct{}) (*pb.Job, bool) {
	harness.t.Helper()

	for _, job := range harness.jobsFor(codebaseID) {
		if _, earlier := earlierJobs[job.GetId()]; !earlier {
			return job, true
		}
	}
	return nil, false
}

func setDirectoryMode(t *testing.T, directory string, mode os.FileMode) {
	t.Helper()

	if err := os.Chmod(directory, mode); err != nil {
		t.Fatalf("chmod %s to %o: %v", directory, mode, err)
	}
}

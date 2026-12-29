//go:build offlinelive

package offlinelive

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestFixtureGitIgnoresHostHooksAndRepository(t *testing.T) {
	host := t.TempDir()
	reject, err := exec.LookPath("false")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(reject, filepath.Join(host, "pre-commit")); err != nil {
		t.Fatal(err)
	}

	global := filepath.Join(host, "gitconfig")
	gitRun(t, host, "config", "--file", global, "core.hooksPath", host)
	t.Setenv("GIT_CONFIG_GLOBAL", global)
	repository := newSmallCommittedRepository(t)
	want := gitHeadCommit(t, repository)

	t.Setenv("GIT_DIR", host)
	worktree := addWorktree(t, repository)
	if got := gitHeadCommit(t, worktree); got != want {
		t.Fatalf("linked worktree started at %q, want %q", got, want)
	}
}

package autoupdate

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"goodkind.io/go-makefile/selfupdate"
)

func TestSelectReleasesForBranchBuild(t *testing.T) {
	t.Parallel()
	releases := []githubRelease{
		{TagName: "202608122141-d2-abcdef1"},
		{TagName: "202608122028-d1-1234567"},
	}
	environment := environment{commit: "abcdef1234567890", refType: "branch"}

	selection, err := selectReleases(releases, environment)
	if err != nil {
		t.Fatalf("selectReleases() error = %v", err)
	}

	if selection.target.TagName != releases[0].TagName {
		t.Fatalf("target = %q, want %q", selection.target.TagName, releases[0].TagName)
	}

	if selection.previous.TagName != releases[1].TagName {
		t.Fatalf("previous = %q, want %q", selection.previous.TagName, releases[1].TagName)
	}
}

func TestSelectReleasesForManualRunUsesLatestRelease(t *testing.T) {
	t.Parallel()
	releases := []githubRelease{
		{
			TagName:     "202608122141-d2-abcdef1",
			PublishedAt: time.Date(2026, time.August, 12, 21, 41, 0, 0, time.UTC),
		},
		{
			TagName:     "202608122028-d1-1234567",
			PublishedAt: time.Date(2026, time.August, 12, 20, 28, 0, 0, time.UTC),
		},
	}
	environment := environment{
		commit:  "unreleased123456",
		refType: "branch",
		manual:  true,
	}

	selection, err := selectReleases(releases, environment)
	if err != nil {
		t.Fatalf("selectReleases() error = %v", err)
	}

	if selection.target.TagName != releases[0].TagName {
		t.Fatalf("target = %q, want %q", selection.target.TagName, releases[0].TagName)
	}

	if selection.previous.TagName != releases[1].TagName {
		t.Fatalf("previous = %q, want %q", selection.previous.TagName, releases[1].TagName)
	}
}

func TestLoadEnvironmentDetectsManualRun(t *testing.T) {
	t.Parallel()
	values := map[string]string{
		"GITHUB_REPOSITORY": "agoodkind/lm-semantic-search",
		"GITHUB_SHA":        "abcdef1234567890",
		"GITHUB_REF_TYPE":   "branch",
		"GITHUB_REF_NAME":   "main",
		"GITHUB_EVENT_NAME": "workflow_dispatch",
		"GH_TOKEN":          "token",
	}

	environment, err := loadEnvironment(func(name string) string { return values[name] })
	if err != nil {
		t.Fatalf("loadEnvironment() error = %v", err)
	}

	if !environment.manual {
		t.Fatal("manual = false, want true")
	}
}

func TestSelectReleasesSkipsDrafts(t *testing.T) {
	t.Parallel()
	releases := []githubRelease{
		{TagName: "draft", Draft: true},
		{TagName: "202608122141-d2-abcdef1"},
		{TagName: "202608122028-d1-1234567"},
	}
	environment := environment{commit: "abcdef1234567890", refType: "branch"}

	selection, err := selectReleases(releases, environment)
	if err != nil {
		t.Fatalf("selectReleases() error = %v", err)
	}

	if selection.previous.TagName != releases[2].TagName {
		t.Fatalf("previous = %q, want %q", selection.previous.TagName, releases[2].TagName)
	}
}

func TestSelectReleasesUsesPublishedOrder(t *testing.T) {
	t.Parallel()
	releases := []githubRelease{
		{
			TagName:     "202608122028-d1-1234567",
			PublishedAt: time.Date(2026, time.August, 12, 20, 28, 0, 0, time.UTC),
		},
		{
			TagName:     "202608122141-d2-abcdef1",
			PublishedAt: time.Date(2026, time.August, 12, 21, 41, 0, 0, time.UTC),
		},
	}
	environment := environment{commit: "abcdef1234567890", refType: "branch"}

	selection, err := selectReleases(releases, environment)
	if err != nil {
		t.Fatalf("selectReleases() error = %v", err)
	}

	if selection.previous.TagName != releases[0].TagName {
		t.Fatalf("previous = %q, want %q", selection.previous.TagName, releases[0].TagName)
	}
}

func TestStateReportsApplied(t *testing.T) {
	t.Parallel()
	const target = "202612280120-185-b5c62ef"
	statePath := filepath.Join(t.TempDir(), "update-state.json")

	for _, test := range []struct {
		result string
		tag    string
		want   bool
	}{
		{"applied", target, true},
		{"applied", "202612260516-184-1e52a84", false},
		{"applied", "", false},
		{"current", target, false},
	} {
		state := selfupdate.State{LastResult: test.result, AppliedTag: test.tag}
		if err := selfupdate.SaveState(statePath, state); err != nil {
			t.Fatal(err)
		}

		got, err := stateReportsApplied(statePath, target)
		if err != nil || got != test.want {
			t.Fatalf(
				"result %q, tag %q: got %t, %v, want %t",
				test.result,
				test.tag,
				got,
				err,
				test.want,
			)
		}
	}
}

func TestAutomaticUpdateAcrossReleasesWithoutScheduler(t *testing.T) {
	t.Parallel()

	releases := []githubRelease{
		{TagName: "202612300000-187-abcdef2"},
		{TagName: "202612290000-186-abcdef1"},
		{TagName: "202612280120-185-b5c62ef"},
		{TagName: "202612260516-184-1e52a84"},
		{TagName: "202612260505-183-7f06c79"},
		{TagName: "202612110625-182-2d8f10f"},
	}

	for _, env := range []environment{
		{refType: "branch", commit: "abcdef123456"},
		{refType: "tag", refName: releases[1].TagName},
		{manual: true},
	} {
		available := releases
		if env.manual {
			available = releases[1:]
		}

		selection, err := selectReleases(available, env)
		if err != nil || selection.target != releases[1] || selection.previous != releases[5] {
			t.Fatalf("expected automatic update from 182 to 186, got %+v, %v", selection, err)
		}
	}

	selection, err := selectReleases(releases, environment{manual: true})
	if err != nil || selection.previous != releases[1] || selection.target != releases[0] {
		t.Fatalf("expected the immediate predecessor after recovery, got %+v, %v", selection, err)
	}

	for _, invalid := range [][]githubRelease{
		releases[1:5],
		{releases[1], releases[2], releases[5]},
	} {
		if _, err := selectReleases(invalid, environment{manual: true}); err == nil {
			t.Fatal("accepted an incomplete release sequence")
		}
	}
}

func TestParseVersion(t *testing.T) {
	t.Parallel()
	output := "version: 202608122141-d2-9504f44 commit=9504f44 build_time=now\n"
	got, err := parseVersion(output)
	if err != nil {
		t.Fatalf("parseVersion() error = %v", err)
	}

	if got != "202608122141-d2-9504f44" {
		t.Fatalf("parseVersion() = %q", got)
	}
}

func TestRemoveTestRootRejectsTempDirectory(t *testing.T) {
	t.Parallel()
	if err := removeTestRoot(os.TempDir()); err == nil {
		t.Fatal("removeTestRoot() error = nil, want refusal")
	}
}

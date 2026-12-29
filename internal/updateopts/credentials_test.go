package updateopts

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"goodkind.io/go-makefile/selfupdate"
)

const (
	ghEnvToken     = "gh-env-test-token"
	githubEnvToken = "github-env-test-token"
	ghCLIToken     = "gh-cli-test-token"
	releaseFeed    = "<feed></feed>"
)

// releaseQueryRecorder answers every release feed request with an empty Atom
// feed and records the request path and Authorization header.
type releaseQueryRecorder struct {
	mutex          sync.Mutex
	paths          []string
	authorizations []string
}

func (recorder *releaseQueryRecorder) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	recorder.mutex.Lock()
	recorder.paths = append(recorder.paths, request.URL.Path)
	recorder.authorizations = append(recorder.authorizations, request.Header.Get("Authorization"))
	recorder.mutex.Unlock()
	writer.Header().Set("Content-Type", "application/atom+xml")
	_, _ = writer.Write([]byte(releaseFeed))
}

// writeGitHubCLI writes a gh executable that prints token for `gh auth token`
// into a new directory and returns that directory.
func writeGitHubCLI(t *testing.T, token string) string {
	t.Helper()
	directory := t.TempDir()
	script := "#!/bin/sh\nif [ \"$1 $2\" = \"auth token\" ]; then printf '%s\\n' '" + token + "'; exit 0; fi\nexit 1\n"
	if err := os.WriteFile(filepath.Join(directory, "gh"), []byte(script), 0o755); err != nil {
		t.Fatalf("write gh: %v", err)
	}

	return directory
}

// updatePaths are the two update operations that query the release feed: the
// check that the CLI `update check` command runs, and ApplyAll, which the CLI
// `update apply` command and the daemon scheduler run.
var updatePaths = []struct {
	name string
	run  func(t *testing.T, overrides Overrides)
}{
	{
		name: "check",
		run: func(t *testing.T, overrides Overrides) {
			t.Helper()
			option, err := NetworkCheckOptions(context.Background(), overrides)
			if err != nil {
				t.Fatalf("NetworkCheckOptions: %v", err)
			}

			_, _ = selfupdate.Check(context.Background(), option)
		},
	},
	{
		name: "apply",
		run: func(t *testing.T, overrides Overrides) {
			t.Helper()
			_, _ = ApplyAll(context.Background(), overrides)
		},
	},
}

// TestUpdateQueriesWebFeedWithoutGitHubToken runs the update check and
// ApplyAll against a local web release server. Both paths must request
// releases.atom via WebBaseURLEnv without an Authorization header.
func TestUpdateQueriesWebFeedWithoutGitHubToken(t *testing.T) {
	cases := []struct {
		name        string
		ghToken     string
		githubToken string
		ghCLIToken  string
	}{
		{
			name:        "GH_TOKEN and GITHUB_TOKEN and gh set",
			ghToken:     ghEnvToken,
			githubToken: githubEnvToken,
			ghCLIToken:  ghCLIToken,
		},
		{
			name:        "GITHUB_TOKEN and gh set",
			ghToken:     "",
			githubToken: githubEnvToken,
			ghCLIToken:  ghCLIToken,
		},
		{
			name:        "only gh auth token set",
			ghToken:     "",
			githubToken: "",
			ghCLIToken:  ghCLIToken,
		},
		{
			name:        "no credentials set",
			ghToken:     "",
			githubToken: "",
			ghCLIToken:  "",
		},
	}

	wantPath := "/" + repository + "/releases.atom"

	for _, path := range updatePaths {
		for _, testCase := range cases {
			t.Run(
				path.name+"/"+testCase.name,
				func(t *testing.T) {
					recorder := &releaseQueryRecorder{
						mutex:          sync.Mutex{},
						paths:          nil,
						authorizations: nil,
					}
					server := httptest.NewServer(recorder)
					t.Cleanup(server.Close)
					t.Setenv(updateWebBaseURLEnv, server.URL)
					t.Setenv("GH_TOKEN", testCase.ghToken)
					t.Setenv("GITHUB_TOKEN", testCase.githubToken)
					pathDirectory := t.TempDir()
					if testCase.ghCLIToken != "" {
						pathDirectory = writeGitHubCLI(t, testCase.ghCLIToken)
					}

					t.Setenv("PATH", pathDirectory)

					path.run(
						t,
						Overrides{
							Client:     nil,
							InstallDir: t.TempDir(),
							StateRoot:  t.TempDir(),
							CacheDir:   t.TempDir(),
							DryRun:     false,
							Log:        nil,
						},
					)

					recorder.mutex.Lock()
					defer recorder.mutex.Unlock()
					if len(recorder.authorizations) == 0 {
						t.Fatalf("update %s did not send a release feed request", path.name)
					}

					for _, requestPath := range recorder.paths {
						if requestPath != wantPath {
							t.Fatalf("path = %q, want %q", requestPath, wantPath)
						}
					}

					for _, authorization := range recorder.authorizations {
						if authorization != "" {
							t.Fatalf("Authorization = %q, want empty header", authorization)
						}
					}
				},
			)
		}
	}
}

package releasecheck

import (
	"archive/tar"
	"compress/gzip"
	"debug/buildinfo"
	"errors"
	"os"
	"path/filepath"
	"runtime/debug"
	"testing"
)

func TestRequireSchedulerBuildTag(t *testing.T) {
	t.Parallel()

	for _, test := range []struct {
		name string
		tags string
		want error
	}{
		{"exact", "lmsrelease", nil},
		{"multiple", "other,lmsrelease,more", nil},
		{"missing", "", errMissingTag},
		{"similar", "lmsrelease_test,notlmsrelease", errMissingTag},
	} {
		info := &buildinfo.BuildInfo{
			Path: daemonPath,
			Settings: []debug.BuildSetting{
				{Key: "GOOS", Value: "linux"},
				{Key: "GOARCH", Value: "amd64"},
			},
		}
		if test.tags != "" {
			info.Settings = append(
				info.Settings,
				debug.BuildSetting{Key: "-tags", Value: test.tags},
			)
		}

		if err := verifyBuild(info, "linux/amd64"); !errors.Is(err, test.want) {
			t.Errorf("%s: got %v, want %v", test.name, err, test.want)
		}
	}
}

func TestRejectMissingAndUnreadableArtifacts(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	for _, name := range []string{binaries, archives} {
		args := []string{name, dir, "linux/amd64"}
		if err := Verify(args); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s: expected missing artifact, got %v", name, err)
		}

		base := filepath.Join(dir, "lm-semantic-search-daemon_linux_amd64")
		path := base + ".tar.gz"
		if name == binaries {
			if err := os.Mkdir(base, 0o700); err != nil {
				t.Fatal(err)
			}

			path = filepath.Join(base, daemonName)
		}

		if err := os.WriteFile(path, []byte("not an executable"), 0o600); err != nil {
			t.Fatal(err)
		}

		if err := Verify(args); err == nil {
			t.Fatalf("%s accepted invalid build metadata", name)
		}
	}
}

func TestArchiveRequiresDaemonBuildInformation(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "lm-semantic-search-daemon_linux_amd64.tar.gz")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}

	compressed := gzip.NewWriter(file)
	archive := tar.NewWriter(compressed)

	for _, name := range []string{"README.md", daemonName} {
		header := &tar.Header{Name: name, Typeflag: tar.TypeReg}
		if err := archive.WriteHeader(header); err != nil {
			t.Fatal(err)
		}
	}

	err = errors.Join(archive.Close(), compressed.Close(), file.Close())
	if err != nil {
		t.Fatal(err)
	}

	err = Verify([]string{archives, dir, "linux/amd64"})
	if err == nil || errors.Is(err, errMember) {
		t.Fatalf("expected the build metadata check to reject an empty daemon, got %v", err)
	}
}

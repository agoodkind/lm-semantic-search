package updateopts_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"goodkind.io/lm-semantic-search/internal/updateopts"
)

func TestInstallGuardsCheckEveryBinary(t *testing.T) {
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}

	project := t.TempDir()
	stop, err := exec.LookPath("false")
	if err != nil {
		t.Fatal(err)
	}

	if err := os.Symlink(stop, filepath.Join(project, "curl")); err != nil {
		t.Fatal(err)
	}

	t.Setenv("PATH", project+string(os.PathListSeparator)+os.Getenv("PATH"))
	// The Makefile reads the CBM submodule revision from the repository index.
	t.Setenv("GIT_DIR", filepath.Join(root, ".git"))

	for _, path := range []string{"Makefile", "install.sh"} {
		copyGuardFixture(t, filepath.Join(root, path), filepath.Join(project, path))
	}

	copyGuardFixture(t, "testdata/bootstrap.mk", filepath.Join(project, "bootstrap.mk"))
	t.Setenv("SWITCH_TO_DEVELOPMENT", "1")

	binaries := []string{
		"lm-semantic-search",
		"lm-semantic-search-mcp",
		"lm-semantic-search-daemon",
	}
	for _, binary := range binaries {
		t.Run(
			binary,
			func(t *testing.T) {
				dir := filepath.Join(t.TempDir(), "test bin")
				if err := os.Mkdir(dir, 0o700); err != nil {
					t.Fatal(err)
				}

				path := filepath.Join(dir, binary)
				copyGuardFixture(t, "testdata/installed.sh", path)
				t.Setenv("TEST_VERSION", "202608122028-d1-ec6489d")
				if err := updateopts.CheckReleaseInstall(t.Context(), dir); err != nil {
					t.Fatal(err)
				}

				makeTarget := "INSTALL_DIR=" + dir
				release := []string{"./install.sh", "--bin-dir", dir}
				checkStoppedAt(t, project, "lms update apply", "make", "deploy", makeTarget)
				checkStoppedAt(t, project, "lms update apply", "make", "install", makeTarget)
				checkStoppedAt(t, project, "could not install", "bash", release...)
				checkStoppedAt(
					t,
					project,
					"Test bootstrap",
					"make",
					"install",
					makeTarget,
					"SWITCH_TO_DEVELOPMENT=1",
				)

				t.Setenv("TEST_VERSION", "dev-202608122028-d1-ec6489d")
				err := updateopts.CheckReleaseInstall(t.Context(), dir)
				if err == nil || !strings.Contains(err.Error(), "--switch-to-release") {
					t.Fatalf("expected switch refusal for %s, got %v", binary, err)
				}

				checkStoppedAt(t, project, "Test bootstrap", "make", "deploy", makeTarget)
				checkStoppedAt(t, project, "--switch-to-release", "bash", release...)
				release = append(release, "--switch-to-release")
				checkStoppedAt(t, project, "could not install", "bash", release...)

				var overrides updateopts.Overrides
				overrides.InstallDir = dir
				overrides.StateRoot = t.TempDir()
				result, err := updateopts.ApplyAll(t.Context(), overrides)
				if result.Applied || err == nil || !strings.Contains(
					err.Error(),
					"--switch-to-release",
				) {
					t.Fatalf(
						"update should protect %s, got applied=%v, %v",
						binary,
						result.Applied,
						err,
					)
				}

				t.Setenv("TEST_VERSION", "unrecognized")
				checkStoppedAt(t, project, "Refusing", "bash", "./install.sh", "--bin-dir", dir)
				checkStoppedAt(t, project, "Refusing", "make", "deploy", makeTarget)
			},
		)
	}
}

func copyGuardFixture(t *testing.T, source, dest string) {
	t.Helper()

	data, err := os.ReadFile(source)
	if err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(dest, data, 0o700); err != nil {
		t.Fatal(err)
	}
}

// The test bootstrap and downloader stop before any build or network request.
func checkStoppedAt(t *testing.T, project, want, program string, args ...string) {
	t.Helper()

	command := exec.CommandContext(t.Context(), program, args...)
	command.Dir = project
	output, err := command.CombinedOutput()
	if err == nil || !strings.Contains(string(output), want) {
		t.Fatalf("%s should stop at %q, got %v: %s", program, want, err, output)
	}
}

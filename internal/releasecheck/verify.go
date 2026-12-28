// Package releasecheck inspects daemon binaries without executing them.
package releasecheck

import (
	"debug/buildinfo"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	daemonName   = "lm-semantic-search-daemon"
	daemonPath   = "goodkind.io/lm-semantic-search/cmd/" + daemonName
	releaseTag   = "lmsrelease"
	archives     = "archives"
	binaries     = "binaries"
	minArguments = 3
)

var (
	errUsage = errors.New(
		"expected binaries or archives, a directory and at least one platform",
	)
	errPlatform   = errors.New("unexpected daemon platform")
	errCommand    = errors.New("expected the LMS daemon")
	errMissingTag = errors.New("daemon lacks the lmsrelease build tag")
)

// Run verifies the daemon artifacts requested on the command line.
//
// It returns exit code 1 if any platform fails verification.
//
// Example exit code after a successful check:
//
//	0
func Run() int {
	if err := Verify(os.Args[1:]); err != nil {
		slog.Error("release verification failed", "err", err)

		return 1
	}

	return 0
}

// Verify checks every requested platform before packaging or publication.
//
// The first argument selects compiled binaries or final archives.
// The other arguments specify the distribution directory and platforms.
//
// Example arguments:
//
//	archives dist darwin/arm64 linux/amd64 linux/arm64
func Verify(args []string) error {
	if len(args) < minArguments || (args[0] != archives && args[0] != binaries) || args[1] == "" {
		return errUsage
	}

	for _, platform := range args[2:] {
		osName, arch, ok := strings.Cut(platform, "/")
		if !ok || osName == "" || arch == "" || strings.Contains(arch, "/") {
			return errUsage
		}

		base := daemonName + "_" + osName + "_" + arch
		path := filepath.Join(args[1], base, daemonName)
		var err error
		if args[0] == archives {
			name := base + ".tar.gz"
			path = filepath.Join(args[1], name)
			err = verifyArchive(args[1], name, platform)
		} else {
			err = VerifyDaemon(path, platform)
		}

		if err != nil {
			slog.Error("verify daemon artifact", "path", path, "err", err)

			return fmt.Errorf("verify %s: %w", path, err)
		}
	}

	slog.Info("verified daemon build tag", "platforms", args[2:], "tag", releaseTag)

	return nil
}

// VerifyDaemon checks an executable for the release build tag.
//
// It also checks the Go command path and target platform.
//
// Example error for an untagged daemon:
//
//	daemon lacks the lmsrelease build tag
func VerifyDaemon(path, platform string) error {
	info, err := buildinfo.ReadFile(path)
	if err != nil {
		slog.Error("read daemon build information", "path", path, "err", err)

		return fmt.Errorf("read daemon build information: %w", err)
	}

	return verifyBuild(info, platform)
}

func verifyBuild(info *buildinfo.BuildInfo, platform string) error {
	if info.Path != daemonPath {
		return errCommand
	}

	settings := make(map[string]string, len(info.Settings))
	for _, setting := range info.Settings {
		settings[setting.Key] = setting.Value
	}

	if settings["GOOS"]+"/"+settings["GOARCH"] != platform {
		return errPlatform
	}

	if !slices.Contains(strings.Split(settings["-tags"], ","), releaseTag) {
		return errMissingTag
	}

	return nil
}

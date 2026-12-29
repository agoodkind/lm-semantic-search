package updateopts

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

var errSwitchRequired = errors.New(
	"run ./install.sh --switch-to-release to replace a development or unknown build",
)

// CheckReleaseInstall checks every destination before a release install.
//
// A partial installation can contain a development daemon beside a release CLI.
//
// Example error:
//
//	run ./install.sh --switch-to-release to replace a development or unknown build
func CheckReleaseInstall(ctx context.Context, directory string) error {
	root, err := filepath.Abs(directory)
	if err != nil {
		return fmt.Errorf("resolve install directory: %w", err)
	}

	for _, name := range binaryApplyOrder {
		path := filepath.Join(root, name)
		if _, err := os.Lstat(path); errors.Is(err, os.ErrNotExist) {
			continue
		} else if err != nil {
			return fmt.Errorf("inspect %s: %w", path, err)
		}

		output, err := exec.CommandContext(ctx, path, "version").Output()
		if err != nil {
			slog.WarnContext(ctx, "reading installed build version", "path", path, "err", err)

			return fmt.Errorf("check %s: %w: %w", path, err, errSwitchRequired)
		}

		fields := strings.Fields(string(output))
		if len(fields) < 2 || fields[0] != "version:" || isLocalBuild(fields[1], false) {
			return fmt.Errorf("%s: %w", path, errSwitchRequired)
		}
	}

	return nil
}

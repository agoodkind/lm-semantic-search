// Package updateopts adapts lm-semantic-search release state to selfupdate.
package updateopts

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"goodkind.io/gklog/version"
	"goodkind.io/go-makefile/selfupdate"
	"goodkind.io/lm-semantic-search/internal/config"
)

const (
	repository   = "agoodkind/lm-semantic-search"
	daemonBinary = "lm-semantic-search-daemon"
	cliBinary    = "lm-semantic-search"
	mcpBinary    = "lm-semantic-search-mcp"

	updateStateFileName = "update-state.json"
	updateCacheDirName  = "update-cache"
	updateAPIBaseURLEnv = "LM_SEMANTIC_SEARCH_UPDATE_API_BASE_URL"
)

var binaryApplyOrder = []string{cliBinary, mcpBinary, daemonBinary}

// Overrides carries operation-specific update settings.
type Overrides struct {
	Client     *http.Client
	InstallDir string
	StateRoot  string
	CacheDir   string
	DryRun     bool
	Log        *slog.Logger
}

// BinaryApplyResult records the result for one binary in an apply-all run.
type BinaryApplyResult struct {
	Binary string
	Result selfupdate.ApplyResult
}

// ApplyAllResult records a multi-binary self-update run.
type ApplyAllResult struct {
	Results            []BinaryApplyResult
	UpdateAvailable    bool
	Applied            bool
	DryRun             bool
	LaunchCheckSkipped bool
}

// Options builds selfupdate options for every release binary in apply order.
func Options(overrides Overrides) ([]selfupdate.Options, error) {
	installDir := strings.TrimSpace(overrides.InstallDir)
	if installDir == "" {
		executablePath, err := os.Executable()
		if err != nil {
			slog.Warn("resolve executable path failed", "err", err)
			return nil, fmt.Errorf("resolve executable path: %w", err)
		}

		installDir = filepath.Dir(executablePath)
	}

	return OptionsForInstallDir(installDir, overrides)
}

// OptionsForInstallDir builds options for every release binary under installDir.
func OptionsForInstallDir(installDir string, overrides Overrides) ([]selfupdate.Options, error) {
	installDir = strings.TrimSpace(installDir)
	if installDir == "" {
		return nil, fmt.Errorf("install dir is required")
	}

	stateRoot, err := resolveStateRoot(overrides)
	if err != nil {
		return nil, err
	}

	statePath := filepath.Join(stateRoot, updateStateFileName)
	cacheDir := overrides.CacheDir
	if strings.TrimSpace(cacheDir) == "" {
		cacheDir = filepath.Join(stateRoot, updateCacheDirName)
	}

	options := make([]selfupdate.Options, 0, len(binaryApplyOrder))
	for _, binary := range binaryApplyOrder {
		options = append(
			options,
			selfupdate.Options{
				Config:         configForBinary(binary),
				Client:         overrides.Client,
				InstallPath:    filepath.Join(installDir, binary),
				CacheDir:       cacheDir,
				StatePath:      statePath,
				DryRun:         overrides.DryRun,
				Log:            overrides.Log,
				RequiredAssets: nil,
			},
		)
	}

	return options, nil
}

// CheckOptions returns the daemon-binary options used for check/status surfaces.
func CheckOptions(overrides Overrides) (selfupdate.Options, error) {
	options, err := Options(overrides)
	if err != nil {
		return selfupdate.Options{}, err
	}

	for _, option := range options {
		if option.Config.Binary == daemonBinary {
			return option, nil
		}
	}

	return selfupdate.Options{}, fmt.Errorf("daemon update options unavailable")
}

// NetworkCheckOptions returns CheckOptions with the resolved GitHub token set,
// for a check that queries the release API.
func NetworkCheckOptions(ctx context.Context, overrides Overrides) (selfupdate.Options, error) {
	option, err := CheckOptions(overrides)
	if err != nil {
		return selfupdate.Options{}, err
	}

	option.Config.AuthToken = resolveGitHubToken(ctx, overrides.Log)

	return option, nil
}

// NetworkOptionsForInstallDir returns OptionsForInstallDir with the resolved
// GitHub token set on every binary, for an install that queries the release
// API.
func NetworkOptionsForInstallDir(
	ctx context.Context,
	installDir string,
	overrides Overrides,
) ([]selfupdate.Options, error) {
	options, err := OptionsForInstallDir(installDir, overrides)
	if err != nil {
		return nil, err
	}

	authToken := resolveGitHubToken(ctx, overrides.Log)

	for index := range options {
		options[index].Config.AuthToken = authToken
	}

	return options, nil
}

// StatePath returns the shared update state path.
func StatePath(overrides Overrides) (string, error) {
	stateRoot, err := resolveStateRoot(overrides)
	if err != nil {
		return "", err
	}

	return filepath.Join(stateRoot, updateStateFileName), nil
}

// ApplyAll updates the CLI, MCP adapter, and daemon together.
//
// A development build in any slot blocks replacement. The updater validates
// every candidate before replacing any binary.
//
// Example result after a successful update:
//
//	ApplyAllResult{UpdateAvailable: true, Applied: true}
func ApplyAll(ctx context.Context, overrides Overrides) (ApplyAllResult, error) {
	options, err := Options(overrides)
	if err != nil {
		return ApplyAllResult{}, err
	}

	// A release daemon can share a directory with a development client.
	if !overrides.DryRun {
		if err := CheckReleaseInstall(ctx, filepath.Dir(options[0].InstallPath)); err != nil {
			return ApplyAllResult{}, err
		}
	}

	authToken := resolveGitHubToken(ctx, overrides.Log)

	for index := range options {
		options[index].Config.AuthToken = authToken
	}

	result := ApplyAllResult{
		Results:            make([]BinaryApplyResult, 0, len(options)),
		UpdateAvailable:    false,
		Applied:            false,
		DryRun:             overrides.DryRun,
		LaunchCheckSkipped: false,
	}

	applyResults, applyErr := selfupdate.ApplyAll(ctx, options)
	for index, applyResult := range applyResults {
		result.Results = append(
			result.Results,
			BinaryApplyResult{
				Binary: options[index].Config.Binary,
				Result: applyResult,
			},
		)
		result.UpdateAvailable = result.UpdateAvailable || applyResult.UpdateAvailable
		result.Applied = result.Applied || applyResult.Applied
		result.DryRun = result.DryRun || applyResult.DryRun
		result.LaunchCheckSkipped = result.LaunchCheckSkipped || applyResult.LaunchCheckSkipped
	}

	if applyErr != nil {
		log := overrides.Log
		if log == nil {
			log = slog.Default()
		}

		log.WarnContext(ctx, "apply binary updates failed", "err", applyErr)

		return result, fmt.Errorf("apply release binaries: %w", applyErr)
	}

	return result, nil
}

func configForBinary(binary string) selfupdate.Config {
	return selfupdate.Config{
		Repo:              repository,
		Binary:            binary,
		CurrentVersion:    version.Version,
		CurrentCommit:     version.Commit,
		CurrentBuildHash:  version.BuildHash(),
		CurrentDirty:      isLocalBuild(version.Version, version.Dirty == "true"),
		AllowPrerelease:   nil,
		Interval:          24 * time.Hour,
		SignerWorkflowURI: "",
		APIBaseURL:        "",
		APIBaseURLEnv:     updateAPIBaseURLEnv,
		AuthToken:         "",
		ValidateArgs:      []string{"version"},
		ValidateMatch:     "version:",
		ValidateEnv:       nil,
		MaxDownloadBytes:  0,
		MaxBinaryBytes:    0,
	}
}

func resolveStateRoot(overrides Overrides) (string, error) {
	if strings.TrimSpace(overrides.StateRoot) != "" {
		return overrides.StateRoot, nil
	}

	cfg, err := config.Default()
	if err != nil {
		slog.Warn("load default config for update state failed", "err", err)
		return "", fmt.Errorf("load default config: %w", err)
	}

	return cfg.StateRoot, nil
}

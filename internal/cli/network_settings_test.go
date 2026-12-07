package cli

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/networkcost"
)

func isolatedProfileConfigPath(t *testing.T) string {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CONTEXTD_STATE_ROOT", t.TempDir())
	t.Setenv("CLAUDE_CONTEXT_PROFILE", "")
	t.Setenv("CLAUDE_CONTEXT_MODEL_DOWNLOAD_NETWORK_POLICY", "")
	t.Setenv("CLAUDE_CONTEXT_MODEL_DOWNLOAD_NETWORK_OVERRIDE", "")
	configRoot := t.TempDir()
	t.Setenv("CLAUDE_CONTEXTD_CONFIG_ROOT", configRoot)

	return filepath.Join(configRoot, "config.json")
}

func runProfileCLI(arguments ...string) (string, error) {
	root, stdout, stderr := testRoot()
	root.SetArgs(append([]string{"profile"}, arguments...))
	err := root.Execute()

	return stdout.String() + stderr.String(), err
}

func TestProfilePersistsModelDownloadNetworkPolicyAndOverride(t *testing.T) {
	configPath := isolatedProfileConfigPath(t)

	output, err := runProfileCLI(
		"offline",
		"--model-download-network-policy",
		"defer",
		"--model-download-network-override",
	)
	if err != nil {
		t.Fatalf("profile returned error: %v\n%s", err, output)
	}

	settings, err := config.ReadModelDownloadNetworkSettings(configPath)
	if err != nil {
		t.Fatalf("ReadModelDownloadNetworkSettings returned error: %v", err)
	}

	if settings.Policy != networkcost.PreferenceDefer {
		t.Errorf("persisted policy = %q, want %q", settings.Policy, networkcost.PreferenceDefer)
	}

	if !settings.Override {
		t.Error("persisted override = false, want true")
	}

	output, err = runProfileCLI("offline", "--model-download-network-override=false")
	if err != nil {
		t.Fatalf("profile returned error: %v\n%s", err, output)
	}

	settings, err = config.ReadModelDownloadNetworkSettings(configPath)
	if err != nil {
		t.Fatalf("ReadModelDownloadNetworkSettings returned error: %v", err)
	}

	if settings.Override {
		t.Error("persisted override = true after --model-download-network-override=false")
	}

	if settings.Policy != networkcost.PreferenceDefer {
		t.Errorf(
			"policy = %q after a command without the policy flag, want %q",
			settings.Policy,
			networkcost.PreferenceDefer,
		)
	}
}

func TestProfileRejectsUnknownModelDownloadNetworkPolicy(t *testing.T) {
	configPath := isolatedProfileConfigPath(t)

	output, err := runProfileCLI("offline", "--model-download-network-policy", "block")
	wantError := `--model-download-network-policy: unknown model download network policy "block": ` +
		`use "allow", "warn", or "defer"`
	if err == nil || err.Error() != wantError {
		t.Fatalf(
			"profile with the policy value block returned %v, want %q\n%s",
			err,
			wantError,
			output,
		)
	}

	if _, statErr := os.Stat(configPath); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("config file exists after the rejected policy: stat error = %v", statErr)
	}
}

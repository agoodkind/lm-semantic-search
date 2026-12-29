package daemonapp

import (
	"bytes"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"goodkind.io/lm-semantic-search/activity"
	"goodkind.io/lm-semantic-search/internal/config"
)

func TestDaemonActivityMirrorsOriginalDiagnosticOnce(t *testing.T) {
	root := t.TempDir()
	logPath := filepath.Join(root, "service.log")
	original := slog.Default()
	t.Cleanup(func() { slog.SetDefault(original) })
	installConcernRouter(
		root,
		filepath.Join(root, "logs"),
		logPath,
		rotationConfig(config.Config{}),
	)

	slog.InfoContext(t.Context(), "daemon.maintenance.skipped", "activity", "sync-interval")
	combined, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}

	records, _, err := activity.Read(root, time.Now(), 0, "", 10)
	if err != nil {
		t.Fatal(err)
	}

	if len(records) != 1 || records[0] != strings.TrimSuffix(string(combined), "\n") {
		t.Fatalf("activity did not preserve the emitted skip record: %v", records)
	}
}

func TestActivityRedactsSensitiveDiagnosticFields(t *testing.T) {
	root := t.TempDir()
	logger := slog.New(activityHandler(root, slog.DiscardHandler))
	logger.With("Authorization", "private-value").Info(
		"search",
		"query",
		"private-text",
		"count",
		4,
	)

	records, _, err := activity.Read(root, time.Now(), 0, "", 10)
	if err != nil {
		t.Fatal(err)
	}

	if len(records) != 1 || strings.Contains(records[0], "private-") ||
		!strings.Contains(records[0], `"count":4`) {
		t.Fatal("activity must preserve the count and redact sensitive values")
	}
}

func TestActivityWriteFailureUsesServiceLog(t *testing.T) {
	var log bytes.Buffer
	handler := activityHandler("", slog.NewJSONHandler(&log, nil))
	slog.New(handler).Info("search")

	if !strings.Contains(log.String(), "append daemon activity failed") {
		t.Fatalf("service log omitted the activity failure: %s", log.String())
	}
}

package daemonapp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"time"

	"goodkind.io/lm-semantic-search/activity"
)

type diagnosticWriter struct {
	root     string
	failures *slog.Logger
}

// activityHandler receives each correlated daemon record once, before
// concern routing. Report write failures directly to the service log to
// avoid calling the activity writer recursively.
func activityHandler(root string, combined slog.Handler) slog.Handler {
	writer := diagnosticWriter{root: root, failures: slog.New(combined)}

	return slog.NewJSONHandler(
		writer,
		&slog.HandlerOptions{
			Level:       slog.LevelInfo,
			ReplaceAttr: redactDiagnostic,
		},
	)
}

func redactDiagnostic(_ []string, attr slog.Attr) slog.Attr {
	private := []string{
		"authorization",
		"proxy-authorization",
		"cookie",
		"set-cookie",
		"password",
		"api_key",
		"apikey",
		"x-api-key",
		"token",
		"access_token",
		"refresh_token",
		"secret",
		"client_secret",
		"query",
		"prompt",
		"body",
		"request_body",
		"response_body",
	}
	if slices.Contains(private, strings.ToLower(attr.Key)) {
		return slog.String(attr.Key, "[redacted]")
	}

	return attr
}

// Write stores one complete diagnostic record.
//
// The timestamp selects the hourly history file.
//
// Example input:
//
//	{"time":"2026-12-27T08:00:00Z","msg":"daemon.maintenance.skipped"}
func (writer diagnosticWriter) Write(record []byte) (int, error) {
	var header struct {
		Time time.Time `json:"time"`
	}
	if err := json.Unmarshal(record, &header); err != nil {
		writer.failures.Error("decode daemon activity timestamp failed", "err", err)

		return 0, fmt.Errorf("decode daemon activity timestamp: %w", err)
	}

	raw := bytes.TrimSuffix(record, []byte("\n"))
	if err := activity.Append(writer.root, header.Time, raw); err != nil {
		writer.failures.Error("append daemon activity failed", "err", err)

		return 0, fmt.Errorf("append daemon activity: %w", err)
	}

	return len(record), nil
}

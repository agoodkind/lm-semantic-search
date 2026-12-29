package status

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"time"

	"goodkind.io/lm-semantic-search/activity"
)

const pageSize = 128

// PageSource reads one page of raw events. An empty next cursor ends the list.
type PageSource func(cursor string) (records []string, next string, err error)

// History reads retained events from a daemon state directory.
//
// Each reader uses one observation time across pages. A zero duration
// selects the entire retention period.
//
// Example of a page with one event:
//
//	{"event":"job_running"}
func History(root string, now time.Time, since time.Duration) PageSource {
	return func(cursor string) ([]string, string, error) {
		return activity.Read(root, now, since, cursor, pageSize)
	}
}

var errInvalidReport = errors.New("expected a JSON object for status")

// WriteReport writes a status snapshot and streams its original events.
//
// A JSON report adds an events array. Text reports append one record
// per line. A nil source leaves the report unchanged.
//
// Example JSON output:
//
//	{"metrics":[],"events":[{"event":"job_running"}]}
func WriteReport(out io.Writer, report []byte, jsonMode bool, source PageSource) error {
	body := bytes.TrimSuffix(report, []byte("\n"))
	if jsonMode && source != nil {
		return streamJSON(out, body, source)
	}

	if _, err := fmt.Fprintf(out, "%s\n", body); err != nil {
		slog.Error("write status fields failed", "err", err)

		return fmt.Errorf("write status fields: %w", err)
	}

	return streamEvents(out, source, false)
}

func streamEvents(out io.Writer, source PageSource, jsonMode bool) error {
	if source == nil {
		return nil
	}

	cursor := ""
	separator := ""

	for {
		rows, next, err := source(cursor)
		if err != nil {
			slog.Error("read status events failed", "err", err)

			return fmt.Errorf("read status events: %w", err)
		}

		for _, row := range rows {
			if jsonMode {
				_, err = io.WriteString(out, separator+row)
				separator = ","
			} else {
				_, err = fmt.Fprintln(out, row)
			}

			if err != nil {
				slog.Error("write status event failed", "err", err)

				return fmt.Errorf("write status event: %w", err)
			}
		}

		if next == "" {
			return nil
		}

		cursor = next
	}
}

func streamJSON(out io.Writer, body []byte, source PageSource) error {
	if !json.Valid(body) || body[0] != '{' || body[len(body)-1] != '}' {
		return errInvalidReport
	}

	prefix := body[:len(body)-1]
	if _, err := out.Write(prefix); err != nil {
		slog.Error("write status fields failed", "err", err)

		return fmt.Errorf("write status fields: %w", err)
	}

	separator := ","
	if len(bytes.TrimSpace(prefix[1:])) == 0 {
		separator = ""
	}

	if _, err := io.WriteString(out, separator+`"events":[`); err != nil {
		slog.Error("write events key failed", "err", err)

		return fmt.Errorf("write events key: %w", err)
	}

	if err := streamEvents(out, source, true); err != nil {
		return err
	}

	if _, err := io.WriteString(out, "]}\n"); err != nil {
		slog.Error("finish status object failed", "err", err)

		return fmt.Errorf("finish status object: %w", err)
	}

	return nil
}

package status

import (
	"bytes"
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"
)

func TestNameScrollKeepsValuesVisible(t *testing.T) {
	t.Parallel()
	name := "semantic_backends.local.semantic_sync.last_upsert.vectors_embedded_rate"
	path := strings.Repeat("/資料/abc", 18) + "/end"
	snapshot := Snapshot{
		Title: "status",
		Counters: []Field{
			testField("daemon", "short", "", Int(1)),
			testField("daemon", name, "", Int(2)),
			testField("daemon", "path", "", Text(path)),
		},
		Activity: [][]Field{{testField("", "job_id", "", Text(path))}},
	}
	model := newStatusModel(unusedSource, time.Second, time.Now, snapshot)
	model.width, model.height = 48, 24
	first := ansi.Strip(model.View().Content)
	if !strings.Contains(first, "...  2") || !strings.Contains(first, "short") {
		t.Fatal(first)
	}

	current := tea.Model(model)

	for range 30 {
		current, _ = current.Update(tea.KeyPressMsg{Code: tea.KeyRight})

		lines := strings.Split(ansi.Strip(current.View().Content), "\n")
		for _, line := range lines {
			if ansi.StringWidth(line) > 48 {
				t.Fatalf("line exceeds 48 columns: %q", line)
			}
		}

		if !strings.HasSuffix(lines[2], "1") || !strings.HasSuffix(lines[3], "2") ||
			!strings.HasPrefix(lines[2], "short") {
			t.Fatal(lines)
		}
	}

	last := ansi.Strip(current.View().Content)
	if !strings.Contains(last, "embedded_rate  2") || strings.Count(last, "/end") != 2 {
		t.Fatal(last)
	}

	current, _ = current.Update(tea.KeyPressMsg{Code: tea.KeyHome})
	if ansi.Strip(current.View().Content) != first {
		t.Fatal("Home did not restore the first column")
	}

	if !strings.Contains(Dump(snapshot), name+" 2") {
		t.Fatal("text output lost the metric name")
	}
}

func TestHistoryReadsOlderRecordsOnScroll(t *testing.T) {
	t.Parallel()
	const first = `{"event":"job_progress"}`
	const last = `{"event":"job_completed"}`
	var reads int
	snapshot := vectorSnapshot("test", 9)
	snapshot.History = func(cursor string) ([]string, string, error) {
		reads++
		if cursor == "" {
			return []string{first, first, first, first, first, first}, "older", nil
		}

		return []string{last}, "", nil
	}
	model := newStatusModel(unusedSource, time.Second, time.Now, snapshot)
	model.height, model.width = 7, 80
	current := tea.Model(model)

	for range 20 {
		next, cmd := current.Update(tea.KeyPressMsg{Code: tea.KeyDown})
		current = next
		if cmd != nil {
			current, _ = current.Update(cmd())
		}
	}

	if !strings.Contains(current.View().Content, last) || reads != 2 {
		t.Fatalf("reads=%d, frame=%s", reads, current.View().Content)
	}

	var encoded bytes.Buffer
	if err := WriteJSON(&encoded, snapshot); err != nil {
		t.Fatal(err)
	}

	if strings.Count(encoded.String(), first) != 6 || !strings.Contains(encoded.String(), last) {
		t.Fatal(encoded.String())
	}
}

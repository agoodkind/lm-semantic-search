package indexmetrics

import (
	"context"
	"testing"
	"time"
)

func TestCommittedWork(t *testing.T) {
	before := totals()
	started := time.Now()
	Write("local", started, 5, 2, 3, 1, nil)
	Write("local", started, 5, 2, 3, 1, context.Canceled)
	Search("local", started, 4, nil)
	Search("local", started, 4, context.Canceled)
	after := totals()

	for name, want := range map[string]int64{
		"local.write.rows_total":           5,
		"local.embedded.vectors_total":     2,
		"local.reused.vectors_total":       3,
		"local.skipped.inputs_total":       1,
		"local.write_failed.errors_total":  1,
		"local.search_failed.errors_total": 1,
		"search.results.hits_total":        4,
		"search.backend.queries_total":     2,
	} {
		key := "indexing." + name
		if got := after[key] - before[key]; got != want {
			t.Errorf("%s = %d, want %d", key, got, want)
		}
	}
}

func totals() map[string]int64 {
	values := make(map[string]int64)

	for _, sample := range Snapshot() {
		values[sample.Name] = sample.Value
	}

	return values
}

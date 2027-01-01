package indexmetrics

import (
	"testing"
	"time"
)

func TestSnapshot(t *testing.T) {
	const stage = "local.embed"
	before := map[string]int64{}

	for _, m := range Snapshot() {
		before[m.Name] = m.Value
	}

	Record(stage, "inputs", 3, 2*time.Second)
	Record(stage, "inputs", 8, time.Second)
	want := map[string]int64{
		"inputs_total":           11,
		"duration_ns_total":      3e9,
		"calls_total":            2,
		"last_duration_ns":       1e9,
		"last_inputs_per_second": 8,
		"last_inputs":            8,
	}

	for _, metric := range Snapshot() {
		for suffix, expected := range want {
			if metric.Name != "indexing.local.embed."+suffix {
				continue
			}

			if suffix == "calls_total" || suffix == "inputs_total" ||
				suffix == "duration_ns_total" {
				expected += before[metric.Name]
			}

			if metric.Value != expected {
				t.Errorf("%s=%d want %d", metric.Name, metric.Value, expected)
			}

			delete(want, suffix)
		}
	}

	if len(want) > 0 {
		t.Fatalf("missing %v", want)
	}
}

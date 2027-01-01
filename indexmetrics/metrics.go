// Package indexmetrics records cumulative work for indexing and search.
// Totals include overlapping calls from concurrent workers.
package indexmetrics

import (
	"slices"
	"sync"
	"time"
)

// Metric reports one measured counter since process startup.
type Metric struct {
	Name, Unit string
	Value      int64
}

type counter struct {
	calls, elapsed, items, last, lastItems int64
	unit                                   string
}

var registry = struct {
	sync.Mutex

	stages map[string]counter
}{
	Mutex:  sync.Mutex{},
	stages: make(map[string]counter),
}

// Record updates process totals after one operation.
//
// Callers use fixed stage names and omit paths and query text.
//
// Example measurement:
//
//	local.rebuild 4096 rows
func Record(stage, unit string, items int, elapsed time.Duration) {
	registry.Lock()
	defer registry.Unlock()
	sample := registry.stages[stage]
	sample.calls++
	sample.last = elapsed.Nanoseconds()
	sample.lastItems = int64(items)
	sample.elapsed += sample.last
	sample.items += int64(items)
	sample.unit = unit
	registry.stages[stage] = sample
}

// Start times one operation.
//
// Defer one call to its return value to record elapsed time on exit.
//
// Example measurement:
//
//	local.lookup 1 query
func Start(stage, unit string, items int) func() {
	start := time.Now()

	return func() { Record(stage, unit, items, time.Since(start)) }
}

// Snapshot reports process counters.
//
// It omits operations that have never run.
//
// Example counter:
//
//	indexing.local.lookup.calls_total 42
func Snapshot() []Metric {
	registry.Lock()
	defer registry.Unlock()
	keys := make([]string, 0, len(registry.stages))

	for k := range registry.stages {
		keys = append(keys, k)
	}

	slices.Sort(keys)
	out := resources()

	for _, k := range keys {
		sample := registry.stages[k]
		prefix := "indexing." + k + "."
		out = append(out, Metric{prefix + sample.unit + "_total", sample.unit, sample.items})
		if sample.elapsed > 0 {
			out = append(
				out,
				Metric{prefix + "calls_total", "calls", sample.calls},
				Metric{prefix + "duration_ns_total", "ns", sample.elapsed},
				Metric{prefix + "last_duration_ns", "ns", sample.last},
				Metric{prefix + "last_" + sample.unit, sample.unit, sample.lastItems},
			)
			if sample.last > 0 {
				out = append(
					out,
					Metric{
						prefix + "last_" + sample.unit + "_per_second",
						sample.unit + "_per_second",
						int64(float64(sample.lastItems) * 1e9 / float64(sample.last)),
					},
				)
			}
		}
	}

	return out
}

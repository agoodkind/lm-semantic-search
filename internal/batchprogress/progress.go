// Package batchprogress tracks embedding requests independently of storage.
package batchprogress

import "context"

// Event reports cumulative batch counts for one indexing operation.
type Event struct {
	FirstPath string
	LastPath  string
	Completed int
	Planned   int
}

// Observer receives updates synchronously from a sequential embedding loop.
type Observer func(Event)

type tracker struct {
	notify   Observer
	progress Event
}

type key struct{}

// Observe scopes a batch observer to one indexing operation.
//
// Retry rounds share counts with initial requests. Independent operations
// start with fresh counters.
//
// Example progress:
//
//	12 of 95
func Observe(ctx context.Context, notify Observer) context.Context {
	return context.WithValue(
		ctx,
		key{},
		&tracker{
			notify:   notify,
			progress: Event{FirstPath: "", LastPath: "", Completed: 0, Planned: 0},
		},
	)
}

// Plan adds a round of batches.
//
// A retry increases planned work without resetting completed requests.
//
// Example after planning two retries:
//
//	3 of 5
func Plan(ctx context.Context, count int) {
	if state, ok := ctx.Value(key{}).(*tracker); ok {
		state.progress.Planned += count
	}
}

// Begin reports which files a batch contains.
//
// Invoke its completion function once after a successful provider call.
// Failed calls leave completed counts unchanged.
//
// Example progress:
//
//	main.go 1 of 3
func Begin(ctx context.Context, first, last string) func() {
	state, ok := ctx.Value(key{}).(*tracker)
	if !ok {
		return func() {}
	}

	state.progress.FirstPath = first
	state.progress.LastPath = last
	state.notify(state.progress)

	return func() {
		state.progress.Completed++
		state.notify(state.progress)
	}
}

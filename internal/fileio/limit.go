// Package fileio bounds concurrent reads across indexing and status requests.
package fileio

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"sync"
	"time"
)

const slowRead = 2 * time.Second

type limiter struct {
	mu      sync.Mutex
	active  map[string]*request
	changed chan struct{}
	limit   int
	waiting int
	next    uint64
}

type request struct {
	id        uint64
	operation string
	started   time.Time
}

func newLimiter(limit int) *limiter {
	return &limiter{
		limit:   limit,
		active:  make(map[string]*request),
		changed: nil,
		mu:      sync.Mutex{},
		waiting: 0,
		next:    0,
	}
}

const maxReads = 16

var shared = newLimiter(maxReads)

// Synchronous state and worktree reads run without a request deadline.
var processContext = context.Background()

type metadata struct{ info os.FileInfo }

// Stat limits metadata reads for files and symbolic links.
//
// The supplied operation determines whether to follow a link.
//
//   - Stat follows links.
//   - Lstat reads the link itself.
func Stat(
	ctx context.Context,
	operation string,
	path string,
	stat func(string) (os.FileInfo, error),
) (os.FileInfo, error) {
	result, err := Run(
		ctx,
		operation,
		path,
		func(name string) (metadata, error) {
			info, err := stat(name)

			return metadata{info: info}, err
		},
	)

	return result.info, err
}

// Open limits synchronous opens for persistent state.
//
// State writes must finish after request cancellation.
//
// Example path:
//
//	/state/jobs
func Open(operation, path string) (*os.File, error) {
	return Run(processContext, operation, path, os.Open)
}

// acquire serializes reads of one path without sharing mutable results.
func (l *limiter) acquire(ctx context.Context, operation, path string) (func(), error) {
	l.mu.Lock()
	l.next++

	pending := &request{id: l.next, operation: operation, started: time.Now()}
	for len(l.active) >= l.limit || l.active[path] != nil {
		if l.changed == nil {
			l.changed = make(chan struct{})
		}

		changed := l.changed
		l.waiting++
		l.mu.Unlock()
		select {
		case <-ctx.Done():
		case <-changed:
		}

		l.mu.Lock()
		l.waiting--
		if l.waiting == 0 {
			l.changed = nil
		}

		if ctx.Err() != nil {
			active, queued := len(l.active), l.waiting
			l.mu.Unlock()
			slog.WarnContext(
				ctx,
				"file request canceled in queue",
				"operation",
				operation,
				"request",
				pending.id,
				"wait",
				time.Since(pending.started),
				"active",
				active,
				"queued",
				queued,
				"err",
				ctx.Err(),
			)

			return nil, fmt.Errorf("wait for file operation: %w", ctx.Err())
		}
	}

	if ctx.Err() != nil {
		l.mu.Unlock()
		slog.DebugContext(ctx, "file operation canceled", "err", ctx.Err())

		return nil, fmt.Errorf("start file operation: %w", ctx.Err())
	}

	l.active[path] = pending
	l.mu.Unlock()

	started := time.Now()
	timer := l.monitor(ctx, pending, path, started)

	return func() {
		timer.Stop()
		l.mu.Lock()
		delete(l.active, path)
		if l.changed != nil {
			close(l.changed)
			l.changed = nil
		}

		l.mu.Unlock()
		if time.Since(started) >= slowRead {
			slog.InfoContext(
				ctx,
				"file operation finished",
				"request",
				pending.id,
				"elapsed",
				time.Since(started),
			)
		}
	}, nil
}

func (l *limiter) monitor(
	ctx context.Context,
	pending *request,
	path string,
	started time.Time,
) *time.Timer {
	return time.AfterFunc(
		slowRead,
		func() {
			l.mu.Lock()
			active, queued, current := len(l.active), l.waiting, l.active[path]
			l.mu.Unlock()

			if current == pending {
				slog.WarnContext(
					ctx,
					"file operation stalled",
					"request",
					pending.id,
					"operation",
					pending.operation,
					"path",
					path,
					"started",
					started,
					"queued_for",
					started.Sub(pending.started),
					"elapsed",
					time.Since(started),
					"active",
					active,
					"queued",
					queued,
				)
			}
		},
	)
}

// Run limits concurrent file operations.
//
// Cancellation interrupts a queued request. A running operation keeps its
// slot until the operating system returns.
//
//   - A second read of a busy path waits.
//   - Reads of other paths can use the remaining slots.
func Run[T []byte | []os.DirEntry | *os.Root | *os.File | bool | metadata](
	ctx context.Context,
	operation string,
	path string,
	read func(string) (T, error),
) (T, error) {
	release, err := shared.acquire(ctx, operation, path)
	if err != nil {
		var zero T

		return zero, err
	}
	defer release()

	return read(path)
}

// ReadFile limits file reads without a caller deadline.
//
// Callers receive the bytes and error from the operating system.
//
// Example path:
//
//	/work/app/.git
func ReadFile(operation, path string) ([]byte, error) {
	return Run(processContext, operation, path, os.ReadFile)
}

// ReadDir limits directory scans without a caller deadline.
//
// Callers receive the directory entries in file name order.
//
// Example path:
//
//	/work/app/.git/worktrees
func ReadDir(operation, path string) ([]os.DirEntry, error) {
	return Run(processContext, operation, path, os.ReadDir)
}

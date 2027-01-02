package cbm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"strings"
	"time"
)

// WorkerCommand identifies a graph build in a separate daemon process.
const WorkerCommand = "graph-worker"

const graphStallTimeout = 5 * time.Minute

var (
	errWorkerArgs = errors.New("graph worker requires a project, cache directory and repository")
	errProbe      = errors.New("query staged graph")
	errStalled    = errors.New("graph worker stopped reporting progress")
	errWorkerWait = errors.New("graph worker wait panicked")
)

// RunWorker builds and validates a private graph database.
//
// A worker receives a project, cache directory and repository.
//
//	["repo", "/tmp/graphs/staging", "/src/repo"]
func RunWorker(ctx context.Context, args []string) error {
	const workerArguments = 3
	if len(args) != workerArguments {
		return errWorkerArgs
	}

	engine, err := Open(args[0], args[1])
	if err != nil {
		return err
	}

	defer engine.Close()
	if err = engine.Index(ctx, args[2], "fast"); err != nil {
		return err
	}

	return engine.validate()
}

func (engine *Engine) validate() error {
	args, err := json.Marshal(map[string]string{
		"project": engine.project,
		"query":   "MATCH (n) RETURN n.name LIMIT 1",
	})
	if err != nil {
		slog.Error("encode graph probe", "err", err)

		return fmt.Errorf("encode graph probe: %w", err)
	}

	raw, err := engine.Tool("query_graph", string(args))
	if err != nil {
		return err
	}

	var result mcpEnvelope
	if err = json.Unmarshal([]byte(raw), &result); err != nil {
		return fmt.Errorf("decode graph probe: %w", err)
	}

	if result.IsError {
		return fmt.Errorf("%w: %s", errProbe, envelopeText(result))
	}

	return nil
}

// Build waits for a child process to index a private graph directory.
//
// The supervisor resets an inactivity deadline on native progress.
//
//	lm-semantic-search-daemon graph-worker repo /tmp/graphs/staging /src/repo
func Build(ctx context.Context, project, directory, repository string) error {
	binary, err := os.Executable()
	if err != nil {
		slog.ErrorContext(ctx, "locate graph worker", "err", err)

		return fmt.Errorf("locate graph worker: %w", err)
	}

	workerCtx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	cmd := exec.CommandContext(workerCtx, binary, WorkerCommand, project, directory, repository)
	parent, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("open graph worker control pipe: %w", err)
	}

	defer parent.Close()
	progress := make(chan struct{}, 1)
	cmd.Stderr = io.MultiWriter(os.Stderr, &progressWriter{notify: progress, partial: ""})
	if err = cmd.Start(); err != nil {
		return fmt.Errorf("start graph worker: %w", err)
	}

	slog.InfoContext(ctx, "started graph worker", "project", project, "pid", cmd.Process.Pid)
	done := make(chan error, 1)
	go func() {
		defer func() {
			if recovered := recover(); recovered != nil {
				err := fmt.Errorf("%w: %v", errWorkerWait, recovered)
				slog.ErrorContext(ctx, "graph wait panic", "panic", recovered, "err", err)
				done <- err
			}
		}()
		done <- cmd.Wait()
	}()

	return supervise(workerCtx, cancel, progress, done, graphStallTimeout)
}

func supervise(
	ctx context.Context,
	cancel context.CancelCauseFunc,
	progress <-chan struct{},
	done <-chan error,
	timeout time.Duration,
) error {
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	for {
		select {
		case err := <-done:
			if cause := context.Cause(ctx); cause != nil {
				return fmt.Errorf("stop graph worker: %w", cause)
			}

			if err != nil {
				slog.WarnContext(ctx, "graph worker exited", "err", err)

				return fmt.Errorf("wait for graph worker: %w", err)
			}

			return nil
		case <-progress:
			timer.Reset(timeout)
		case <-timer.C:
			cancel(errStalled)
		}
	}
}

type progressWriter struct {
	notify  chan<- struct{}
	partial string
}

func (writer *progressWriter) Write(data []byte) (int, error) {
	const maxLine = 4096
	input := writer.partial + string(data)

	for {
		line, tail, found := strings.Cut(input, "\n")
		if !found {
			writer.partial = line[:min(len(line), maxLine)]

			return len(data), nil
		}

		if strings.Contains(line, "msg=lms.graph.progress") ||
			strings.Contains(line, "msg=pass.") || strings.Contains(line, "msg=pipeline.") {
			select {
			case writer.notify <- struct{}{}:
			default:
			}
		}

		input = tail
	}
}

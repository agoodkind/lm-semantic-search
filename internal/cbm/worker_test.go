package cbm

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"
)

func TestWorkerReapsAfterStall(t *testing.T) {
	synctest.Test(
		t,
		func(t *testing.T) {
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			progress := make(chan struct{}, 1)
			writer := progressWriter{notify: progress}
			done := make(chan error)
			result := make(chan error, 1)
			go func() { result <- supervise(ctx, cancel, progress, done, time.Minute) }()
			synctest.Wait()
			<-time.After(45 * time.Second)

			for _, part := range []string{
				"level=info msg=lms.graph.",
				"progress phase=definitions files=32\n",
			} {
				if _, err := writer.Write([]byte(part)); err != nil {
					t.Fatal(err)
				}
			}

			synctest.Wait()
			<-time.After(45 * time.Second)
			if ctx.Err() != nil {
				t.Fatal("worker stopped despite progress")
			}

			if _, err := writer.Write([]byte("unrelated output\n")); err != nil {
				t.Fatal(err)
			}

			<-ctx.Done()
			synctest.Wait()
			if !errors.Is(context.Cause(ctx), errStalled) {
				t.Fatalf("worker ended with %v", context.Cause(ctx))
			}

			select {
			case <-result:
				t.Fatal("supervisor returned before child exit")
			default:
			}

			done <- context.Canceled
			if err := <-result; !errors.Is(err, errStalled) {
				t.Fatal(err)
			}
		},
	)
}

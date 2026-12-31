package fileio

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

func TestBlockedReads(t *testing.T) {
	synctest.Test(
		t,
		func(t *testing.T) {
			l := newLimiter(2)
			ctx, cancel := context.WithCancel(t.Context())
			release, err := l.acquire(ctx, "index", "one")
			if err != nil {
				t.Fatal(err)
			}

			cancel()
			second, err := l.acquire(t.Context(), "watch", "two")
			if err != nil {
				t.Fatal(err)
			}

			waiting, stop := context.WithCancel(t.Context())
			defer stop()
			results := make(chan error, 2)

			for _, path := range []string{"one", "three"} {
				go func() {
					done, err := l.acquire(waiting, "lookup", path)
					if done != nil {
						done()
					}

					results <- err
				}()
			}

			synctest.Wait()
			if len(results) != 0 {
				t.Fatal("cancellation released a running operation")
			}

			second()
			if err := <-results; err != nil {
				t.Fatal(err)
			}

			synctest.Wait()
			if len(results) != 0 {
				t.Fatal("a duplicate started before its predecessor finished")
			}

			stop()
			if !errors.Is(<-results, context.Canceled) {
				t.Fatal("queued call did not cancel")
			}

			release()
		},
	)
}

func BenchmarkOpen(b *testing.B) {
	paths := make([]string, 32)
	for i := range paths {
		paths[i] = b.TempDir() + "/sample"
		if err := os.WriteFile(paths[i], make([]byte, 4096), 0o600); err != nil {
			b.Fatal(err)
		}
	}

	for _, limit := range []int{0, 4, 8, 16} {
		b.Run(
			strconv.Itoa(limit),
			func(b *testing.B) {
				l := newLimiter(limit)
				var active, peak atomic.Int32
				var group sync.WaitGroup
				start := time.Now()

				for _, path := range paths {
					group.Go(func() {
						for range b.N {
							var release func()
							if limit > 0 {
								var err error
								release, err = l.acquire(b.Context(), "benchmark", path)
								if err != nil {
									b.Error(err)

									return
								}
							}

							count := active.Add(1)
							for prev := peak.Load(); prev < count && !peak.CompareAndSwap(
								prev,
								count,
							); prev = peak.Load() {
							}

							_, err := os.ReadFile(path)
							active.Add(-1)
							if release != nil {
								release()
							}

							if err != nil {
								b.Error(fmt.Errorf("read: %w", err))

								return
							}
						}
					})
				}

				group.Wait()
				b.ReportMetric(float64(peak.Load()), "peak")
				b.ReportMetric(float64(b.N*len(paths))/time.Since(start).Seconds(), "reads/s")
			},
		)
	}
}

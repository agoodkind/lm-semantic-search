package onnx

import "sync"

// A sample reports idle CPU time as a fraction of total CPU time.
type idleSampler func() (float64, bool)

type runLimiter struct {
	available chan struct{}
	mutex     sync.Mutex
	sample    idleSampler
	limit     int
	busy      int
	quiet     int
}

func newRunLimiter(maximum int, sample idleSampler) *runLimiter {
	limiter := &runLimiter{
		available: make(chan struct{}, maximum),
		mutex:     sync.Mutex{},
		sample:    sample,
		limit:     maximum,
		busy:      0,
		quiet:     0,
	}
	for range maximum {
		limiter.available <- struct{}{}
	}

	return limiter
}

func (limiter *runLimiter) release() {
	limiter.mutex.Lock()
	defer limiter.mutex.Unlock()

	previous := limiter.limit
	if limiter.sample != nil {
		if idle, ok := limiter.sample(); ok {
			limiter.observe(idle)
		}
	}

	// Retire permits as batches finish. Other callers may still use theirs.
	for range 1 + limiter.limit - previous {
		limiter.available <- struct{}{}
	}
}

func (limiter *runLimiter) observe(idle float64) {
	const (
		busyThreshold  = 0.15
		quietThreshold = 0.40
		busySamples    = 2
		quietSamples   = 4
	)
	switch {
	case idle < busyThreshold:
		limiter.quiet = 0
		limiter.busy++
		if limiter.busy == busySamples {
			limiter.limit = max(1, limiter.limit-1)
			limiter.busy = 0
		}
	case idle > quietThreshold:
		limiter.busy = 0
		limiter.quiet++
		if limiter.quiet == quietSamples {
			limiter.limit = min(cap(limiter.available), limiter.limit+1)
			limiter.quiet = 0
		}
	default:
		limiter.busy = 0
		limiter.quiet = 0
	}
}

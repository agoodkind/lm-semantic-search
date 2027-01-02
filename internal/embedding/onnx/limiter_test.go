package onnx

import "testing"

func TestRunLimiterHysteresis(t *testing.T) {
	var idle float64
	limiter := newRunLimiter(3, func() (float64, bool) { return idle, true })
	finish := func(sample float64, want int) {
		t.Helper()
		idle = sample
		select {
		case <-limiter.available:
			limiter.release()
		default:
			t.Fatal("inference cannot make progress")
		}

		if got := len(limiter.available); got != want {
			t.Fatalf("idle fraction %v allowed %d batches, want %d", sample, got, want)
		}
	}

	finish(0.1, 3)
	finish(0.15, 3)
	finish(0.1, 3)
	finish(0.1, 2)
	finish(0.1, 2)
	finish(0.1, 1)
	finish(0.1, 1)
	finish(0.1, 1)
	finish(0.6, 1)
	finish(0.40, 1)

	for want := 2; want <= 3; want++ {
		for range 3 {
			finish(0.6, want-1)
		}

		finish(0.6, want)
	}

	for range 4 {
		finish(0.6, 3)
	}
}

func TestRunLimiterDrainsActiveBatches(t *testing.T) {
	limiter := newRunLimiter(3, func() (float64, bool) { return 0.1, true })

	for range 3 {
		<-limiter.available
	}

	limiter.release()
	<-limiter.available
	limiter.release()

	if len(limiter.available) != 0 {
		t.Fatal("a third batch could start while two remain active")
	}

	limiter.release()
	limiter.release()

	if len(limiter.available) != 1 {
		t.Fatal("sustained pressure should allow one batch")
	}
}

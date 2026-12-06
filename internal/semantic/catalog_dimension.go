package semantic

import (
	"context"
	"log/slog"
	"sync"
	"time"

	"goodkind.io/lm-semantic-search/internal/clock"
)

const (
	catalogDimensionProbeText     = "embedding dimension"
	catalogDimensionRetryInterval = time.Minute
)

type catalogDimensionState struct {
	mutex     sync.Mutex
	dimension int
	inflight  chan struct{}
	retryAt   time.Time
}

func initialCatalogDimensionState() catalogDimensionState {
	return catalogDimensionState{
		mutex:     sync.Mutex{},
		dimension: 0,
		inflight:  nil,
		retryAt:   time.Time{},
	}
}

func (service *Service) catalogDimension(ctx context.Context) (int, error) {
	if dimension := service.cfg.EmbeddingDimension; dimension != 0 {
		return int(dimension), nil
	}

	state := &service.catalogDimensionState
	state.mutex.Lock()
	if state.dimension > 0 || service.embedder == nil || clock.Now().Before(state.retryAt) {
		dimension := state.dimension
		state.mutex.Unlock()

		return dimension, nil
	}

	if flight := state.inflight; flight != nil {
		state.mutex.Unlock()

		select {
		case <-ctx.Done():
			return catalogDimensionResult(ctx, 0)
		case <-flight:
			state.mutex.Lock()
			dimension := state.dimension
			state.mutex.Unlock()

			return catalogDimensionResult(ctx, dimension)
		}
	}

	flight := make(chan struct{})
	state.inflight = flight
	state.mutex.Unlock()

	vector, err := service.embedder.Embed(ctx, catalogDimensionProbeText)
	state.mutex.Lock()
	if err == nil && len(vector) > 0 {
		state.dimension = len(vector)
	} else if ctx.Err() == nil {
		state.retryAt = clock.Now().Add(catalogDimensionRetryInterval)
	}

	dimension := state.dimension
	state.inflight = nil
	close(flight)
	state.mutex.Unlock()

	if err != nil && ctx.Err() == nil {
		slog.WarnContext(ctx, "read embedding dimension for catalog reuse failed", "err", err)
	}

	return catalogDimensionResult(ctx, dimension)
}

func (service *Service) observeCatalogDimension(vectors [][]float32) {
	if service.cfg.EmbeddingDimension != 0 {
		return
	}

	for _, vector := range vectors {
		if len(vector) == 0 {
			continue
		}

		state := &service.catalogDimensionState
		state.mutex.Lock()
		state.dimension = len(vector)
		state.mutex.Unlock()

		return
	}
}

func catalogDimensionResult(ctx context.Context, dimension int) (int, error) {
	switch ctx.Err() {
	case context.Canceled:
		return 0, context.Canceled
	case context.DeadlineExceeded:
		return 0, context.DeadlineExceeded
	default:
		return dimension, nil
	}
}

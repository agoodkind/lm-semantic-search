package semantic

import (
	"context"
	"testing"
	"time"

	"goodkind.io/lm-semantic-search/internal/model"
)

func TestCoverageUsesDefaultDeadlineForMissingCode(t *testing.T) {
	service, server := newReuseLookupTestService(t, nil)
	service.residency = newCollectionResidencyController(residencyControllerConfig{
		clock:       newTestResidencyClock(),
		waitTimeout: time.Minute,
		idleTimeout: time.Minute,
		loadCeiling: time.Minute,
		load:        func(context.Context, string) error { return nil },
		unload:      func(context.Context, string) error { return nil },
	})

	defer func() {
		if err := service.residency.Close(t.Context()); err != nil {
			t.Error(err)
		}
	}()

	covered, err := service.CoveredChunks(
		t.Context(),
		t.TempDir(),
		[]model.StoredChunk{{RelativePath: "new.go", Content: "package newfile"}},
	)
	if err != nil {
		t.Fatal(err)
	}

	requests, _ := server.snapshot()
	if len(requests) == 0 || len(covered) != 1 || covered[0] {
		t.Fatalf(
			"expected a query and an uncovered result, got %d queries and %v",
			len(requests),
			covered,
		)
	}
}

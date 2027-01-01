package localvec

import (
	"fmt"
	"log/slog"
	"slices"

	"goodkind.io/lm-semantic-search/indexmetrics"
	"goodkind.io/lm-semantic-search/internal/vectorindex"
)

// Callers keep a collection locked until its replacement directory commits.
func (stored *collection) updateGraph(rows []row, dimensions int) (*vectorindex.Index, error) {
	if stored.index != nil && dimensions == stored.dimensions && len(rows) > 0 {
		removed, added := graphChanges(stored.rows, rows)
		if stored.index.Retire(removed) {
			defer indexmetrics.Start("local.incremental", "rows", len(added))()

			for _, candidate := range added {
				if err := stored.index.Add(candidate.Label, candidate.Vector); err != nil {
					slog.Error(
						"add replacement vector failed",
						"collection",
						stored.name,
						"label",
						candidate.Label,
						"err",
						err,
					)
					stored.discardLoadedLocked()

					return nil, fmt.Errorf("update vector label %d: %w", candidate.Label, err)
				}
			}

			return stored.index, nil
		}
	}

	defer indexmetrics.Start("local.rebuild", "rows", len(rows))()

	return buildVectorIndex(rows, dimensions)
}

func graphChanges(before, after []row) ([]uint64, []row) {
	previous := make(map[uint64][]float32, len(before))

	for _, candidate := range before {
		previous[candidate.Label] = candidate.Vector
	}

	var added []row

	for _, candidate := range after {
		if vector, found := previous[candidate.Label]; found &&
			slices.Equal(vector, candidate.Vector) {
			delete(previous, candidate.Label)

			continue
		}

		added = append(added, candidate)
	}

	removed := make([]uint64, 0, len(previous))

	for key := range previous {
		removed = append(removed, key)
	}

	return removed, added
}

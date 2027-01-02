package localvec

import (
	"errors"
	"fmt"
	"log/slog"
	"maps"

	"goodkind.io/lm-semantic-search/internal/model"
)

var errConflictingChunk = errors.New("conflicting chunks share a local row ID")

func conflictingChunk(rowID string) error {
	slog.Error("validate local row identity", "row_id", rowID, "err", errConflictingChunk)

	return fmt.Errorf("%w: %s", errConflictingChunk, rowID)
}

func samePosition(left, right model.StoredChunk) bool {
	return left.RelativePath == right.RelativePath &&
		left.StartLine == right.StartLine && left.EndLine == right.EndLine &&
		left.SplitPart == right.SplitPart && left.Content == right.Content
}

func sameChunk(left, right model.StoredChunk) bool {
	return samePosition(left, right) && left.Language == right.Language &&
		left.FileExtension == right.FileExtension && maps.Equal(left.Scalars, right.Scalars)
}

// AST overlap can repeat both text and line ranges for closing tokens.
// Compare every stored field before omitting a repeated chunk.
func uniqueChunks(chunks []model.StoredChunk) ([]model.StoredChunk, error) {
	if len(chunks) <= 1 {
		return chunks, nil
	}

	seen := make(map[string]int, len(chunks))
	unique := make([]model.StoredChunk, 0, len(chunks))

	for index, candidate := range chunks {
		rowID := generateRowID(candidate)
		previous, found := seen[rowID]
		if !found {
			seen[rowID] = index
			unique = append(unique, candidate)

			continue
		}

		if !sameChunk(chunks[previous], candidate) {
			return nil, conflictingChunk(rowID)
		}
	}

	return unique, nil
}

// A model can split rejected inputs again after the initial deduplication.
// Keep reused rows first to preserve their reuse counts.
func (result *rowEmbedding) mergeSplitRows() error {
	seen := make(map[string]int, len(result.rows))
	unique := result.rows[:0]

	for _, candidate := range result.rows {
		if index, found := seen[candidate.ID]; found {
			if !sameChunk(unique[index].chunk(0), candidate.chunk(0)) {
				return conflictingChunk(candidate.ID)
			}

			continue
		}

		seen[candidate.ID] = len(unique)
		unique = append(unique, candidate)
	}

	clear(result.rows[len(unique):])
	result.rows = unique

	return nil
}

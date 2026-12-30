package semantic

import (
	"context"
	"fmt"
	"log/slog"
	"strings"

	"goodkind.io/lm-semantic-search/collection"
	"goodkind.io/lm-semantic-search/internal/model"
	"google.golang.org/grpc/peer"
)

// CoveredChunks checks stored content outside the search results.
//
// Different tokenizers can split a file at different offsets.
//
// Result layout:
//   - Each flag corresponds to the candidate at that position.
//   - A larger stored chunk can cover a smaller candidate.
func (service *Service) CoveredChunks(
	ctx context.Context,
	root string,
	candidates []model.StoredChunk,
) ([]bool, error) {
	caller, _ := peer.FromContext(ctx)
	name := service.CollectionName(root)
	lease, err := service.AcquireCollection(ctx, name)
	if err != nil {
		slog.WarnContext(ctx, "acquire coverage collection", "peer", caller.String(), "err", err)

		return nil, fmt.Errorf("acquire coverage collection: %w", err)
	}
	defer lease.Release()
	queryCtx, cancel := context.WithTimeout(ctx, service.callTimeouts().Metadata)
	defer cancel()
	files := make(map[string]bool)

	paths := make([]string, 0, len(candidates))
	for _, hit := range candidates {
		if !files[hit.RelativePath] {
			paths = append(paths, hit.RelativePath)
			files[hit.RelativePath] = true
		}
	}

	rows, err := service.collectionStore().QueryRows(
		queryCtx,
		collection.RowsRequest{
			Collection: name,
			Declaration: collection.Declaration{
				ItemIDColumn: relativePathFieldName,
				Scalars:      nil,
			},
			ItemIDs:       paths,
			PathPrefixes:  nil,
			IncludeVector: false,
		},
	)
	if err != nil {
		slog.WarnContext(ctx, "query code coverage", "err", err)

		return nil, fmt.Errorf("check indexed code coverage: %w", err)
	}

	covered := make([]bool, len(candidates))
	for index, hit := range candidates {
		for _, row := range rows {
			if row.RelativePath == hit.RelativePath && strings.Contains(row.Content, hit.Content) {
				covered[index] = true

				break
			}
		}
	}

	return covered, nil
}

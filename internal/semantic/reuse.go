package semantic

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"

	milvusstore "goodkind.io/lm-semantic-search/collection/milvus"

	"github.com/milvus-io/milvus/client/v3/milvusclient"
	"goodkind.io/lm-semantic-search/collection"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/spans"
	"google.golang.org/grpc/peer"
)

// reuseVectorBatchSize bounds one QueryIterator page when streaming a reuse
// map out of a collection, so a large source never materializes a single
// oversized Milvus response.
const reuseVectorBatchSize = 1000

// ContentVectorKey is the reuse-map key for one chunk: the hex SHA-256 of its
// content. The key deliberately carries no model or provider configuration.
// Callers that know model identities decide whether the stored vector is valid.
func ContentVectorKey(content string) string {
	sum := sha256.Sum256([]byte(content))
	return hex.EncodeToString(sum[:])
}

func contentVectorKey(content string) string {
	return ContentVectorKey(content)
}

// LoadReuseVectors reads every chunk's content and dense vector from each
// collection in collectionNames and returns a map from contentVectorKey to the
// stored dense vector. The merge-down path passes the collections of the
// already-indexed child codebases that a new parent index contains, so the
// parent reuses their embeddings for the shared subtree rather than re-embedding
// it. A missing collection is skipped. The caller must restrict collectionNames
// to indexes built with the current embedding model, so a reused vector is
// valid for the parent's model.
func (service *Service) LoadReuseVectors(
	ctx context.Context,
	collectionNames []string,
) (map[string]model.ReuseVector, error) {
	peerInfo, _ := peer.FromContext(ctx)
	reuse := make(map[string]model.ReuseVector)
	if !service.Available() || len(collectionNames) == 0 {
		return reuse, nil
	}

	for _, collectionName := range collectionNames {
		if err := service.loadReuseVectorsFromCollection(ctx, collectionName, reuse); err != nil {
			return nil, err
		}
	}

	slog.InfoContext(
		ctx,
		"semantic.reuse_vectors_loaded",
		"collections",
		len(collectionNames),
		"chunks",
		len(reuse),
		"peer",
		peerInfo.String(),
	)

	return reuse, nil
}

// LoadReuseVectorsForPath reads one collection's chunks whose relativePath
// exactly equals relativePath and returns the contentVectorKey -> vector map for
// them. Code delta syncs load a changed file's current rows before the exact
// path delete runs, so unchanged chunks inside the same file skip embedding
// without reading prefix neighbors such as foo.go.backup.
func (service *Service) LoadReuseVectorsForPath(
	ctx context.Context,
	collectionName string,
	relativePath string,
) (map[string]model.ReuseVector, error) {
	peerInfo, _ := peer.FromContext(ctx)
	reuse := make(map[string]model.ReuseVector)
	if !service.Available() || collectionName == "" || relativePath == "" {
		return reuse, nil
	}

	if err := service.loadReuseVectorsFiltered(
		ctx,
		collectionName,
		relativePathExpression(relativePath),
		reuse,
	); err != nil {
		return nil, err
	}

	slog.DebugContext(
		ctx,
		"semantic.reuse_vectors_loaded_for_path",
		"collection",
		collectionName,
		"path",
		relativePath,
		"chunks",
		len(reuse),
		"peer",
		peerInfo.String(),
	)

	return reuse, nil
}

// loadReuseVectorsFromCollection streams one whole source collection into reuse.
func (service *Service) loadReuseVectorsFromCollection(
	ctx context.Context,
	collectionName string,
	reuse map[string]model.ReuseVector,
) error {
	return service.loadReuseVectorsFiltered(
		ctx,
		collectionName,
		relativePathFieldName+` != ""`,
		reuse,
	)
}

// relativePathExpression renders a Milvus filter matching exactly one
// relativePath value. Code-file reuse uses this instead of a prefix expression
// so like-named neighbors never seed reuse for the target file.
func relativePathExpression(relativePath string) string {
	return fmt.Sprintf(`%s == "%s"`, relativePathFieldName, collection.EscapeString(relativePath))
}

// loadReuseVectorsFiltered streams the rows of one collection matching
// filterExpression into reuse, keyed by contentVectorKey. A missing collection
// loads nothing.
//
// The span is the reindex phase boundary for the reuse read: every reuse entry
// point funnels through here, so one span per call attributes the Milvus
// collection load plus the vector-bearing iterator pages on their own, apart
// from the embed and insert phases. semantic.reuse_vectors_read carries the row
// count under the same span id, so a reader divides rows by duration_ms without
// measuring the store by hand.
func (service *Service) loadReuseVectorsFiltered(
	ctx context.Context,
	collectionName string,
	filterExpression string,
	reuse map[string]model.ReuseVector,
) (err error) {
	ctx, done := spans.Open(ctx, "semantic.loadReuseVectors")
	defer done(&err)

	rowsRead := 0
	defer func() {
		slog.InfoContext(
			ctx,
			"semantic.reuse_vectors_read",
			"collection",
			collectionName,
			"rows",
			rowsRead,
			"keys",
			len(reuse),
		)
	}()

	hasCollection, err := service.hasCollection(
		ctx,
		collectionName,
		"check Milvus collection "+collectionName,
	)
	if err != nil {
		return err
	}

	if !hasCollection {
		return nil
	}

	if err := service.ensureReuseIdentityColumnsOnce(ctx, collectionName); err != nil {
		return err
	}

	lease, err := service.AcquireCollection(ctx, collectionName)
	if err != nil {
		return err
	}
	defer lease.Release()

	iterator, err := service.milvus.QueryIterator(
		ctx,
		milvusclient.NewQueryIteratorOption(collectionName).WithBatchSize(reuseVectorBatchSize).
			WithFilter(
				filterExpression,
			).
			WithOutputFields(
				contentFieldName,
				embeddingModelFieldName,
				denseVectorFieldName,
			),
	)
	if err != nil {
		slog.ErrorContext(
			ctx,
			"open reuse query iterator failed",
			"collection",
			collectionName,
			"err",
			err,
		)

		return fmt.Errorf("open query iterator for %s: %w", collectionName, err)
	}

	for {
		resultSet, nextErr := iterator.Next(ctx)
		if errors.Is(nextErr, io.EOF) {
			return nil
		}

		if nextErr != nil {
			slog.ErrorContext(
				ctx,
				"reuse query iterator next failed",
				"collection",
				collectionName,
				"err",
				nextErr,
			)

			return fmt.Errorf("iterate %s: %w", collectionName, nextErr)
		}

		count, readErr := readReuseVectorPage(ctx, resultSet, reuse)
		rowsRead += count
		if readErr != nil {
			return readErr
		}
	}
}

func readReuseVectorPage(
	ctx context.Context,
	resultSet milvusclient.ResultSet,
	reuse map[string]model.ReuseVector,
) (int, error) {
	rowsRead := 0

	contentColumn := resultSet.GetColumn(contentFieldName)
	vectorColumn := resultSet.GetColumn(denseVectorFieldName)
	if contentColumn == nil || vectorColumn == nil {
		return 0, ErrSearchResultIncomplete
	}

	embeddingModelColumn := resultSet.GetColumn(embeddingModelFieldName)
	for rowIndex := range resultSet.ResultCount {
		contentValue, contentErr := contentColumn.GetAsString(rowIndex)
		if contentErr != nil {
			slog.ErrorContext(
				ctx,
				"read reuse row content failed",
				"row",
				rowIndex,
				"err",
				contentErr,
			)

			return rowsRead, fmt.Errorf("read content column at %d: %w", rowIndex, contentErr)
		}

		vector, vectorErr := milvusstore.VectorAt(vectorColumn, rowIndex)
		if vectorErr != nil {
			slog.ErrorContext(
				ctx,
				"read reuse row vector failed",
				"row",
				rowIndex,
				"err",
				vectorErr,
			)

			return rowsRead, fmt.Errorf("read vector column at %d: %w", rowIndex, vectorErr)
		}

		embeddingModel, modelErr := nullableStringAt(embeddingModelColumn, rowIndex)
		if modelErr != nil {
			slog.ErrorContext(
				ctx,
				"read reuse row embedding model failed",
				"row",
				rowIndex,
				"err",
				modelErr,
			)

			return rowsRead, fmt.Errorf(
				"read embedding model of reuse row %d: %w",
				rowIndex,
				modelErr,
			)
		}

		reuse[contentVectorKey(contentValue)] = model.ReuseVector{
			Vector:           vector,
			Origin:           model.ReuseOriginOther,
			SourceModelKnown: embeddingModel != "",
		}
		rowsRead++
	}

	return rowsRead, nil
}

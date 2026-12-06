package milvus

import (
	"context"
	"errors"
	"io"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/milvusclient"
	"goodkind.io/lm-semantic-search/collection"
)

// iterateVectorKeys returns the distinct vector keys of the occurrences an
// expression matches.
func (store *SharedStore) iterateVectorKeys(
	ctx context.Context,
	occurrences string,
	expression string,
) ([]string, error) {
	keys := map[string]struct{}{}
	err := store.iterate(
		ctx,
		occurrences,
		expression,
		[]string{VectorKeyField},
		func(resultSet milvusclient.ResultSet) error {
			keyColumn := resultSet.GetColumn(VectorKeyField)
			if keyColumn == nil {
				return collection.ErrSearchResultIncomplete
			}

			for rowIndex := range resultSet.ResultCount {
				key, err := keyColumn.GetAsString(rowIndex)
				if err != nil {
					return rowReadError(VectorKeyField, rowIndex, err)
				}

				keys[key] = struct{}{}
			}

			return nil
		},
	)
	if err != nil {
		return nil, err
	}

	return sortedKeys(keys), nil
}

// iterate pages through every row an expression matches with strong
// consistency.
func (store *SharedStore) iterate(
	ctx context.Context,
	collectionName string,
	expression string,
	outputFields []string,
	page func(milvusclient.ResultSet) error,
) error {
	return store.iterateWithBatch(
		ctx,
		collectionName,
		expression,
		outputFields,
		sharedIteratorBatch,
		page,
	)
}

func (store *SharedStore) iterateWithBatch(
	ctx context.Context,
	collectionName string,
	expression string,
	outputFields []string,
	batchSize int,
	page func(milvusclient.ResultSet) error,
) error {
	iterator, err := store.inner.client.QueryIterator(
		ctx,
		milvusclient.NewQueryIteratorOption(collectionName).WithBatchSize(batchSize).
			WithFilter(
				expression,
			).
			WithOutputFields(
				outputFields...,
			).
			WithConsistencyLevel(
				entity.ClStrong,
			),
	)
	if err != nil {
		return SearchError(ctx, "open iterator for", collectionName, err)
	}

	for {
		resultSet, nextErr := iterator.Next(ctx)
		if errors.Is(nextErr, io.EOF) {
			return nil
		}

		if nextErr != nil {
			return SearchError(ctx, "iterate", collectionName, nextErr)
		}

		if resultSet.ResultCount == 0 {
			continue
		}

		if err := page(resultSet); err != nil {
			return err
		}
	}
}

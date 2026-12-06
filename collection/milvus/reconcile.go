package milvus

import (
	"context"
	"crypto/sha256"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/milvusclient"
)

// countExtraRows counts the target rows and the target row IDs the source
// lacks.
func (store *SharedStore) countExtraRows(
	ctx context.Context,
	source string,
	target string,
	report *CopyReport,
	progress ProgressFunc,
) error {
	total, err := store.countRows(ctx, target, IDField+` != ""`)
	if err != nil {
		return err
	}

	progress.report(VerifyPhaseExtraRows, 0, total)

	return store.iterateBatch(
		ctx,
		target,
		IDField+` != ""`,
		[]string{IDField},
		copyMaxIDBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			ids := make([]string, 0, resultSet.ResultCount)
			for rowIndex := range resultSet.ResultCount {
				id, err := requiredString(resultSet, IDField, rowIndex)
				if err != nil {
					return err
				}

				ids = append(ids, id)
			}

			report.TargetRows += int64(len(ids))
			present, err := store.inner.client.Get(
				ctx,
				milvusclient.NewQueryOption(source).WithIDs(primaryKeyColumn(IDField, ids)).
					WithOutputFields(
						IDField,
					).
					WithConsistencyLevel(
						entity.ClStrong,
					),
			)
			if err != nil {
				return WrapError(ctx, err, "read source IDs of "+source)
			}

			found := make(map[string]struct{}, present.ResultCount)
			for rowIndex := range present.ResultCount {
				id, idErr := requiredString(present, IDField, rowIndex)
				if idErr != nil {
					return idErr
				}

				found[id] = struct{}{}
			}

			for _, id := range ids {
				if _, exists := found[id]; !exists {
					report.ExtraCount++
					report.Extra = appendSample(report.Extra, id)
				}
			}

			progress.report(VerifyPhaseExtraRows, report.TargetRows, total)

			return nil
		},
	)
}

// countUnreferencedVectors counts the target vectors and the vectors that no
// target row references. It reads the vector key of every occurrence row once
// into a set of SHA-256 digests, then reads every vector key once and checks it
// against that set.
func (store *SharedStore) countUnreferencedVectors(
	ctx context.Context,
	target string,
	report *CopyReport,
	progress ProgressFunc,
) error {
	vectors := VectorCollectionName(target)
	referenceTotal, err := store.countRows(ctx, target, IDField+` != ""`)
	if err != nil {
		return err
	}

	vectorTotal, err := store.countRows(ctx, vectors, VectorKeyField+` != ""`)
	if err != nil {
		return err
	}

	referenced := map[[sha256.Size]byte]struct{}{}
	var referenceRows int64
	progress.report(VerifyPhaseReferences, 0, referenceTotal)
	err = store.iterateBatch(
		ctx,
		target,
		IDField+` != ""`,
		[]string{VectorKeyField},
		copyMaxIDBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			referenceRows += int64(resultSet.ResultCount)
			for rowIndex := range resultSet.ResultCount {
				key, keyErr := requiredString(resultSet, VectorKeyField, rowIndex)
				if keyErr != nil {
					return keyErr
				}

				digest, digestErr := vectorKeyDigest(key)
				if digestErr != nil {
					return digestErr
				}

				referenced[digest] = struct{}{}
			}

			progress.report(VerifyPhaseReferences, referenceRows, referenceTotal)

			return nil
		},
	)
	if err != nil {
		return err
	}

	progress.report(VerifyPhaseVectors, 0, vectorTotal)

	return store.iterateBatch(
		ctx,
		vectors,
		VectorKeyField+` != ""`,
		[]string{VectorKeyField},
		copyMaxIDBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			for rowIndex := range resultSet.ResultCount {
				key, keyErr := requiredString(resultSet, VectorKeyField, rowIndex)
				if keyErr != nil {
					return keyErr
				}

				digest, digestErr := vectorKeyDigest(key)
				if digestErr != nil {
					return digestErr
				}

				report.TargetVectors++
				if _, found := referenced[digest]; !found {
					report.UnreferencedVectors++
				}
			}

			progress.report(VerifyPhaseVectors, report.TargetVectors, vectorTotal)

			return nil
		},
	)
}

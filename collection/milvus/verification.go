package milvus

import (
	"context"
	"log/slog"
	"strings"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/milvusclient"
	"goodkind.io/lm-semantic-search/collection"
)

// VerifyCopy compares the shared target with the single-collection source row
// by row.
//
// It checks every column, the content hash null state, the embedding
// model, the vector key, and the exact vector bytes, then lists target rows the
// source lacks and target vectors that no row references.
// progress receives the rows each verification phase has processed after each
// page.
//
// For example:
//
//	report, err := store.VerifyCopy(ctx, source, target, declaration, progress)
//	if err != nil {
//		return err
//	}
//	fmt.Println(report.MissingCount, report.MismatchedCount) // 0 0 when identical
func (store *SharedStore) VerifyCopy(
	ctx context.Context,
	source string,
	target string,
	declaration collection.Declaration,
	progress ProgressFunc,
) (CopyReport, error) {
	report := CopyReport{
		SourceRows:          0,
		TargetRows:          0,
		TargetVectors:       0,
		MissingCount:        0,
		Missing:             nil,
		MismatchedCount:     0,
		Mismatched:          nil,
		ExtraCount:          0,
		Extra:               nil,
		DanglingCount:       0,
		UnreferencedVectors: 0,
	}
	if err := store.requireDeclarationCovers(ctx, source, declaration); err != nil {
		return report, err
	}

	sourceTotal, err := store.countRows(ctx, source, IDField+` != ""`)
	if err != nil {
		return report, err
	}

	progress.report(VerifyPhaseRows, 0, sourceTotal)
	err = store.iterateBatch(
		ctx,
		source,
		IDField+` != ""`,
		copyOutputFields(declaration, true, false),
		copyBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			sourceRows, err := readStoredRows(resultSet, declaration, true, false)
			if err != nil {
				return err
			}

			report.SourceRows += int64(len(sourceRows))
			if err := store.compareCopyPage(
				ctx,
				target,
				declaration,
				sourceRows,
				&report,
			); err != nil {
				return err
			}

			progress.report(VerifyPhaseRows, report.SourceRows, sourceTotal)

			return nil
		},
	)
	if err != nil {
		return report, err
	}

	if err := store.countExtraRows(ctx, source, target, &report, progress); err != nil {
		return report, err
	}

	if err := store.countUnreferencedVectors(ctx, target, &report, progress); err != nil {
		return report, err
	}

	slog.InfoContext(
		ctx,
		"collection.shared_copy_verified",
		"source",
		source,
		"target",
		target,
		"source_rows",
		report.SourceRows,
		"target_rows",
		report.TargetRows,
		"target_vectors",
		report.TargetVectors,
		"missing",
		report.MissingCount,
		"mismatched",
		report.MismatchedCount,
		"extra",
		report.ExtraCount,
		"dangling",
		report.DanglingCount,
		"unreferenced_vectors",
		report.UnreferencedVectors,
	)

	return report, nil
}

func (store *SharedStore) compareCopyPage(
	ctx context.Context,
	target string,
	declaration collection.Declaration,
	sourceRows []storedRow,
	report *CopyReport,
) error {
	differences, err := store.copyPageDifferences(ctx, target, declaration, sourceRows)
	if err != nil {
		return err
	}

	for _, row := range differences.missing {
		report.MissingCount++
		report.Missing = appendSample(report.Missing, row.row.ID)
	}

	for _, row := range differences.mismatched {
		report.MismatchedCount++
		report.Mismatched = appendSample(report.Mismatched, row.row.ID)
	}

	report.DanglingCount += differences.dangling

	return nil
}

// pageDifferences stores source rows from one page that the target lacks or
// stores with a different value. It also counts target rows on that page that
// reference a vector the vector collection lacks.
type pageDifferences struct {
	missing    []storedRow
	mismatched []storedRow
	dangling   int64
}

// copyPageDifferences reads the target rows with the source page's IDs and
// their vectors, then compares them with the source rows.
func (store *SharedStore) copyPageDifferences(
	ctx context.Context,
	target string,
	declaration collection.Declaration,
	sourceRows []storedRow,
) (pageDifferences, error) {
	differences := pageDifferences{missing: nil, mismatched: nil, dangling: 0}

	ids := make([]string, 0, len(sourceRows))
	for _, row := range sourceRows {
		ids = append(ids, row.row.ID)
	}

	resultSet, err := store.inner.client.Get(
		ctx,
		milvusclient.NewQueryOption(target).WithIDs(primaryKeyColumn(IDField, ids)).
			WithOutputFields(
				copyOutputFields(declaration, false, true)...,
			).
			WithConsistencyLevel(
				entity.ClStrong,
			),
	)
	if err != nil {
		return differences, WrapError(ctx, err, "read copied rows of "+target)
	}

	targetRows, err := readStoredRows(resultSet, declaration, false, true)
	if err != nil {
		return differences, err
	}

	byID := make(map[string]storedRow, len(targetRows))
	keySet := map[string]struct{}{}

	for _, row := range targetRows {
		byID[row.row.ID] = row
		keySet[row.vectorKey] = struct{}{}
	}

	vectorByKey, err := store.vectorsByKey(ctx, VectorCollectionName(target), sortedKeys(keySet))
	if err != nil {
		return differences, err
	}

	for _, sourceRow := range sourceRows {
		targetRow, found := byID[sourceRow.row.ID]
		if !found {
			differences.missing = append(differences.missing, sourceRow)

			continue
		}

		targetVector, found := vectorByKey[targetRow.vectorKey]
		if !found {
			differences.dangling++
		}

		if !found || !sameStoredRow(sourceRow, targetRow, targetVector, declaration) {
			differences.mismatched = append(differences.mismatched, sourceRow)
		}
	}

	return differences, nil
}

// ReconcileResult counts the rows one [SharedStore.ReconcileCopy] read and the
// differences it repaired. The counts cover every row without a sample limit.
type ReconcileResult struct {
	SourceRows          int64
	TargetRows          int64
	Missing             int64
	Mismatched          int64
	Dangling            int64
	Extra               int64
	UnreferencedVectors int64
}

// Repaired returns the number of differences that ReconcileCopy repaired.
//
// The number is the sum of Missing, Mismatched, Extra, and
// UnreferencedVectors.
//
// For example:
//
//	repaired := result.Repaired()
//	fmt.Println(repaired) // 0 when source and target match
func (result ReconcileResult) Repaired() int64 {
	return result.Missing + result.Mismatched + result.Extra + result.UnreferencedVectors
}

// ReconcileCopy makes the shared target equal to the single-collection source
// in three passes.
//
// The first pass compares every source page with the target
// as [SharedStore.VerifyCopy] does, then writes each missing or different row
// with its exact vector bytes. The second pass removes target rows that the
// source lacks. The third pass removes vectors that target rows do not
// reference. ReconcileCopy never changes the source. After each page, progress
// receives the number of rows that the current pass has processed.
// Run [SharedStore.VerifyCopy] afterwards to confirm equality.
//
// For example:
//
//	result, err := store.ReconcileCopy(ctx, source, target, declaration, progress)
//	if err != nil {
//		return err
//	}
//	fmt.Println(result.Repaired()) // total missing, mismatched, extra, and unreferenced rows repaired
func (store *SharedStore) ReconcileCopy(
	ctx context.Context,
	source string,
	target string,
	declaration collection.Declaration,
	progress ProgressFunc,
) (ReconcileResult, error) {
	result := ReconcileResult{
		SourceRows:          0,
		TargetRows:          0,
		Missing:             0,
		Mismatched:          0,
		Dangling:            0,
		Extra:               0,
		UnreferencedVectors: 0,
	}
	if err := store.requireDeclarationCovers(ctx, source, declaration); err != nil {
		return result, err
	}

	occurrences := strings.TrimSpace(target)
	sourceTotal, err := store.countRows(ctx, source, IDField+` != ""`)
	if err != nil {
		return result, err
	}

	progress.report(ReconcilePhaseRows, 0, sourceTotal)
	err = store.iterateBatch(
		ctx,
		source,
		IDField+` != ""`,
		copyOutputFields(declaration, true, false),
		copyBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			err := store.reconcileCopyPage(ctx, occurrences, declaration, resultSet, &result)
			if err != nil {
				return err
			}

			progress.report(ReconcilePhaseRows, min(result.SourceRows, sourceTotal), sourceTotal)

			return nil
		},
	)
	if err != nil {
		return result, err
	}

	if err := store.removeExtraRows(ctx, source, occurrences, &result, progress); err != nil {
		return result, err
	}

	result.UnreferencedVectors, err = store.removeUnreferencedVectors(
		ctx,
		occurrences,
		func(done int64, total int64) {
			progress.report(ReconcilePhaseVectors, done, total)
		},
	)
	if err != nil {
		return result, err
	}

	slog.InfoContext(
		ctx,
		"collection.shared_copy_reconciled",
		"source",
		source,
		"target",
		occurrences,
		"source_rows",
		result.SourceRows,
		"target_rows",
		result.TargetRows,
		"missing",
		result.Missing,
		"mismatched",
		result.Mismatched,
		"dangling",
		result.Dangling,
		"extra",
		result.Extra,
		"unreferenced_vectors",
		result.UnreferencedVectors,
	)

	return result, nil
}

func (store *SharedStore) reconcileCopyPage(
	ctx context.Context,
	target string,
	declaration collection.Declaration,
	resultSet milvusclient.ResultSet,
	result *ReconcileResult,
) error {
	sourceRows, err := readStoredRows(resultSet, declaration, true, false)
	if err != nil {
		return err
	}

	differences, err := store.copyPageDifferences(ctx, target, declaration, sourceRows)
	if err != nil {
		return err
	}

	rewrite := make([]storedRow, 0, len(differences.missing)+len(differences.mismatched))
	rewrite = append(rewrite, differences.missing...)
	rewrite = append(rewrite, differences.mismatched...)

	err = store.writeStoredRows(ctx, target, declaration, rewrite)
	if err != nil {
		return err
	}

	result.SourceRows += int64(len(sourceRows))
	result.Missing += int64(len(differences.missing))
	result.Mismatched += int64(len(differences.mismatched))
	result.Dangling += differences.dangling

	return nil
}

// removeExtraRows reads every target page and removes each row on that page
// with an ID the source does not store.
func (store *SharedStore) removeExtraRows(
	ctx context.Context,
	source string,
	target string,
	result *ReconcileResult,
	progress ProgressFunc,
) error {
	total, err := store.countRows(ctx, target, IDField+` != ""`)
	if err != nil {
		return err
	}

	progress.report(ReconcilePhaseExtraRows, 0, total)

	return store.iterateBatch(
		ctx,
		target,
		IDField+` != ""`,
		[]string{IDField},
		copyMaxIDBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			ids, err := pageIDs(resultSet)
			if err != nil {
				return err
			}

			extra, err := store.idsAbsentFrom(ctx, source, ids)
			if err != nil {
				return err
			}

			if len(extra) > 0 {
				if _, err := store.RemoveOccurrences(ctx, target, extra); err != nil {
					return err
				}
			}

			result.TargetRows += int64(len(ids))
			result.Extra += int64(len(extra))
			progress.report(ReconcilePhaseExtraRows, min(result.TargetRows, total), total)

			return nil
		},
	)
}

// pageIDs reads the primary key of each row in one result page.
func pageIDs(resultSet milvusclient.ResultSet) ([]string, error) {
	ids := make([]string, 0, resultSet.ResultCount)
	for rowIndex := range resultSet.ResultCount {
		id, err := requiredString(resultSet, IDField, rowIndex)
		if err != nil {
			return nil, err
		}

		ids = append(ids, id)
	}

	return ids, nil
}

// idsAbsentFrom returns the input IDs that the collection does not store, in
// input order.
func (store *SharedStore) idsAbsentFrom(
	ctx context.Context,
	collectionName string,
	ids []string,
) ([]string, error) {
	present, err := store.inner.client.Get(
		ctx,
		milvusclient.NewQueryOption(collectionName).WithIDs(primaryKeyColumn(IDField, ids)).
			WithOutputFields(
				IDField,
			).
			WithConsistencyLevel(
				entity.ClStrong,
			),
	)
	if err != nil {
		return nil, WrapError(ctx, err, "read source IDs of "+collectionName)
	}

	found := make(map[string]struct{}, present.ResultCount)
	for rowIndex := range present.ResultCount {
		id, idErr := requiredString(present, IDField, rowIndex)
		if idErr != nil {
			return nil, idErr
		}

		found[id] = struct{}{}
	}

	absent := make([]string, 0)

	for _, id := range ids {
		if _, exists := found[id]; !exists {
			absent = append(absent, id)
		}
	}

	return absent, nil
}

// sameStoredRow reports whether a copied occurrence row and its vector store
// exactly the values of the source row.
func sameStoredRow(
	source storedRow,
	target storedRow,
	targetVector []float32,
	declaration collection.Declaration,
) bool {
	sourceKey := VectorKey(source.row.Vector)
	if target.vectorKey != sourceKey || VectorKey(targetVector) != sourceKey {
		return false
	}

	left := source.row
	right := target.row
	if left.Content != right.Content || left.RelativePath != right.RelativePath ||
		left.StartLine != right.StartLine ||
		left.EndLine != right.EndLine ||
		left.FileExtension != right.FileExtension ||
		left.Metadata != right.Metadata ||
		left.SplitPart != right.SplitPart ||
		left.SplitPartRecorded != right.SplitPartRecorded {
		return false
	}

	if source.contentHash != target.contentHash || source.contentHashSet != target.contentHashSet ||
		source.embeddingModel != target.embeddingModel || source.embeddingModelSet != target.embeddingModelSet {
		return false
	}

	for _, declared := range declaration.Scalars {
		if left.Scalars[declared.Name] != right.Scalars[declared.Name] {
			return false
		}
	}

	return true
}

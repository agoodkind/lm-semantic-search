package milvus

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"log/slog"
	"strings"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/milvusclient"
	"goodkind.io/lm-semantic-search/collection"
)

const (
	// copyBatchSize bounds the source rows one copy page reads and writes.
	copyBatchSize = 256
	// copyReportSampleLimit bounds the row IDs a copy report lists per class.
	copyReportSampleLimit = 100
	// copyMaxIDBatchSize sets the page size for reads that return only IDs or vector keys.
	copyMaxIDBatchSize = 16_384
)

// CopyReport contains the result of [SharedStore.VerifyCopy]. Each count covers
// every row, and each ID list keeps at most copyReportSampleLimit IDs as a
// diagnostic sample. [SharedStore.ReconcileCopy] repairs every difference
// without using those lists.
type CopyReport struct {
	SourceRows          int64
	TargetRows          int64
	TargetVectors       int64
	MissingCount        int64
	Missing             []string
	MismatchedCount     int64
	Mismatched          []string
	ExtraCount          int64
	Extra               []string
	DanglingCount       int64
	UnreferencedVectors int64
}

// Equal reports whether the target stores every source row with every field
// and the exact vector bytes, stores no other row, and stores no vector that no
// row references.
func (report CopyReport) Equal() bool {
	return report.MissingCount == 0 && report.MismatchedCount == 0 && report.ExtraCount == 0 &&
		report.DanglingCount == 0 && report.UnreferencedVectors == 0 && report.SourceRows == report.TargetRows
}

func appendSample(sample []string, id string) []string {
	if len(sample) >= copyReportSampleLimit {
		return sample
	}

	return append(sample, id)
}

// storedRow is one stored row with every column a copy preserves: the row
// columns, the content hash and the embedding model with their null states,
// and the vector key of a shared occurrence row.
type storedRow struct {
	row               collection.Row
	contentHash       string
	contentHashSet    bool
	embeddingModel    string
	embeddingModelSet bool
	vectorKey         string
}

func copyOutputFields(declaration collection.Declaration, withVector bool, withKey bool) []string {
	fields := []string{
		IDField,
		ContentField,
		RelativePathField,
		StartLineField,
		EndLineField,
		FileExtensionField,
		MetadataField,
		SplitPartField,
		ContentHashField,
		EmbeddingModelField,
	}
	if withVector {
		fields = append(fields, DenseVectorField)
	}

	if withKey {
		fields = append(fields, VectorKeyField)
	}

	for _, declared := range declaration.Scalars {
		fields = append(fields, declared.Name)
	}

	return fields
}

// nullableStringAt reads a nullable string column and its null state. A missing
// column reads as null.
func nullableStringAt(valueColumn column.Column, rowIndex int) (string, bool, error) {
	if valueColumn == nil {
		return "", false, nil
	}

	isNull, err := valueColumn.IsNull(rowIndex)
	if err != nil {
		return "", false, rowReadError(valueColumn.Name(), rowIndex, err)
	}

	if isNull {
		return "", false, nil
	}

	value, err := valueColumn.GetAsString(rowIndex)
	if err != nil {
		return "", false, rowReadError(valueColumn.Name(), rowIndex, err)
	}

	return value, true, nil
}

func requiredString(resultSet milvusclient.ResultSet, field string, rowIndex int) (string, error) {
	valueColumn := resultSet.GetColumn(field)
	if valueColumn == nil {
		return "", collection.ErrSearchResultIncomplete
	}

	value, err := valueColumn.GetAsString(rowIndex)
	if err != nil {
		return "", rowReadError(field, rowIndex, err)
	}

	return value, nil
}

func requiredInt64(resultSet milvusclient.ResultSet, field string, rowIndex int) (int64, error) {
	valueColumn := resultSet.GetColumn(field)
	if valueColumn == nil {
		return 0, collection.ErrSearchResultIncomplete
	}

	value, err := valueColumn.GetAsInt64(rowIndex)
	if err != nil {
		return 0, rowReadError(field, rowIndex, err)
	}

	return value, nil
}

// readStoredRows decodes every row of one result page.
func readStoredRows(
	resultSet milvusclient.ResultSet,
	declaration collection.Declaration,
	withVector bool,
	withKey bool,
) ([]storedRow, error) {
	rows := make([]storedRow, 0, resultSet.ResultCount)
	for rowIndex := range resultSet.ResultCount {
		row, err := readStoredRow(resultSet, declaration, withVector, withKey, rowIndex)
		if err != nil {
			return nil, err
		}

		rows = append(rows, row)
	}

	return rows, nil
}

func readStoredRow(
	resultSet milvusclient.ResultSet,
	declaration collection.Declaration,
	withVector bool,
	withKey bool,
	rowIndex int,
) (storedRow, error) {
	stored := storedRow{
		row: collection.Row{
			ID:                "",
			Content:           "",
			RelativePath:      "",
			StartLine:         0,
			EndLine:           0,
			FileExtension:     "",
			Metadata:          "",
			SplitPart:         0,
			SplitPartRecorded: false,
			Vector:            nil,
			Scalars:           make(map[string]collection.ScalarValue, len(declaration.Scalars)),
		},
		contentHash:       "",
		contentHashSet:    false,
		embeddingModel:    "",
		embeddingModelSet: false,
		vectorKey:         "",
	}
	var err error

	for field, target := range map[string]*string{
		IDField:            &stored.row.ID,
		ContentField:       &stored.row.Content,
		RelativePathField:  &stored.row.RelativePath,
		FileExtensionField: &stored.row.FileExtension,
		MetadataField:      &stored.row.Metadata,
	} {
		if *target, err = requiredString(resultSet, field, rowIndex); err != nil {
			return stored, err
		}
	}

	startLine, err := requiredInt64(resultSet, StartLineField, rowIndex)
	if err != nil {
		return stored, err
	}

	endLine, err := requiredInt64(resultSet, EndLineField, rowIndex)
	if err != nil {
		return stored, err
	}

	stored.row.StartLine = SafeInt32(startLine)
	stored.row.EndLine = SafeInt32(endLine)
	if stored.row.SplitPart, stored.row.SplitPartRecorded, err = SplitPartAt(
		resultSet.GetColumn(SplitPartField),
		rowIndex,
	); err != nil {
		return stored, err
	}

	if stored.contentHash, stored.contentHashSet, err = nullableStringAt(
		resultSet.GetColumn(ContentHashField),
		rowIndex,
	); err != nil {
		return stored, err
	}

	if stored.embeddingModel, stored.embeddingModelSet, err = nullableStringAt(
		resultSet.GetColumn(EmbeddingModelField),
		rowIndex,
	); err != nil {
		return stored, err
	}

	if withVector {
		vectorColumn := resultSet.GetColumn(DenseVectorField)
		if vectorColumn == nil {
			return stored, collection.ErrSearchResultIncomplete
		}

		if stored.row.Vector, err = VectorAt(vectorColumn, rowIndex); err != nil {
			return stored, err
		}
	}

	if withKey {
		if stored.vectorKey, err = requiredString(resultSet, VectorKeyField, rowIndex); err != nil {
			return stored, err
		}
	}

	for _, declared := range declaration.Scalars {
		value, valueErr := ScalarValueAt(resultSet.GetColumn(declared.Name), declared, rowIndex)
		if valueErr != nil {
			return stored, valueErr
		}

		stored.row.Scalars[declared.Name] = value
	}

	return stored, nil
}

// writeStoredRows writes copied rows with the identity each source row stores.
func (store *SharedStore) writeStoredRows(
	ctx context.Context,
	target string,
	declaration collection.Declaration,
	rows []storedRow,
) error {
	if len(rows) == 0 {
		return nil
	}

	plain := make([]collection.Row, 0, len(rows))

	identity := rowIdentity{
		contentHashes:     make([]string, 0, len(rows)),
		contentHashSet:    make([]bool, 0, len(rows)),
		embeddingModels:   make([]string, 0, len(rows)),
		embeddingModelSet: make([]bool, 0, len(rows)),
	}
	for _, row := range rows {
		plain = append(plain, row.row)
		identity.contentHashes = append(identity.contentHashes, row.contentHash)
		identity.contentHashSet = append(identity.contentHashSet, row.contentHashSet)
		identity.embeddingModels = append(identity.embeddingModels, row.embeddingModel)
		identity.embeddingModelSet = append(identity.embeddingModelSet, row.embeddingModelSet)
	}

	store.write.Lock()
	defer store.write.Unlock()

	return store.writeRows(ctx, target, declaration, plain, identity)
}

// requireDeclarationCovers fails when the source stores a scalar column that
// the declaration does not list. A copy reads and compares only declared
// columns.
func (store *SharedStore) requireDeclarationCovers(
	ctx context.Context,
	source string,
	declaration collection.Declaration,
) error {
	stored, err := store.storedDeclaration(ctx, source, declaration.ItemIDColumn)
	if err != nil {
		return err
	}

	declared := make(map[string]struct{}, len(declaration.Scalars))
	for _, scalar := range declaration.Scalars {
		declared[scalar.Name] = struct{}{}
	}

	for _, scalar := range stored.Scalars {
		if _, found := declared[scalar.Name]; !found {
			err := fmt.Errorf(
				"copy from %s: the declaration does not declare source column %s",
				source,
				scalar.Name,
			)
			slog.ErrorContext(
				ctx,
				"collection.shared_copy_declaration_incomplete",
				"source",
				source,
				"err",
				err,
			)

			return err
		}
	}

	return nil
}

// CopyFrom copies every row of the single-collection source into the shared
// target. It keeps each row's ID, every column, the content hash with its null
// state, the embedding model, and the exact vector bytes. It never embeds. A
// repeated copy rewrites the same rows. progress receives the rows each phase
// has processed after each page.
func (store *SharedStore) CopyFrom(
	ctx context.Context,
	source string,
	target string,
	declaration collection.Declaration,
	progress ProgressFunc,
) (CopyResult, error) {
	return store.CopyFromAfter(ctx, source, target, declaration, "", progress)
}

// CopyResult counts the rows one copy wrote: every copied occurrence row, and
// the vector rows the copy wrote because the target did not store them with
// their exact superset.
type CopyResult struct {
	Occurrences    int64
	VectorsWritten int64
}

// CopyFromAfter copies source rows with primary keys after afterID in VarChar
// string order. An empty afterID copies every row, like [SharedStore.CopyFrom].
//
// The first pass writes each occurrence row after afterID. The second pass
// reads every source row's vector, including vectors that an earlier stopped
// copy omitted for rows at or below afterID. It writes each distinct vector
// once with every occurrence that references it, unless the vector row
// already stores that complete set.
//
// A source row added after an earlier pass can have an ID at or below
// afterID. CopyFromAfter does not copy that row. [SharedStore.ReconcileCopy]
// copies it.
func (store *SharedStore) CopyFromAfter(
	ctx context.Context,
	source string,
	target string,
	declaration collection.Declaration,
	afterID string,
	progress ProgressFunc,
) (CopyResult, error) {
	result := CopyResult{Occurrences: 0, VectorsWritten: 0}
	if err := store.requireDeclarationCovers(ctx, source, declaration); err != nil {
		return result, err
	}

	expression := IDField + ` != ""`
	if afterID != "" {
		expression = IDField + ` > "` + collection.EscapeString(afterID) + `"`
	}

	occurrences := strings.TrimSpace(target)
	copyTotal, err := store.countRows(ctx, source, expression)
	if err != nil {
		return result, err
	}

	progress.report(CopyPhaseOccurrences, 0, copyTotal)
	err = store.iterateBatch(
		ctx,
		source,
		expression,
		copyOutputFields(declaration, true, false),
		copyBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			rows, err := readStoredRows(resultSet, declaration, true, false)
			if err != nil {
				return err
			}

			if err := store.writeStoredOccurrences(
				ctx,
				occurrences,
				declaration,
				rows,
			); err != nil {
				return err
			}

			result.Occurrences += int64(len(rows))
			progress.report(CopyPhaseOccurrences, result.Occurrences, copyTotal)

			return nil
		},
	)
	if err != nil {
		return result, err
	}

	result.VectorsWritten, err = store.writeCopiedVectors(
		ctx,
		source,
		occurrences,
		declaration.Scalars,
		IDField+` != ""`,
		progress,
	)
	slog.InfoContext(
		ctx,
		"collection.shared_copy_vectors_written",
		"target",
		occurrences,
		"occurrences",
		result.Occurrences,
		"vectors_written",
		result.VectorsWritten,
	)

	return result, err
}

// writeStoredOccurrences writes the occurrence rows of copied rows with the
// identity each source row stores. It does not write vector rows.
func (store *SharedStore) writeStoredOccurrences(
	ctx context.Context,
	occurrences string,
	declaration collection.Declaration,
	rows []storedRow,
) error {
	if len(rows) == 0 {
		return nil
	}

	plain := make([]collection.Row, 0, len(rows))
	keys := make([]string, 0, len(rows))

	identity := rowIdentity{
		contentHashes:     make([]string, 0, len(rows)),
		contentHashSet:    make([]bool, 0, len(rows)),
		embeddingModels:   make([]string, 0, len(rows)),
		embeddingModelSet: make([]bool, 0, len(rows)),
	}
	for _, row := range rows {
		plain = append(plain, row.row)
		keys = append(keys, VectorKey(row.row.Vector))
		identity.contentHashes = append(identity.contentHashes, row.contentHash)
		identity.contentHashSet = append(identity.contentHashSet, row.contentHashSet)
		identity.embeddingModels = append(identity.embeddingModels, row.embeddingModel)
		identity.embeddingModelSet = append(identity.embeddingModelSet, row.embeddingModelSet)
	}

	store.write.Lock()
	defer store.write.Unlock()

	for start := 0; start < len(plain); start += sharedWriteBatchSize {
		end := min(start+sharedWriteBatchSize, len(plain))
		option, err := buildOccurrenceWriteOption(
			ctx,
			occurrences,
			plain[start:end],
			keys[start:end],
			declaration.Scalars,
			identity.slice(start, end),
		)
		if err != nil {
			return err
		}

		if _, err := store.inner.client.Upsert(ctx, option); err != nil {
			return WrapError(ctx, err, "upsert Milvus occurrences into "+occurrences)
		}
	}

	return nil
}

// writeCopiedVectors reads the vectors of the source rows an expression
// matches and writes each distinct vector once into the vector collection of
// occurrences, with the superset of every stored occurrence that references
// it. It skips a vector row that already stores that superset and returns the
// number of written vector rows.
func (store *SharedStore) writeCopiedVectors(
	ctx context.Context,
	source string,
	occurrences string,
	scalars []collection.ScalarColumn,
	expression string,
	progress ProgressFunc,
) (int64, error) {
	vectors := VectorCollectionName(occurrences)
	total, err := store.countRows(ctx, source, expression)
	if err != nil {
		return 0, err
	}

	progress.report(CopyPhaseVectors, 0, total)
	var scanned int64
	// done stores the SHA-256 digest of each finished vector key instead of
	// its 64-character hex string.
	done := map[[sha256.Size]byte]struct{}{}
	var written int64
	err = store.iterateBatch(
		ctx,
		source,
		expression,
		[]string{IDField, DenseVectorField},
		copyBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			vectorColumn := resultSet.GetColumn(DenseVectorField)
			if vectorColumn == nil {
				return collection.ErrSearchResultIncomplete
			}

			scanned += int64(resultSet.ResultCount)
			records := map[string]*vectorRecord{}
			dimension := 0

			for rowIndex := range resultSet.ResultCount {
				vector, err := VectorAt(vectorColumn, rowIndex)
				if err != nil {
					return err
				}

				key := VectorKey(vector)
				digest, err := vectorKeyDigest(key)
				if err != nil {
					return err
				}

				if _, finished := done[digest]; finished {
					continue
				}

				done[digest] = struct{}{}
				dimension = len(vector)
				records[key] = newVectorRecord(key, vector, scalars)
			}

			if len(records) > 0 {
				pageWritten, err := store.writeExactVectors(
					ctx,
					occurrences,
					vectors,
					dimension,
					scalars,
					records,
				)
				written += pageWritten
				if err != nil {
					return err
				}
			}

			progress.report(CopyPhaseVectors, scanned, total)

			return nil
		},
	)

	return written, err
}

// vectorKeyDigest decodes a hex vector key into its SHA-256 digest bytes.
func vectorKeyDigest(key string) ([sha256.Size]byte, error) {
	var digest [sha256.Size]byte
	decoded, err := hex.DecodeString(key)
	if err != nil || len(decoded) != sha256.Size {
		return digest, fmt.Errorf("vector key %q is not a hex SHA-256 digest", key)
	}

	copy(digest[:], decoded)

	return digest, nil
}

// writeExactVectors fills records with the superset of every stored occurrence
// that references each record and writes the records that the vector
// collection does not already store with that superset.
func (store *SharedStore) writeExactVectors(
	ctx context.Context,
	occurrences string,
	vectors string,
	dimension int,
	scalars []collection.ScalarColumn,
	records map[string]*vectorRecord,
) (int64, error) {
	store.write.Lock()
	defer store.write.Unlock()
	keys := sortedRecordKeys(records)
	outputFields := []string{VectorKeyField}

	for _, declared := range scalars {
		outputFields = append(outputFields, declared.Name)
	}

	err := store.iterate(
		ctx,
		occurrences,
		vectorKeysExpression(keys),
		outputFields,
		func(resultSet milvusclient.ResultSet) error {
			return addOccurrenceCells(resultSet, scalars, records)
		},
	)
	if err != nil {
		return 0, err
	}

	stored, err := store.storedSupersets(ctx, vectors, scalars, keys)
	if err != nil {
		return 0, err
	}

	ordered := make([]*vectorRecord, 0, len(records))

	for _, key := range keys {
		if storedRecord, found := stored[key]; found && storedRecord.equalRecord(records[key]) {
			continue
		}

		ordered = append(ordered, records[key])
	}

	for start := 0; start < len(ordered); start += sharedWriteBatchSize {
		batch := ordered[start:min(start+sharedWriteBatchSize, len(ordered))]
		option, err := vectorUpsertOption(vectors, dimension, scalars, batch)
		if err != nil {
			return 0, err
		}

		if _, err := store.inner.client.Upsert(ctx, option); err != nil {
			return 0, WrapError(ctx, err, "upsert Milvus vectors into "+vectors)
		}
	}

	return int64(len(ordered)), nil
}

// MaxOccurrenceID scans every primary key of the shared occurrence collection
// and returns the largest one in string order, the order
// [SharedStore.CopyFromAfter] uses. It returns an empty string for an empty
// collection, and CopyFromAfter copies every row after an empty string.
func (store *SharedStore) MaxOccurrenceID(ctx context.Context, target string) (string, error) {
	largest := ""
	err := store.iterateBatch(
		ctx,
		strings.TrimSpace(target),
		IDField+` != ""`,
		[]string{IDField},
		copyMaxIDBatchSize,
		func(resultSet milvusclient.ResultSet) error {
			for rowIndex := range resultSet.ResultCount {
				id, err := requiredString(resultSet, IDField, rowIndex)
				if err != nil {
					return err
				}

				if id > largest {
					largest = id
				}
			}

			return nil
		},
	)

	return largest, err
}

// CopyIDs copies the source rows with the given IDs into the shared target, the
// same way [SharedStore.CopyFrom] copies every row.
func (store *SharedStore) CopyIDs(
	ctx context.Context,
	source string,
	target string,
	declaration collection.Declaration,
	ids []string,
) error {
	for start := 0; start < len(ids); start += copyBatchSize {
		batch := ids[start:min(start+copyBatchSize, len(ids))]
		resultSet, err := store.inner.client.Get(
			ctx,
			milvusclient.NewQueryOption(source).WithIDs(primaryKeyColumn(IDField, batch)).
				WithOutputFields(
					copyOutputFields(declaration, true, false)...,
				).
				WithConsistencyLevel(
					entity.ClStrong,
				),
		)
		if err != nil {
			return WrapError(ctx, err, "read copy rows of "+source)
		}

		rows, err := readStoredRows(resultSet, declaration, true, false)
		if err != nil {
			return err
		}

		if err := store.writeStoredRows(ctx, target, declaration, rows); err != nil {
			return err
		}
	}

	return nil
}

// RemoveOccurrences deletes the shared occurrence rows with the given IDs and
// every vector that no remaining row references.
func (store *SharedStore) RemoveOccurrences(
	ctx context.Context,
	target string,
	ids []string,
) (int64, error) {
	expressions := make([]string, 0)

	for start := 0; start < len(ids); start += vectorKeyBatchSize {
		batch := ids[start:min(start+vectorKeyBatchSize, len(ids))]

		quoted := make([]string, 0, len(batch))
		for _, id := range batch {
			quoted = append(quoted, `"`+collection.EscapeString(id)+`"`)
		}

		expressions = append(expressions, IDField+" in ["+strings.Join(quoted, ", ")+"]")
	}

	store.write.Lock()
	defer store.write.Unlock()

	return store.deleteOccurrences(ctx, strings.TrimSpace(target), expressions)
}

// iterateBatch pages through every row an expression matches with strong
// consistency and the given page size.
func (store *SharedStore) iterateBatch(
	ctx context.Context,
	collectionName string,
	expression string,
	outputFields []string,
	batchSize int,
	page func(milvusclient.ResultSet) error,
) error {
	if batchSize <= 0 {
		return fmt.Errorf("iterate %s: batch size %d is not positive", collectionName, batchSize)
	}

	return store.iterateWithBatch(ctx, collectionName, expression, outputFields, batchSize, page)
}

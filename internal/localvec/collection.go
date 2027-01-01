package localvec

import (
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"goodkind.io/lm-semantic-search/indexmetrics"

	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
	"goodkind.io/lm-semantic-search/internal/vectorindex"
)

const (
	indexFileName    = "index.hnsw"
	metadataFileName = "metadata.jsonl"
)

type collection struct {
	journal    journal
	name       string
	path       string
	mutex      sync.RWMutex
	rows       []row
	reuseRows  map[string]int
	keys       *rowKeys
	staging    bool
	index      *vectorindex.Index
	dimensions int
	loaded     bool
	exists     bool
}

func newCollection(name string, path string) *collection {
	return &collection{
		journal:    journal{count: 0, bytes: 0},
		name:       name,
		path:       path,
		mutex:      sync.RWMutex{},
		rows:       nil,
		reuseRows:  nil,
		keys:       nil,
		staging:    false,
		index:      nil,
		dimensions: 0,
		loaded:     false,
		exists:     false,
	}
}

func buildReuseRowIndex(rows []row) map[string]int {
	reuseRows := make(map[string]int, len(rows))
	for rowIndex, candidate := range rows {
		key := candidate.ContentVectorKey
		if key == "" {
			key = semantic.ContentVectorKey(candidate.Content)
		}

		reuseRows[key] = rowIndex
	}

	return reuseRows
}

func (stored *collection) reuseVectorsForKeys(
	keys map[string]struct{},
) (map[string]model.ReuseVector, error) {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if err := stored.loadLocked(); err != nil {
		return nil, err
	}

	reuse := make(map[string]model.ReuseVector, len(keys))
	if !stored.exists {
		return reuse, nil
	}

	for key := range keys {
		rowIndex, found := stored.reuseRows[key]
		if !found {
			continue
		}

		reuse[key] = model.ReuseVector{
			Vector:           append([]float32(nil), stored.rows[rowIndex].Vector...),
			Origin:           model.ReuseOriginOther,
			SourceModelKnown: false,
		}
	}

	return reuse, nil
}

func (stored *collection) snapshot() ([]row, bool, error) {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if err := stored.loadLocked(); err != nil {
		return nil, false, err
	}

	return cloneRows(stored.rows), stored.exists, nil
}

func (stored *collection) rowCount() (int32, bool, error) {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if err := stored.loadLocked(); err != nil {
		return 0, false, err
	}

	return safeInt32(len(stored.rows)), stored.exists, nil
}

func (stored *collection) vectorCount() (int, bool, error) {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if err := stored.loadLocked(); err != nil {
		return 0, false, err
	}

	if !stored.exists {
		return 0, false, nil
	}

	return stored.index.Size(), true, nil
}

func (stored *collection) nearest(
	vector []float32,
	count int,
) ([]row, []float32, bool, error) {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if err := stored.loadLocked(); err != nil {
		return nil, nil, false, err
	}

	if !stored.exists {
		return nil, nil, false, nil
	}

	keys, distances, err := stored.index.Search(vector, count)
	if err != nil {
		slog.Error(
			"search local vector index failed",
			"collection",
			stored.name,
			"count",
			count,
			"err",
			err,
		)

		return nil, nil, true, fmt.Errorf(
			"search vector index for local vector collection %s: %w",
			stored.name,
			err,
		)
	}

	rowsByLabel := make(map[uint64]row, len(stored.rows))
	for _, candidate := range stored.rows {
		rowsByLabel[candidate.Label] = candidate
	}

	rows := make([]row, 0, len(keys))
	for _, key := range keys {
		candidate, found := rowsByLabel[key]
		if !found {
			return nil, nil, true, fmt.Errorf(
				"vector index returned unknown label %d for %s",
				key,
				stored.name,
			)
		}

		rows = append(rows, candidate)
	}

	return cloneRows(rows), append([]float32(nil), distances...), true, nil
}

func (stored *collection) mutate(
	removal semantic.Removal,
	added []row,
	requireExisting bool,
) error {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if err := stored.loadLocked(); err != nil {
		return err
	}

	if requireExisting && !stored.exists {
		return semantic.ErrCollectionMissing
	}

	if !stored.exists && len(added) == 0 {
		return nil
	}

	// A first build requests removal of each incoming path, even when
	// the collection does not contain that path yet.
	if stored.exists && len(stored.rows) > 0 && stored.canAppendLocked(removal, added) {
		if len(added) == 0 {
			return nil
		}

		return stored.appendLocked(added)
	}

	kept, _ := removeRows(stored.rows, removal)

	addedIDs := make(map[string]struct{}, len(added))
	for _, candidate := range added {
		addedIDs[candidate.ID] = struct{}{}
	}

	withoutReplaced := make([]row, 0, len(kept))
	for _, candidate := range kept {
		if _, found := addedIDs[candidate.ID]; found {
			continue
		}

		withoutReplaced = append(withoutReplaced, candidate)
	}

	rewritten := cloneRows(withoutReplaced)
	rewritten = append(rewritten, cloneRows(added)...)

	return stored.persistLocked(rewritten)
}

func (stored *collection) rewrite(
	requireExisting bool,
	transform func([]row) ([]row, error),
) error {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if err := stored.loadLocked(); err != nil {
		return err
	}

	if requireExisting && !stored.exists {
		return semantic.ErrCollectionMissing
	}

	if !stored.exists {
		return nil
	}

	rewritten, err := transform(cloneRows(stored.rows))
	if err != nil {
		return err
	}

	return stored.persistLocked(rewritten)
}

func (stored *collection) drop() error {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()
	if stored.index != nil {
		stored.index.Close()
		stored.index = nil
	}

	if err := os.RemoveAll(stored.path); err != nil {
		slog.Error(
			"remove local vector collection failed",
			"collection",
			stored.name,
			"path",
			stored.path,
			"err",
			err,
		)

		return fmt.Errorf("remove local vector collection %s: %w", stored.path, err)
	}

	stored.journal = journal{count: 0, bytes: 0}
	stored.rows = nil
	stored.reuseRows = nil
	stored.keys = nil
	stored.dimensions = 0
	stored.loaded = true
	stored.exists = false

	return nil
}

func (stored *collection) loadLocked() error {
	if stored.loaded {
		return nil
	}

	info, err := os.Stat(stored.path)
	if errors.Is(err, os.ErrNotExist) {
		stored.loaded = true
		stored.exists = false

		return nil
	}

	if err != nil {
		slog.Error("inspect local vector collection failed", "path", stored.path, "err", err)

		return fmt.Errorf("inspect local vector collection %s: %w", stored.path, err)
	}

	if !info.IsDir() {
		return fmt.Errorf("local vector collection %s is not a directory", stored.path)
	}

	rows, err := stored.readSnapshot()
	if err != nil {
		return err
	}

	dimensions, err := vectorDimensions(rows)
	if err != nil {
		return err
	}

	if dimensions == 0 {
		dimensions = 1
	}

	indexPath := filepath.Join(stored.path, indexFileName)
	vectorIndex, indexDimensions, err := readVectorIndex(stored.name, indexPath, rows, dimensions)
	if errors.Is(err, errIndexRowsMismatch) {
		slog.Warn(
			"rebuilding local vector index from the row file",
			"collection",
			stored.name,
			"rows",
			len(rows),
			"err",
			err,
		)
		vectorIndex, indexDimensions, err = stored.rebuildIndexLocked(rows, dimensions)
	}

	if err != nil {
		slog.Error(
			"load local vector index failed",
			"collection",
			stored.name,
			"path",
			indexPath,
			"err",
			err,
		)

		return err
	}

	stored.rows = rows
	stored.index = vectorIndex
	stored.dimensions = indexDimensions
	if err := stored.replay(); err != nil {
		stored.discardLoadedLocked()
		slog.Error("replay local vector journal failed", "collection", stored.name, "err", err)

		return fmt.Errorf("replay local vector journal: %w", err)
	}

	stored.reuseRows = buildReuseRowIndex(stored.rows)
	stored.exists = true
	stored.loaded = true

	return nil
}

func (stored *collection) readSnapshot() ([]row, error) {
	metadataPath, err := metadataPathFor(stored.path)
	if err != nil {
		return nil, err
	}

	rows, metadataExists, healed, err := readRows(metadataPath)
	if err != nil {
		return nil, err
	}

	if !metadataExists {
		return nil, journalError("missing collection metadata", os.ErrNotExist)
	}

	if err := assignLabels(rows); err != nil {
		return nil, err
	}

	if healed && filepath.Base(metadataPath) == snapshotName {
		return nil, errJournal
	}

	if healed {
		if err := rewriteRows(metadataPath, rows); err != nil {
			return nil, err
		}
	}

	return rows, nil
}

func readVectorIndex(
	collectionName string,
	indexPath string,
	rows []row,
	dimensions int,
) (*vectorindex.Index, int, error) {
	vectorIndex, err := vectorindex.Load(indexPath)
	if errors.Is(err, vectorindex.ErrFormat) && len(rows) > 0 {
		return nil, 0, fmt.Errorf(
			"local vector collection %s: %w: %w",
			collectionName,
			errIndexRowsMismatch,
			err,
		)
	}

	if err != nil {
		slog.Error(
			"load local vector index failed",
			"collection",
			collectionName,
			"path",
			indexPath,
			"err",
			err,
		)

		return nil, 0, fmt.Errorf("load local vector index %s: %w", indexPath, err)
	}

	indexDimensions := vectorIndex.Dimensions()
	if len(rows) > 0 && dimensions != indexDimensions {
		vectorIndex.Close()

		return nil, 0, fmt.Errorf(
			"local vector metadata has %d dimensions, index has %d",
			dimensions,
			indexDimensions,
		)
	}

	if err := validateVectorIndexRows(collectionName, rows, vectorIndex); err != nil {
		vectorIndex.Close()
		return nil, 0, err
	}

	return vectorIndex, indexDimensions, nil
}

func validateVectorIndexRows(
	collectionName string,
	rows []row,
	vectorIndex *vectorindex.Index,
) error {
	if size := vectorIndex.Size(); size != len(rows) {
		slog.Warn(
			"local vector index size differs from the row file",
			"collection",
			collectionName,
			"rows",
			len(rows),
			"indexed",
			size,
		)

		return fmt.Errorf(
			"local vector collection %s has %d metadata rows and %d indexed vectors: %w",
			collectionName,
			len(rows),
			size,
			errIndexRowsMismatch,
		)
	}

	for _, candidate := range rows {
		if !vectorIndex.Contains(candidate.Label) {
			slog.Warn(
				"local vector index lacks a row label",
				"collection",
				collectionName,
				"label",
				candidate.Label,
			)

			return fmt.Errorf(
				"local vector index %s is missing label %d: %w",
				collectionName,
				candidate.Label,
				errIndexRowsMismatch,
			)
		}
	}

	return nil
}

func (stored *collection) persistLocked(rows []row) error {
	rewritten := cloneRows(rows)
	if err := assignLabels(rewritten); err != nil {
		return err
	}

	sort.Slice(
		rewritten,
		func(left int, right int) bool {
			return rewritten[left].Label < rewritten[right].Label
		},
	)
	dimensions, err := vectorDimensions(rewritten)
	if err != nil {
		return err
	}

	if dimensions == 0 {
		dimensions = stored.dimensions
	}

	if dimensions == 0 {
		return errors.New("cannot persist an empty local vector collection without dimensions")
	}

	vectorIndex, err := stored.updateGraph(rewritten, dimensions)
	if err != nil {
		slog.Error("build local vector index failed", "collection", stored.name, "err", err)

		return err
	}

	if err := stored.saveChanges(rewritten, vectorIndex); err != nil {
		if stored.index != vectorIndex {
			vectorIndex.Close()
		}

		stored.discardLoadedLocked()

		return err
	}

	if stored.index != nil && stored.index != vectorIndex {
		stored.index.Close()
	}

	stored.rows = rewritten
	stored.reuseRows = buildReuseRowIndex(rewritten)
	stored.keys = nil
	stored.index = vectorIndex
	stored.dimensions = dimensions
	stored.exists = true
	stored.loaded = true

	return nil
}

func (stored *collection) compact(rewritten []row, vectorIndex *vectorindex.Index) error {
	endrewrite := indexmetrics.Start("local.rewrite", "rows", len(rewritten))
	tempPath, err := writeCollectionDirectory(stored.path, rewritten, vectorIndex)
	endrewrite()
	if err != nil {
		slog.Error(
			"write local vector collection failed",
			"collection",
			stored.name,
			"path",
			stored.path,
			"err",
			err,
		)

		return err
	}

	if err := syncDirectory(tempPath); err != nil {
		_ = os.RemoveAll(tempPath)

		return err
	}

	if err := replaceCollectionDirectory(tempPath, stored.path); err != nil {
		_ = os.RemoveAll(tempPath)
		slog.Error(
			"replace local vector collection failed",
			"collection",
			stored.name,
			"path",
			stored.path,
			"err",
			err,
		)

		return err
	}

	stored.journal = journal{count: 0, bytes: 0}

	return syncDirectory(filepath.Dir(stored.path))
}

func buildVectorIndex(rows []row, dimensions int) (*vectorindex.Index, error) {
	vectorIndex, err := vectorindex.New(dimensions)
	if err != nil {
		slog.Error("create vector index failed", "dimensions", dimensions, "err", err)
		return nil, fmt.Errorf("create vector index for local vectors: %w", err)
	}

	for _, candidate := range rows {
		if err := vectorIndex.Add(candidate.Label, candidate.Vector); err != nil {
			vectorIndex.Close()
			slog.Error(
				"add local vector to vector index failed",
				"row_id",
				candidate.ID,
				"label",
				candidate.Label,
				"err",
				err,
			)

			return nil, fmt.Errorf("add local vector row %s to vector index: %w", candidate.ID, err)
		}
	}

	return vectorIndex, nil
}

func writeCollectionDirectory(
	destination string,
	rows []row,
	vectorIndex *vectorindex.Index,
) (string, error) {
	parent := filepath.Dir(destination)
	tempPath, err := os.MkdirTemp(parent, "."+filepath.Base(destination)+".write-*")
	if err != nil {
		slog.Error("create local vector staging directory failed", "path", destination, "err", err)

		return "", fmt.Errorf("create local vector staging directory: %w", err)
	}

	removeTemp := true
	defer func() {
		if removeTemp {
			_ = os.RemoveAll(tempPath)
		}
	}()
	indexPath := filepath.Join(tempPath, indexFileName)
	if err := vectorIndex.Save(indexPath); err != nil {
		slog.Error("save local vector index failed", "path", indexPath, "err", err)
		return "", fmt.Errorf("save local vector index %s: %w", indexPath, err)
	}

	if err := os.Chmod(indexPath, 0o600); err != nil {
		slog.Error("set local vector index permissions failed", "path", indexPath, "err", err)
		return "", fmt.Errorf("set local vector index permissions: %w", err)
	}

	if err := rewriteRows(filepath.Join(tempPath, metadataFileName), rows); err != nil {
		return "", err
	}

	removeTemp = false

	return tempPath, nil
}

func replaceCollectionDirectory(source string, destination string) error {
	if err := recoverCollectionDirectory(destination); err != nil {
		return err
	}

	_, err := os.Stat(destination)
	if errors.Is(err, os.ErrNotExist) {
		if renameErr := os.Rename(source, destination); renameErr != nil {
			slog.Error(
				"install local vector collection failed",
				"source",
				source,
				"destination",
				destination,
				"err",
				renameErr,
			)

			return fmt.Errorf("install local vector collection %s: %w", destination, renameErr)
		}

		return nil
	}

	if err != nil {
		slog.Error(
			"inspect local vector collection before replacement failed",
			"path",
			destination,
			"err",
			err,
		)

		return fmt.Errorf("inspect local vector collection %s: %w", destination, err)
	}

	backupPath := destination + backupCollectionSuffix
	if err := os.Rename(destination, backupPath); err != nil {
		slog.Error(
			"backup local vector collection failed",
			"source",
			destination,
			"destination",
			backupPath,
			"err",
			err,
		)

		return fmt.Errorf("backup local vector collection %s: %w", destination, err)
	}

	if err := os.Rename(source, destination); err != nil {
		if rollbackErr := os.Rename(backupPath, destination); rollbackErr != nil {
			combinedErr := fmt.Errorf(
				"install local vector collection: %w; rollback failed: %w",
				err,
				rollbackErr,
			)
			slog.Error(
				"install and rollback local vector collection failed",
				"source",
				source,
				"destination",
				destination,
				"backup",
				backupPath,
				"install_err",
				err,
				"rollback_err",
				rollbackErr,
				"err",
				combinedErr,
			)

			return combinedErr
		}

		slog.Error(
			"install local vector collection failed",
			"source",
			source,
			"destination",
			destination,
			"err",
			err,
		)

		return fmt.Errorf("install local vector collection %s: %w", destination, err)
	}

	if err := syncDirectory(filepath.Dir(destination)); err != nil {
		return err
	}

	if err := os.RemoveAll(backupPath); err != nil {
		slog.Warn("remove local vector backup directory failed", "path", backupPath, "err", err)
	}

	return nil
}

func recoverCollectionDirectory(collectionPath string) error {
	collectionInfo, collectionErr := os.Stat(collectionPath)
	if collectionErr != nil && !errors.Is(collectionErr, os.ErrNotExist) {
		slog.Error(
			"inspect local vector collection for recovery failed",
			"path",
			collectionPath,
			"err",
			collectionErr,
		)

		return fmt.Errorf(
			"inspect local vector collection %s for recovery: %w",
			collectionPath,
			collectionErr,
		)
	}

	backupPath := collectionPath + backupCollectionSuffix
	backupInfo, backupErr := os.Stat(backupPath)
	if errors.Is(backupErr, os.ErrNotExist) {
		return nil
	}

	if backupErr != nil {
		slog.Error(
			"inspect local vector collection backup failed",
			"path",
			backupPath,
			"err",
			backupErr,
		)

		return fmt.Errorf("inspect local vector collection backup %s: %w", backupPath, backupErr)
	}

	if !backupInfo.IsDir() {
		return fmt.Errorf("local vector collection backup %s is not a directory", backupPath)
	}

	if errors.Is(collectionErr, os.ErrNotExist) {
		if err := os.Rename(backupPath, collectionPath); err != nil {
			slog.Error(
				"restore local vector collection backup failed",
				"source",
				backupPath,
				"destination",
				collectionPath,
				"err",
				err,
			)

			return fmt.Errorf("restore local vector collection backup %s: %w", backupPath, err)
		}

		return nil
	}

	if !collectionInfo.IsDir() {
		return fmt.Errorf("local vector collection %s is not a directory", collectionPath)
	}

	if err := os.RemoveAll(backupPath); err != nil {
		slog.Error(
			"remove stale local vector collection backup failed",
			"path",
			backupPath,
			"err",
			err,
		)

		return fmt.Errorf("remove stale local vector collection backup %s: %w", backupPath, err)
	}

	return nil
}

func removeRows(rows []row, removal semantic.Removal) ([]row, bool) {
	if removal.Empty() {
		return cloneRows(rows), false
	}

	paths := make(map[string]struct{}, len(removal.Paths))
	for _, relativePath := range removal.Paths {
		paths[relativePath] = struct{}{}
	}

	itemIDs := make(map[string]struct{}, len(removal.ItemIDs))
	for _, itemID := range removal.ItemIDs {
		itemIDs[itemID] = struct{}{}
	}

	kept := make([]row, 0, len(rows))
	removed := false

	for _, stored := range rows {
		if _, found := paths[stored.RelativePath]; found {
			removed = true
			continue
		}

		if itemValue, present := stored.itemID(removal.ItemColumn); present {
			if _, found := itemIDs[itemValue]; found {
				removed = true
				continue
			}
		}

		kept = append(kept, stored)
	}

	return kept, removed
}

func safeInt32(value int) int32 {
	if value > math.MaxInt32 {
		return math.MaxInt32
	}

	if value < math.MinInt32 {
		return math.MinInt32
	}

	return int32(value)
}

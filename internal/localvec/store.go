// Package localvec provides the embedded vector store for the offline profile.
package localvec

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	lmcollection "goodkind.io/lm-semantic-search/collection"
	"goodkind.io/lm-semantic-search/embedding"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/embeddingprovider"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

const (
	collectionHashLength      = 16
	stagingCollectionSuffix   = ".staging"
	backupCollectionSuffix    = ".backup"
	conversationPathPrefix    = "chat:///"
	localCollectionNamePrefix = "local_code_chunks_"
)

var errEmbeddingProviderUnconfigured = errors.New(
	"local vector store embedding provider is not configured",
)

// Store is the embedded vector store used by the offline profile.
type Store struct {
	cfg      config.Config
	root     string
	embedder embedding.Provider
	// providerSource supplies the provider for each embedding operation when set.
	providerSource ProviderSource
	mutex          sync.RWMutex
	collections    map[string]*collection
	available      bool
	// declaredScalars maps a generic document collection name to the scalar
	// columns of its saved declaration. See RecordCollectionDeclaration.
	declaredScalars sync.Map
}

// New constructs an embedded vector store.
func New(ctx context.Context, cfg config.Config) (*Store, error) {
	var provider embedding.Provider
	if cfg.EmbeddingProvider != model.EmbeddingProviderNone {
		configuredProvider, err := embeddingprovider.New(ctx, cfg)
		if err != nil {
			slog.ErrorContext(
				ctx,
				"create local vector embedding provider failed",
				"provider",
				cfg.EmbeddingProvider,
				"err",
				err,
			)

			return nil, fmt.Errorf("create local vector embedding provider: %w", err)
		}

		provider = configuredProvider
	}

	return newStoreWithProvider(cfg, provider)
}

// ProviderSource supplies embedding providers for local vector operations.
type ProviderSource interface {
	ProviderName() model.EmbeddingProvider
	Provider(ctx context.Context) (embedding.Provider, error)
}

// NewWithProviderSource creates a store that requests its provider on each
// embedding operation.
func NewWithProviderSource(cfg config.Config, source ProviderSource) (*Store, error) {
	store, err := newStoreWithProvider(cfg, nil)
	if err != nil {
		return nil, err
	}

	store.providerSource = source

	return store, nil
}

func newStoreWithProvider(
	cfg config.Config,
	provider embedding.Provider,
) (*Store, error) {
	return newStoreAtRoot(cfg, filepath.Join(cfg.StateRoot, "localvec"), provider)
}

func newStoreAtRoot(
	cfg config.Config,
	root string,
	provider embedding.Provider,
) (*Store, error) {
	if err := os.MkdirAll(root, 0o700); err != nil {
		slog.Error("create local vector store directory failed", "path", root, "err", err)
		return nil, fmt.Errorf("create local vector store directory %s: %w", root, err)
	}

	store := &Store{
		cfg:             cfg,
		root:            root,
		embedder:        provider,
		providerSource:  nil,
		mutex:           sync.RWMutex{},
		collections:     make(map[string]*collection),
		available:       true,
		declaredScalars: sync.Map{},
	}
	if err := store.recoverCollectionBackups(); err != nil {
		return nil, err
	}

	return store, nil
}

// BackendName names this store for any surface reporting which backend is in
// use, so the answer comes from the store that exists rather than the setting
// that asked for one.
func (store *Store) BackendName() model.VectorBackend {
	return config.IndexBackendLocal
}

// EmbeddingProviderName is what this store's embedder calls itself. A store
// constructed with no embedder reports none rather than naming one, because an
// absent embedder is a fact a caller needs and a guessed name would hide it.
func (store *Store) EmbeddingProviderName() model.EmbeddingProvider {
	if store.providerSource != nil {
		return store.providerSource.ProviderName()
	}

	if store.embedder == nil {
		return model.EmbeddingProviderNone
	}

	return store.embedder.ProviderName()
}

// Available reports whether the embedded vector store can serve requests.
func (store *Store) Available() bool {
	return store != nil && store.available
}

// Degraded treats the embedded vector store as required for the offline profile.
func (store *Store) Degraded() bool {
	return !store.Available()
}

// AcquireCollection protects a local index without loading it.
func (store *Store) AcquireCollection(
	ctx context.Context,
	name string,
) (semantic.CollectionLease, error) {
	lease, err := store.pin(ctx, name, false)
	if err != nil {
		return nil, err
	}

	return lease, nil
}

// CollectionName returns the local collection name for a codebase path.
func (store *Store) CollectionName(codebasePath string) string {
	if collectionID, found := strings.CutPrefix(codebasePath, conversationPathPrefix); found {
		return store.ConversationCollectionName(collectionID)
	}

	resolvedPath := codebasePath
	absolutePath, err := filepath.Abs(codebasePath)
	if err == nil {
		resolvedPath = absolutePath
	}

	evaluatedPath, err := filepath.EvalSymlinks(resolvedPath)
	if err == nil {
		resolvedPath = evaluatedPath
	}

	sum := sha256.Sum256([]byte(resolvedPath))
	pathHash := hex.EncodeToString(sum[:])[:collectionHashLength]

	return localCollectionNamePrefix + pathHash
}

// ConversationCollectionName returns the collection name for a conversation collection.
func (store *Store) ConversationCollectionName(collectionID string) string {
	return lmcollection.DocumentName(collectionID)
}

// Count returns the number of stored chunks for a codebase.
func (store *Store) Count(_ context.Context, codebasePath string) (int32, error) {
	stored, err := store.collectionForName(store.CollectionName(codebasePath), false)
	if err != nil {
		return 0, err
	}

	count, exists, err := stored.rowCount()
	if err != nil {
		return 0, err
	}

	if !exists {
		return 0, semantic.ErrCollectionMissing
	}

	return count, nil
}

// ListCollections returns the stored collection names.
func (store *Store) ListCollections(ctx context.Context) ([]string, error) {
	entries, err := os.ReadDir(store.root)
	if err != nil {
		slog.ErrorContext(
			ctx,
			"list local vector collections failed",
			"path",
			store.root,
			"err",
			err,
		)

		return nil, fmt.Errorf("list local vector collections in %s: %w", store.root, err)
	}

	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}

		name := entry.Name()
		if strings.HasPrefix(name, ".") ||
			strings.HasSuffix(name, stagingCollectionSuffix) ||
			strings.HasSuffix(name, backupCollectionSuffix) {
			continue
		}

		if validateCollectionName(name) != nil {
			continue
		}

		metadataPath, pathErr := metadataPathFor(filepath.Join(store.root, name))
		if pathErr != nil {
			return nil, pathErr
		}

		if _, statErr := os.Stat(metadataPath); statErr != nil {
			continue
		}

		names = append(names, name)
	}

	sort.Strings(names)

	return names, nil
}

func (store *Store) recoverCollectionBackups() error {
	entries, err := os.ReadDir(store.root)
	if err != nil {
		slog.Error("inspect local vector collection backups failed", "path", store.root, "err", err)

		return fmt.Errorf("inspect local vector collection backups in %s: %w", store.root, err)
	}

	for _, entry := range entries {
		if !entry.IsDir() || !strings.HasSuffix(entry.Name(), backupCollectionSuffix) {
			continue
		}

		pathName := strings.TrimSuffix(entry.Name(), backupCollectionSuffix)
		collectionName := strings.TrimSuffix(pathName, stagingCollectionSuffix)
		if validateCollectionName(collectionName) != nil {
			continue
		}

		if err := recoverCollectionDirectory(filepath.Join(store.root, pathName)); err != nil {
			return err
		}
	}

	return nil
}

// DescribeScalarColumns reports the declared scalar columns of a stored local
// collection. exists is false when the collection is absent. The local row
// format has no schema. A collection with a recorded declaration reports the
// columns of that declaration. Every other existing local collection reports
// no scalar columns.
func (store *Store) DescribeScalarColumns(
	ctx context.Context,
	collectionName string,
) ([]lmcollection.ScalarColumn, bool, error) {
	facts, err := store.InspectCollection(ctx, collectionName)
	if err != nil {
		return nil, false, err
	}

	if !facts.Exists {
		return nil, false, nil
	}

	if declared, found := store.recordedScalars(collectionName); found {
		return declared, true, nil
	}

	return nil, true, nil
}

// HasCollectionForPath reports whether a codebase has a stored collection.
func (store *Store) HasCollectionForPath(
	ctx context.Context,
	codebasePath string,
) (bool, error) {
	facts, err := store.InspectCollection(ctx, store.CollectionName(codebasePath))
	if err != nil {
		return false, err
	}

	return facts.Exists, nil
}

// ProbeHealth checks whether the embedded vector store is reachable right now by
// reading its root directory, the resource every collection read and write goes
// through. The daemon treats a nil return as proof the store answered and clears
// a recorded store outage on it, so returning nil unconditionally would make the
// probe evidence-free and hand back the same false recovery the caller's own
// availability latch used to give.
func (store *Store) ProbeHealth(ctx context.Context) error {
	if !store.Available() {
		return semantic.ErrUnavailable
	}

	if _, err := os.ReadDir(store.root); err != nil {
		slog.ErrorContext(ctx, "probe local vector store failed", "path", store.root, "err", err)
		return fmt.Errorf("probe local vector store %s: %w", store.root, err)
	}

	return nil
}

// Drop removes a live collection.
func (store *Store) Drop(_ context.Context, codebasePath string) error {
	return store.dropCollection(store.CollectionName(codebasePath), false)
}

// DropStaging removes a staging collection.
func (store *Store) DropStaging(_ context.Context, codebasePath string) error {
	return store.dropCollection(store.CollectionName(codebasePath), true)
}

// EnsureMmapEnabledAllCollections applies store maintenance to all collections.
func (store *Store) EnsureMmapEnabledAllCollections(context.Context) {}

// BackfillConversationCollectionsOnce applies conversation collection maintenance.
func (store *Store) BackfillConversationCollectionsOnce(context.Context) {}

func (store *Store) collectionForName(
	collectionName string,
	staging bool,
) (*collection, error) {
	if err := validateCollectionName(collectionName); err != nil {
		return nil, err
	}

	key := collectionName
	pathName := collectionName
	if staging {
		key += "\x00staging"
		pathName += stagingCollectionSuffix
	}

	store.mutex.RLock()
	stored := store.collections[key]
	store.mutex.RUnlock()
	if stored != nil {
		return stored, nil
	}

	store.mutex.Lock()
	defer store.mutex.Unlock()
	if stored = store.collections[key]; stored != nil {
		return stored, nil
	}

	collectionPath := filepath.Join(store.root, pathName)
	if err := recoverCollectionDirectory(collectionPath); err != nil {
		return nil, err
	}

	stored = newCollection(collectionName, collectionPath)
	stored.staging = staging
	store.collections[key] = stored

	return stored, nil
}

func (store *Store) dropCollection(collectionName string, staging bool) error {
	stored, err := store.collectionForName(collectionName, staging)
	if err != nil {
		return err
	}

	if err := stored.drop(); err != nil {
		return err
	}

	key := collectionName
	if staging {
		key += "\x00staging"
	}

	store.mutex.Lock()
	stored.mutex.Lock()
	if store.collections[key] == stored && stored.pins == 0 {
		delete(store.collections, key)
	}

	stored.mutex.Unlock()
	store.mutex.Unlock()

	return nil
}

func (store *Store) embeddingProvider(ctx context.Context) (embedding.Provider, error) {
	if store.providerSource != nil {
		provider, err := store.providerSource.Provider(ctx)
		if err != nil {
			slog.WarnContext(ctx, "localvec.embedding_provider.unavailable", "err", err)
			return nil, fmt.Errorf("provider source returned no embedding provider: %w", err)
		}

		return provider, nil
	}

	if store.embedder == nil {
		return nil, errEmbeddingProviderUnconfigured
	}

	return store.embedder, nil
}

func validateCollectionName(collectionName string) error {
	if collectionName == "" {
		return errors.New("local vector collection name is required")
	}

	for _, character := range collectionName {
		if character >= 'a' && character <= 'z' {
			continue
		}

		if character >= 'A' && character <= 'Z' {
			continue
		}

		if character >= '0' && character <= '9' {
			continue
		}

		if character == '_' || character == '-' {
			continue
		}

		return fmt.Errorf("invalid local vector collection name %q", collectionName)
	}

	return nil
}

func operationContextError(ctx context.Context, operation string) error {
	err := ctx.Err()
	if err == nil {
		return nil
	}

	slog.WarnContext(ctx, "local vector operation canceled", "operation", operation, "err", err)

	return fmt.Errorf("%s: %w", operation, err)
}

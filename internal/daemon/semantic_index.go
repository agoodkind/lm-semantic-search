package daemon

import (
	"context"

	"goodkind.io/lm-semantic-search/collection"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/semantic"
)

// semanticReader is the read-only slice of the embedding-and-vector-store
// surface the manager queries.
type semanticReader interface {
	Available() bool
	semanticResidencyReader
	CollectionName(codebasePath string) string
	Search(
		ctx context.Context,
		codebasePath string,
		query string,
		limit int32,
		extensionFilter []string,
		relativePathPrefix string,
	) ([]model.StoredChunk, error)
	Count(ctx context.Context, codebasePath string) (int32, error)
	semanticCollectionInspector
	HasCollectionForPath(ctx context.Context, codebasePath string) (bool, error)
	HasStaging(ctx context.Context, codebasePath string) (bool, error)
}

type semanticResidencyReader interface {
	PrepareCollection(ctx context.Context, collectionName string) error
	AcquireCollection(ctx context.Context, collectionName string) (semantic.CollectionLease, error)
}

type semanticCollectionInspector interface {
	ListCollections(ctx context.Context) ([]string, error)
	InspectCollection(ctx context.Context, collectionName string) (semantic.CollectionFacts, error)
	// DescribeScalarColumns reports the declared scalar columns of a stored
	// collection. exists is false when the collection is absent.
	DescribeScalarColumns(
		ctx context.Context,
		collectionName string,
	) (columns []collection.ScalarColumn, exists bool, err error)
}

// semanticHealthReader probes whether search can serve a query, both globally
// (store reachability) and per-path (the queried collection's load state).
type semanticHealthReader interface {
	// Degraded reports whether a required backend is unavailable. An
	// intentionally unconfigured backend returns false.
	Degraded() bool
	// ProbeHealth actively checks that the store is reachable now, returning an
	// adapterr-classified error when it is not. It is the global shared-dependency
	// probe for surfaces without a single path.
	ProbeHealth(ctx context.Context) error
	// ObserveCollection returns readiness and, only when ready, the row count
	// from one protected observation. It never starts a collection load.
	ObserveCollection(
		ctx context.Context,
		codebasePath string,
	) (semantic.CollectionObservation, error)
	// CollectionState is retained for callers that need only existence and loaded
	// state. New status surfaces use ObserveCollection.
	CollectionState(ctx context.Context, codebasePath string) (exists bool, loaded bool, err error)
}

// semanticReuseLoader is the slice that reads already-embedded vectors back
// out of collections so a build or reindex can skip the embedder for chunks
// whose content is unchanged.
type semanticReuseLoader interface {
	LoadReuseVectors(
		ctx context.Context,
		collectionNames []string,
	) (map[string]model.ReuseVector, error)
	LoadReuseVectorsForPath(
		ctx context.Context,
		collectionName string,
		relativePath string,
	) (map[string]model.ReuseVector, error)
	LoadReuseVectorsForContents(
		ctx context.Context,
		collectionName string,
		chunks []model.StoredChunk,
	) (map[string]model.ReuseVector, error)
	LoadReuseVectorsForContentsInCollection(
		ctx context.Context,
		collectionName string,
		chunks []model.StoredChunk,
	) (map[string]model.ReuseVector, error)
	LoadReuseVectorsForContentsFrom(
		ctx context.Context,
		collectionNames []string,
		chunks []model.StoredChunk,
	) (map[string]model.ReuseVector, error)
}

// semanticWriter is the slice that mutates the live or staging collection.
type semanticWriter interface {
	PinStaging(ctx context.Context, codebasePath string) (semantic.CollectionPin, error)
	Reindex(
		ctx context.Context,
		codebasePath string,
		addedOrModifiedChunks []model.StoredChunk,
		removal semantic.Removal,
		progress func(semantic.Progress),
		reuse map[string]model.ReuseVector,
		columnSet semantic.StoreColumnSet,
	) error
	StageReindex(
		ctx context.Context,
		codebasePath string,
		chunks []model.StoredChunk,
		removal semantic.Removal,
		progress func(semantic.Progress),
		reuse map[string]model.ReuseVector,
		columnSet semantic.StoreColumnSet,
	) error
	PromoteStaging(ctx context.Context, codebasePath string) error
	CopyChunks(ctx context.Context, codebasePath string, copies []semantic.ChunkCopy) ([]int, error)
	PruneToCurrent(ctx context.Context, codebasePath string, currentRelativePaths []string) error
}

// semanticDropper is the slice that removes collections.
type semanticDropper interface {
	Drop(ctx context.Context, codebasePath string) error
	DropStaging(ctx context.Context, codebasePath string) error
}

// semanticMaintainer runs background store-maintenance migrations that change
// collection storage layout in place without re-embedding. The daemon's periodic
// sync loop drives these; they are idempotent and safe to call every tick.
type semanticMaintainer interface {
	// EnsureMmapEnabledAllCollections applies the current mmap policy to every
	// collection, converging across ticks and skipping already-migrated ones.
	EnsureMmapEnabledAllCollections(ctx context.Context)
}

// semanticIdentity is how a backend names itself, so a surface reporting which
// store and embedder are in use asks the objects that exist rather than the
// configuration that requested them. The two can disagree, and only the objects
// know which one won.
type semanticIdentity interface {
	// BackendName is the vector store this backend is.
	BackendName() model.VectorBackend
	// EmbeddingProviderName is what the embedder this backend built calls
	// itself. It is [model.EmbeddingProviderNone] when no embedder was built,
	// which a backend that constructed none reports rather than guessing a name.
	EmbeddingProviderName() model.EmbeddingProvider
}

// semanticMaintenanceGate is how the manager tells a backend that the operator
// put the daemon in maintenance mode, so the backend refuses to start any new
// collection load until the mode is turned off.
type semanticMaintenanceGate interface {
	SetMaintenance(enabled bool)
}

// semanticIndex is the full embedding-and-vector-store surface the manager
// depends on. It exists so tests can substitute a fake for the Milvus-backed
// [semantic.Service]; the concrete service satisfies it. The method set is
// exactly what the daemon calls, no more.
type semanticIndex interface {
	semanticReader
	semanticHealthReader
	semanticReuseLoader
	semanticWriter
	semanticDropper
	semanticMaintainer
	semanticMaintenanceGate
	semanticIdentity
}

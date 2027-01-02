package semantic

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"goodkind.io/lm-semantic-search/internal/batchprogress"

	"goodkind.io/lm-semantic-search/indexmetrics"

	"goodkind.io/lm-semantic-search/embedding"
	"goodkind.io/lm-semantic-search/internal/adapterr"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/metrics"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/spans"
	"google.golang.org/grpc/peer"
)

// PinStaging protects a staging collection throughout one daemon build.
func (service *Service) PinStaging(
	ctx context.Context,
	codebasePath string,
) (CollectionPin, error) {
	peerInfo, _ := peer.FromContext(ctx)
	if err := ctx.Err(); err != nil {
		wrappedErr := fmt.Errorf("pin staging collection: %w", err)
		slog.WarnContext(
			ctx,
			"pin staging collection cancelled",
			"peer",
			peerInfo.String(),
			"error",
			wrappedErr,
		)

		return nil, wrappedErr
	}

	if !service.Available() {
		return nil, ErrUnavailable
	}

	return service.residency.Pin(stagingCollectionName(service.CollectionName(codebasePath)))
}

// StageReindex embeds chunks into the staging collection that PromoteStaging
// later swaps onto the live name. The daemon calls it once per file during a
// first index (and a forced rebuild), so the live collection a search reads is
// never a partially built one: it either holds the previous index or, after
// the swap, the complete new one. The staging collection is created lazily on
// the first inserted batch with the embedding dimension taken from the first
// returned vector, so the dimension is never guessed up front.
//
// removal drops the item's prior rows from staging first when staging already
// exists, which keeps a re-embedded item idempotent: if a crash lands between an
// item's insert and its checkpoint, the resumed run re-embeds that one item and
// its prior staging rows are removed before the fresh rows land. A nil chunk
// slice with an empty removal is a no-op.
func (service *Service) StageReindex(
	ctx context.Context,
	codebasePath string,
	chunks []model.StoredChunk,
	removal Removal,
	progress func(Progress),
	reuse map[string]model.ReuseVector,
	columnSet StoreColumnSet,
) (err error) {
	ctx, done := spans.Open(ctx, "semantic.stageReindex")
	defer done(&err)

	if !service.Available() {
		return nil
	}

	stagingName := stagingCollectionName(service.CollectionName(codebasePath))
	hasStaging, err := service.hasCollection(
		ctx,
		stagingName,
		"check staging collection "+stagingName,
	)
	if err != nil {
		return err
	}

	var lease CollectionLease
	if hasStaging && len(chunks) > 0 {
		if err := service.ensureCreatedCollectionMmapForWrite(ctx, stagingName); err != nil {
			return err
		}

		if err := service.PrepareCollection(ctx, stagingName); err != nil {
			return err
		}
	}

	if hasStaging {
		lease, err = service.AcquireCollection(ctx, stagingName)
		if err != nil {
			return err
		}
		defer lease.Release()
	}

	if hasStaging && !removal.Empty() {
		if err := service.deleteByRemoval(ctx, stagingName, removal); err != nil {
			return err
		}
	}

	if len(chunks) == 0 {
		return nil
	}

	chunks = service.guardrailExpand(ctx, codebasePath, chunks, "stage")

	return service.insertChunksBatched(
		ctx,
		stagingName,
		chunks,
		hasStaging,
		"Generating embeddings and writing to Milvus...",
		progress,
		reuse,
		columnSet,
	)
}

const recoveryCollectionSuffix = "_swap_previous"

func recoveryCollectionName(collectionName string) (string, error) {
	maxBase := maxCollectionNameLength - len(recoveryCollectionSuffix)
	if len(collectionName) > maxBase {
		return "", fmt.Errorf(
			"recovery collection name: live name length %d exceeds reversible limit %d",
			len(collectionName),
			maxBase,
		)
	}

	return collectionName + recoveryCollectionSuffix, nil
}

func isRecoveryCollection(collectionName string) bool {
	return strings.HasSuffix(collectionName, recoveryCollectionSuffix)
}

// PromoteStaging swaps the staging collection onto the live collection name
// while retaining the previous live collection until the replacement exists.
func (service *Service) PromoteStaging(ctx context.Context, codebasePath string) (err error) {
	ctx, done := spans.Open(ctx, "semantic.promoteStaging")
	defer done(&err)

	if !service.Available() {
		return nil
	}

	collectionName := service.CollectionName(codebasePath)
	recoveryName, err := recoveryCollectionName(collectionName)
	if err != nil {
		return err
	}

	stagingName := stagingCollectionName(collectionName)
	maintenance, err := service.residency.Maintain(ctx, collectionName, stagingName, recoveryName)
	if err != nil {
		return err
	}
	defer maintenance.ReleaseContext(ctx)

	hasRecovery, err := service.hasCollection(
		ctx,
		recoveryName,
		"check recovery collection "+recoveryName,
	)
	if err != nil {
		return err
	}

	if hasRecovery {
		if err := service.recoverPromotionNames(ctx, collectionName, recoveryName); err != nil {
			return err
		}
	}

	hasStaging, err := service.hasCollection(
		ctx,
		stagingName,
		"check staging collection "+stagingName,
	)
	if err != nil {
		return err
	}

	if !hasStaging {
		return ErrCollectionMissing
	}

	hasLive, err := service.hasCollection(
		ctx,
		collectionName,
		"check live collection "+collectionName,
	)
	if err != nil {
		return err
	}

	if hasLive {
		if err := service.renameCollection(ctx, collectionName, recoveryName); err != nil {
			return err
		}
	}

	if err := service.renameCollection(ctx, stagingName, collectionName); err != nil {
		if !hasLive {
			return err
		}

		restoreErr := service.renameCollection(ctx, recoveryName, collectionName)
		if restoreErr != nil {
			joinedErr := errors.Join(
				err,
				fmt.Errorf("restore prior live collection: %w", restoreErr),
			)
			slog.ErrorContext(ctx, "restore prior live collection failed", "error", joinedErr)

			return joinedErr
		}

		return err
	}

	if !hasLive {
		return nil
	}

	return service.dropIfExists(ctx, recoveryName)
}

// HasStaging reports whether a staging collection exists for the codebase.
// The daemon uses it on resume to decide whether a persisted checkpoint can be
// trusted: a checkpoint plus a present staging collection means the partial
// build survived, so embedded files are skipped; a missing staging collection
// means the partial build was lost, so the build restarts from the first file.
func (service *Service) HasStaging(ctx context.Context, codebasePath string) (bool, error) {
	if !service.Available() {
		return false, nil
	}

	stagingName := stagingCollectionName(service.CollectionName(codebasePath))
	hasStaging, err := service.hasCollection(
		ctx,
		stagingName,
		"check staging collection "+stagingName,
	)
	if err != nil {
		return false, err
	}

	return hasStaging, nil
}

// DropStaging removes any staging collection for the codebase. The daemon
// calls it before a fresh build so a stale partial staging from an abandoned
// run never contaminates the new one. Safe when no staging collection exists.
func (service *Service) DropStaging(ctx context.Context, codebasePath string) error {
	if !service.Available() {
		return nil
	}

	stagingName := stagingCollectionName(service.CollectionName(codebasePath))
	maintenance, err := service.residency.Maintain(ctx, stagingName)
	if err != nil {
		return err
	}
	defer maintenance.ReleaseContext(ctx)

	return service.dropIfExists(ctx, stagingName)
}

const (
	defaultEmbeddingBatchRows        = 32
	defaultEmbeddingBatchTokenBudget = 6000
)

// NewChunkPacker returns a packer that groups chunks under a row count and an
// estimated token budget, substituting the built-in defaults for either value
// when it is not positive. Both storage backends embed through the same
// split-and-retry loop, and that loop packs every round, so both need a packer
// built the same way.
func NewChunkPacker(batchRows int, tokenBudget int) ChunkPackFunc {
	if batchRows <= 0 {
		batchRows = defaultEmbeddingBatchRows
	}

	if tokenBudget <= 0 {
		tokenBudget = defaultEmbeddingBatchTokenBudget
	}

	return func(chunks []model.StoredChunk) [][]model.StoredChunk {
		return packChunksByEstimatedTokens(chunks, batchRows, tokenBudget, nil)
	}
}

// packForEmbedding groups chunks into embedding requests under the configured
// row ceiling and estimated-token budget. reuse is the same map embedChunkBatch
// consults, so the packer charges the token budget only for the chunks that will
// actually be sent to the embedder.
func (service *Service) packForEmbedding(
	chunks []model.StoredChunk,
	reuse map[string]model.ReuseVector,
) [][]model.StoredChunk {
	batchRows := service.cfg.EmbeddingBatchSize
	if batchRows <= 0 {
		batchRows = defaultEmbeddingBatchRows
	}

	tokenBudget := service.cfg.EmbeddingBatchTokenBudget
	if tokenBudget <= 0 {
		tokenBudget = defaultEmbeddingBatchTokenBudget
	}

	return packChunksByEstimatedTokens(chunks, batchRows, tokenBudget, reuse)
}

// insertChunksBatched packs embedding requests by row count and estimated
// tokens, then independently packs store inserts by estimated serialized bytes.
// When collectionReady is false the collection is created on the first batch
// using the dimension of the first returned vector, which is how both the
// staging build and an empty live collection learn their dimension without an
// up-front guess. The caller guarantees chunks is non-empty and already
// guardrail-expanded.
//
// The span bounds the whole embed-and-insert loop, so a reindex splits into its
// removal, guardrail, and write phases without any external measurement. The
// per-batch semantic.embedBatch and semantic.insertBatch spans nested inside it
// separate the embedder round trip from the Milvus write, and
// semantic.chunks_written closes the loop with the totals that make those
// durations a rate.
func (service *Service) insertChunksBatched(
	ctx context.Context,
	collectionName string,
	chunks []model.StoredChunk,
	collectionReady bool,
	phase string,
	progress func(Progress),
	reuse map[string]model.ReuseVector,
	columnSet StoreColumnSet,
) (err error) {
	ctx, done := spans.Open(ctx, "semantic.insertChunksBatched")
	defer done(&err)
	embeddingCalls := &embeddingCallCounter{completed: 0}
	ctx = context.WithValue(ctx, embeddingCallCounterKey{}, embeddingCalls)

	embeddingPacks := service.packForEmbedding(chunks, reuse)
	batchprogress.Plan(ctx, providerRequests(embeddingPacks, reuse))
	totalEmbeddingBatches := len(embeddingPacks)
	totalInsertBatches := 0
	current := initialInsertProgress(phase, totalEmbeddingBatches)
	defer recordWrite(time.Now(), &current, &err)
	var refusedEmptyInputs int32
	var newCollectionLease CollectionLease
	defer func() {
		if err != nil && progress != nil {
			current.EmbeddingCallsCompleted = embeddingCalls.completed
			progress(current)
		}
	}()
	defer func() {
		if newCollectionLease != nil {
			newCollectionLease.Release()
		}
	}()

	for embeddingBatchIndex, embeddingBatch := range embeddingPacks {
		embedded, err := service.embedChunkBatch(ctx, embeddingBatch, reuse)
		if err != nil {
			return err
		}

		prepared, err := service.prepareEmbeddedBatch(
			ctx,
			collectionName,
			embeddingBatch,
			embedded,
			reuse,
		)
		if err != nil {
			return err
		}

		refusedEmptyInputs += prepared.refused
		current.ChunksDropped += prepared.dropped

		writeResult, writeErr := service.writeEmbeddedChunkBatch(
			ctx,
			collectionName,
			prepared.chunks,
			prepared.vectors,
			prepared.models,
			prepared.catalog,
			collectionReady,
			columnSet,
		)
		if writeResult.lease != nil {
			newCollectionLease = writeResult.lease
		}

		totalInsertBatches += writeResult.insertBatches
		current.CollectionRowsWritten += writeResult.writtenRows
		current.ChunksProcessed = current.CollectionRowsWritten
		if writeErr != nil {
			return writeErr
		}

		collectionReady = writeResult.collectionReady
		current.EmbeddingBatchesCompleted = safeInt32FromInt(embeddingBatchIndex + 1)
		current.EmbeddingCallsCompleted = embeddingCalls.completed
		current.OverallPercent = 90 + (float64(
			embeddingBatchIndex+1,
		)/float64(totalEmbeddingBatches))*10
		if writeResult.writtenRows > 0 {
			current.ChunksReused += safeInt32FromInt(embedded.reused)
			current.ReuseSources = current.ReuseSources.Add(embedded.reuseSources)
			current.ChunksEmbedded += safeInt32FromInt(len(prepared.chunks) - embedded.reused)
		}

		if progress != nil {
			progress(current)
		}
	}

	logEmbedRunExceptions(ctx, collectionName, current.ChunksDropped, refusedEmptyInputs)
	logChunksWritten(ctx, collectionName, totalInsertBatches, current)

	return nil
}

func recordWrite(started time.Time, current *Progress, err *error) {
	indexmetrics.Write(
		"milvus",
		started,
		int(current.CollectionRowsWritten),
		int(current.ChunksEmbedded),
		int(current.ChunksReused),
		int(current.ChunksDropped),
		*err,
	)
}

func logChunksWritten(
	ctx context.Context,
	collectionName string,
	totalInsertBatches int,
	current Progress,
) {
	slog.InfoContext(
		ctx,
		"semantic.chunks_written",
		"collection",
		collectionName,
		"embedding_batches",
		current.EmbeddingBatchesTotal,
		"insert_batches",
		totalInsertBatches,
		"chunks",
		current.CollectionRowsWritten,
		"embedded",
		current.ChunksEmbedded,
		"reused",
		current.ChunksReused,
		"reused_from_catalog",
		current.ReuseSources.Catalog,
		"reused_from_main_checkout",
		current.ReuseSources.MainCheckout,
	)
}

type preparedEmbeddedBatch struct {
	chunks  []model.StoredChunk
	vectors [][]float32
	models  []string
	catalog reuseCatalogVectors
	refused int32
	dropped int32
}

func (service *Service) prepareEmbeddedBatch(
	ctx context.Context,
	collectionName string,
	embeddingBatch []model.StoredChunk,
	embedded chunkBatchEmbedding,
	reuse map[string]model.ReuseVector,
) (preparedEmbeddedBatch, error) {
	var refused, droppedCount int32
	keptChunks, keptVectors := filterEmbeddedChunks(embeddingBatch, embedded.vectors)
	keptModels := embeddedRowModels(embedded)
	catalogVectors := newlyEmbeddedReuseCatalog(keptChunks, keptVectors, reuse)

	if emptyRefused := collectEmptyRefusedChunks(embeddingBatch, embedded); len(emptyRefused) > 0 {
		logEmptyContentRefused(ctx, collectionName, emptyRefused)
		refused = safeInt32FromInt(len(emptyRefused))
	}

	// A reused chunk never reaches the embedder, so it cannot be refused and
	// cannot enter this retry queue. The chunks-only constructor therefore
	// correctly charges every retry input against the token budget.
	oversized := collectOversizedChunks(embeddingBatch, embedded)
	if len(oversized) > 0 {
		retryChunks, retryVectors, dropped, retryErr := EmbedChunksSplittingOversize(
			ctx,
			oversized,
			config.ActiveEmbedTokenLimit(service.cfg),
			NewChunkPacker(service.cfg.EmbeddingBatchSize, service.cfg.EmbeddingBatchTokenBudget),
			service.embedBatchWithProgress,
		)
		if retryErr != nil {
			return preparedEmbeddedBatch{}, retryErr
		}

		keptChunks = append(keptChunks, retryChunks...)
		keptVectors = append(keptVectors, retryVectors...)

		for range retryChunks {
			keptModels = append(keptModels, service.cfg.EmbeddingModel)
		}

		addReuseCatalogVectors(catalogVectors, retryChunks, retryVectors)
		droppedCount = safeInt32FromInt(dropped)
	}

	return preparedEmbeddedBatch{
		chunks:  keptChunks,
		vectors: keptVectors,
		models:  keptModels,
		catalog: catalogVectors,
		refused: refused,
		dropped: droppedCount,
	}, nil
}

func initialInsertProgress(phase string, totalBatches int) Progress {
	return Progress{
		Phase:                     phase,
		OverallPercent:            90,
		EmbeddingBatchesTotal:     safeInt32FromInt(totalBatches),
		EmbeddingBatchesCompleted: 0,
		EmbeddingCallsCompleted:   0,
		CollectionRowsWritten:     0,
		ChunksProcessed:           0,
		ChunksReused:              0,
		ReuseSources:              model.ReuseSources{Catalog: 0, MainCheckout: 0},
		ChunksEmbedded:            0,
		ChunksDropped:             0,
	}
}

type embeddedChunkWriteResult struct {
	collectionReady bool
	insertBatches   int
	writtenRows     int32
	lease           CollectionLease
}

func (service *Service) writeEmbeddedChunkBatch(
	ctx context.Context,
	collectionName string,
	chunks []model.StoredChunk,
	vectors [][]float32,
	embeddingModels []string,
	catalogVectors reuseCatalogVectors,
	collectionReady bool,
	columnSet StoreColumnSet,
) (embeddedChunkWriteResult, error) {
	result := embeddedChunkWriteResult{
		collectionReady: collectionReady,
		insertBatches:   0,
		writtenRows:     0,
		lease:           nil,
	}
	if len(chunks) == 0 {
		return result, nil
	}

	if err := service.appendReuseCatalog(ctx, catalogVectors); err != nil {
		return result, err
	}

	dimension := len(vectors[0])
	if !result.collectionReady {
		lease, err := service.createCollection(
			ctx,
			collectionName,
			dimension,
			columnSet.creationScalars(),
		)
		if err != nil {
			return result, err
		}

		result.lease = lease
		result.collectionReady = true
	}

	insertPacks := packChunksByEstimatedInsertBytes(
		chunks,
		dimension,
		insertBatchEstimatedByteBudget,
		columnSet,
		service.cfg.EmbeddingModel,
	)
	vectorStart := 0

	for _, insertBatch := range insertPacks {
		vectorEnd := vectorStart + len(insertBatch)
		if err := service.insertBatch(
			ctx,
			collectionName,
			insertBatch,
			vectors[vectorStart:vectorEnd],
			embeddingModels[vectorStart:vectorEnd],
			columnSet,
		); err != nil {
			return result, err
		}

		vectorStart = vectorEnd
		result.insertBatches++
		result.writtenRows += safeInt32FromInt(len(insertBatch))
	}

	return result, nil
}

func addReuseCatalogVectors(
	catalog reuseCatalogVectors,
	chunks []model.StoredChunk,
	vectors [][]float32,
) {
	for chunkIndex, chunk := range chunks {
		catalog[chunk.Content] = vectors[chunkIndex]
	}
}

func newlyEmbeddedReuseCatalog(
	chunks []model.StoredChunk,
	vectors [][]float32,
	reuse map[string]model.ReuseVector,
) reuseCatalogVectors {
	catalog := make(reuseCatalogVectors)

	for chunkIndex, chunk := range chunks {
		if _, found := reuse[contentVectorKey(chunk.Content)]; found {
			continue
		}

		catalog[chunk.Content] = vectors[chunkIndex]
	}

	return catalog
}

// chunkBatchEmbedding is the outcome of embedding one packed batch. vectors holds
// one entry per chunk in input order, nil where no vector was produced. reused
// counts the chunks a reuse vector covered, which never reached the embedder.
//
// refusedEmpty marks, per chunk, the ones a provider refused because they carry
// nothing to embed. It is separate from a nil vector because the two nil cases
// mean opposite things: an endpoint rejection means the content did not fit and
// must be split and retried, while a refusal means there was no content, so
// splitting it would divide nothing and retrying it would be refused again.
type chunkBatchEmbedding struct {
	vectors [][]float32
	// embeddingModels stores one embedding model per chunk in input order.
	// Each entry contains service.cfg.EmbeddingModel (including an empty string) for an embedded chunk or a reused vector with a known source model, or an empty string for a reused vector when SourceModelKnown is false.
	embeddingModels []string
	reused          int
	reuseSources    model.ReuseSources
	refusedEmpty    []bool
}

// embedChunkBatch returns one dense vector per chunk in chunkBatch, in order,
// plus the count of chunks served from the reuse map (which never reach the
// embedder). When reuse holds a vector for a chunk's content (keyed by content
// hash) that vector is taken directly; only the remaining misses are embedded in
// a single batch. A nil or empty reuse map makes this embed every chunk, which
// is the ordinary first-index behavior, and reports zero reused.
func (service *Service) embedChunkBatch(
	ctx context.Context,
	chunkBatch []model.StoredChunk,
	reuse map[string]model.ReuseVector,
) (chunkBatchEmbedding, error) {
	vectors := make([][]float32, len(chunkBatch))
	embeddingModels := make([]string, len(chunkBatch))
	refusedEmpty := make([]bool, len(chunkBatch))
	missTexts := make([]string, 0, len(chunkBatch))

	missIndexes := make([]int, 0, len(chunkBatch))
	var reuseSources model.ReuseSources

	for index, chunk := range chunkBatch {
		embeddingModels[index] = service.cfg.EmbeddingModel
		if len(reuse) > 0 {
			if reused, hit := reuse[contentVectorKey(chunk.Content)]; hit {
				vectors[index] = reused.Vector
				reuseSources = reuseSources.WithChunk(reused.Origin)
				if !reused.SourceModelKnown {
					embeddingModels[index] = ""
				}

				continue
			}
		}

		missTexts = append(missTexts, chunk.Content)
		missIndexes = append(missIndexes, index)
	}

	reused := len(chunkBatch) - len(missTexts)
	// Counted here rather than at the insert, because the hit is decided here
	// and a caller that never inserts still avoided the embed. It is the same
	// boundary metrics.EmbedBatchDone counts a batch at, so the two counters
	// together report what a batch cost and what it skipped.
	metrics.ChunksReusedBySource(reused, reuseSources.Catalog, reuseSources.MainCheckout)
	if len(missTexts) == 0 {
		return chunkBatchEmbedding{
			vectors:         vectors,
			embeddingModels: embeddingModels,
			reused:          reused,
			reuseSources:    reuseSources,
			refusedEmpty:    refusedEmpty,
		}, nil
	}

	first := chunkBatch[missIndexes[0]].RelativePath
	last := chunkBatch[missIndexes[len(missIndexes)-1]].RelativePath
	complete := batchprogress.Begin(ctx, first, last)
	result, err := service.embedMissedTexts(ctx, missTexts, reused)
	if err != nil {
		return chunkBatchEmbedding{}, err
	}

	complete()

	for position, vectorIndex := range missIndexes {
		// A skipped input carries a nil vector; the caller re-splits and retries that
		// chunk through EmbedChunksSplittingOversize instead of dropping it, so an
		// oversized input is divided and indexed rather than lost.
		vectors[vectorIndex] = result.Vectors[position]
	}

	for _, skip := range result.Skipped {
		if skip.Reason != adapterr.EmbedRejectionEmptyContent {
			continue
		}

		if skip.Index < 0 || skip.Index >= len(missIndexes) {
			continue
		}

		refusedEmpty[missIndexes[skip.Index]] = true
	}

	return chunkBatchEmbedding{
		vectors:         vectors,
		embeddingModels: embeddingModels,
		reused:          reused,
		reuseSources:    reuseSources,
		refusedEmpty:    refusedEmpty,
	}, nil
}

// collectOversizedChunks returns the chunks whose vector is nil because the
// embedding endpoint rejected the input as individually un-embeddable. The caller
// feeds these back through the splitter and retries them instead of dropping
// them, so an oversized input is divided and indexed.
//
// A chunk refused as carrying nothing to embed is excluded. It has no content to
// divide, so the splitter could only hand back the same empty input and the retry
// would end in the drop accounting, which counts content the index lost. Letting
// it land there would spend the drop counters on inputs that were never content
// and hide the real losses they exist to surface.
func collectOversizedChunks(
	chunks []model.StoredChunk,
	embedded chunkBatchEmbedding,
) []model.StoredChunk {
	oversized := make([]model.StoredChunk, 0)

	for index, vector := range embedded.vectors {
		if vector == nil && !embedded.refusedEmpty[index] {
			oversized = append(oversized, chunks[index])
		}
	}

	return oversized
}

// logEmbedRunExceptions reports, once per run, the inputs that did not become
// rows. The two counts stay on separate lines with separate field names because
// they mean different things and only one of them is a loss: dropped inputs are
// content the index no longer holds, while refused inputs never carried content
// at all. Summing them would produce a number that answers neither "what did we
// lose" nor "who is sending us nothing".
func logEmbedRunExceptions(
	ctx context.Context,
	collectionName string,
	droppedInputs int32,
	refusedEmptyInputs int32,
) {
	if droppedInputs > 0 {
		slog.WarnContext(
			ctx,
			"semantic.embed_inputs_dropped_summary",
			"collection",
			collectionName,
			"dropped_inputs",
			droppedInputs,
		)
	}

	if refusedEmptyInputs > 0 {
		slog.WarnContext(
			ctx,
			"semantic.embed_inputs_refused_empty_summary",
			"collection",
			collectionName,
			"refused_inputs",
			refusedEmptyInputs,
		)
	}
}

// logEmptyContentRefused reports one batch's refusals so an operator can find
// who sent them. Whoever assembles chunks is meant to have excluded content with
// nothing in it long before it reaches a provider, so any of these is a defect in
// that caller rather than a condition the index is expected to meet. The count
// says how bad it is and the first chunk's identity says where to look; naming
// every chunk would print a line per row and bury the signal in its own volume.
func logEmptyContentRefused(
	ctx context.Context,
	collectionName string,
	refused []model.StoredChunk,
) {
	first := refused[0]
	slog.WarnContext(
		ctx,
		"semantic.embed_inputs_refused_empty",
		"collection",
		collectionName,
		"refused_inputs",
		len(refused),
		"relative_path",
		first.RelativePath,
	)
}

// collectEmptyRefusedChunks returns the chunks a provider refused as carrying
// nothing to embed, so the caller can report them apart from lost content.
func collectEmptyRefusedChunks(
	chunks []model.StoredChunk,
	embedded chunkBatchEmbedding,
) []model.StoredChunk {
	refused := make([]model.StoredChunk, 0)

	for index, wasRefused := range embedded.refusedEmpty {
		if wasRefused {
			refused = append(refused, chunks[index])
		}
	}

	return refused
}

// embedMissedTexts sends one embedding request for the chunk contents no reuse
// vector covered.
//
// It carries its own span because embedding is the phase that dominates a
// reindex and nothing inside semantic.reindex timed it before: the round trip
// blocks on the embedding host's queue and its forward pass, so a slow reindex
// is attributable to the embedder or to Milvus only when the two are timed
// apart. The span opens only when there is something to embed, so an all-reuse
// batch stays silent instead of logging an empty phase.
// semantic.embed_batch_started carries the input and estimated-token counts
// under the same span id, which is what turns duration_ms into a rate.
func (service *Service) embedMissedTexts(
	ctx context.Context,
	missTexts []string,
	reusedCount int,
) (result embedding.BatchResult, err error) {
	peerInfo, _ := peer.FromContext(ctx)
	ctx, done := spans.Open(ctx, "semantic.embedBatch")
	defer done(&err)
	slog.InfoContext(
		ctx,
		"semantic.embed_batch_started",
		"inputs",
		len(missTexts),
		"estimated_tokens",
		estimatedBatchTokenCount(missTexts),
		"reused",
		reusedCount,
		"peer",
		peerInfo.String(),
	)

	result, err = service.embedBatchWithProgress(ctx, missTexts)
	if err != nil {
		// EmbedBatch already returns a typed adapterr error; %w keeps that class
		// visible to errors.As so the index and search paths classify an embedding
		// failure the same way.
		return embedding.BatchResult{}, fmt.Errorf("embed chunk batch: %w", err)
	}

	if len(result.Vectors) != len(missTexts) {
		slog.ErrorContext(
			ctx,
			"embedding batch returned unexpected vector count",
			"want",
			len(missTexts),
			"got",
			len(result.Vectors),
			"peer",
			peerInfo.String(),
			"err",
			errors.New("vector count mismatch"),
		)

		return embedding.BatchResult{}, fmt.Errorf(
			"embedding batch returned %d vectors for %d chunks",
			len(result.Vectors),
			len(missTexts),
		)
	}

	return result, nil
}

// estimatedBatchTokenCount sums the packer's per-input token estimate across one
// embedding request, so the embed span reports the size of what it sent.
func estimatedBatchTokenCount(texts []string) int {
	total := 0

	for _, text := range texts {
		total += estimatedTokenCount(text)
	}

	return total
}

// filterEmbeddedChunks keeps only the chunks whose vector is non-nil, pairing
// each kept chunk with its vector in the original order. A nil vector marks an
// input the embedding endpoint skipped as un-embeddable, which is dropped here so
// it is never inserted.
func filterEmbeddedChunks(
	chunks []model.StoredChunk,
	vectors [][]float32,
) ([]model.StoredChunk, [][]float32) {
	keptChunks := make([]model.StoredChunk, 0, len(chunks))
	keptVectors := make([][]float32, 0, len(chunks))

	for index, vector := range vectors {
		if vector == nil {
			continue
		}

		keptChunks = append(keptChunks, chunks[index])
		keptVectors = append(keptVectors, vector)
	}

	return keptChunks, keptVectors
}

func embeddedRowModels(embedded chunkBatchEmbedding) []string {
	keptModels := make([]string, 0, len(embedded.vectors))
	for index, vector := range embedded.vectors {
		if vector == nil {
			continue
		}

		keptModels = append(keptModels, embedded.embeddingModels[index])
	}

	return keptModels
}

// stagingCollectionName derives the transient rebuild collection name, kept
// within the Milvus name-length cap.
func stagingCollectionName(collectionName string) string {
	maxBase := maxCollectionNameLength - len(stagingCollectionSuffix)
	if len(collectionName) > maxBase {
		collectionName = collectionName[:maxBase]
	}

	return collectionName + stagingCollectionSuffix
}

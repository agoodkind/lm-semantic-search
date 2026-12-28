// Package metrics holds process-wide aggregate performance counters for
// the daemon. Per-call timing belongs to [goodkind.io/lm-semantic-search/internal/spans];
// this package is strictly aggregate counters surfaced through expvar
// (see expvar.go) and a periodic slog line (see reporter.go). The
// counter identifiers double as expvar keys and slog field keys.
package metrics

import (
	"sync/atomic"
	"time"
)

// Counters live as package-level atomics so increment call sites stay
// lock-free and the expvar publishers can read the live values without
// copying. The grouping mirrors the daemon subsystems that own them.
var (
	embedBatchesTotal       atomic.Int64
	embedBatchesFailed      atomic.Int64
	embedVectorsTotal       atomic.Int64
	embedLatencyMSSum       atomic.Int64
	embedInflight           atomic.Int64
	embedChunksReusedTotal  atomic.Int64
	embedInputsRefusedEmpty atomic.Int64

	convergeUpsertTotal     atomic.Int64
	convergeRemoveTotal     atomic.Int64
	convergeCopyChunksTotal atomic.Int64

	sweepRunsTotal    atomic.Int64
	sweepChangedTotal atomic.Int64

	syncSkippedInflightTotal atomic.Int64

	jobsCompletedTotal atomic.Int64
	jobsFailedTotal    atomic.Int64
	jobsCancelledTotal atomic.Int64
	bootResumesTotal   atomic.Int64
	jobsActive         atomic.Int64

	milvusCollectionLoadsTotal              atomic.Int64
	milvusCollectionLoadFailuresTotal       atomic.Int64
	milvusCollectionLoadWaitTimeoutsTotal   atomic.Int64
	milvusCollectionLoadInflight            atomic.Int64
	milvusCollectionLoadLatencyMSSum        atomic.Int64
	milvusCollectionUnloadsTotal            atomic.Int64
	milvusCollectionUnloadFailuresTotal     atomic.Int64
	milvusCollectionUnloadSkippedInUseTotal atomic.Int64
	milvusCollectionUnloadLatencyMSSum      atomic.Int64
	milvusCollectionLeasesActive            atomic.Int64
	milvusCollectionsIdle                   atomic.Int64
	milvusCollectionsLoading                atomic.Int64
	milvusCollectionsReady                  atomic.Int64
	milvusMmapMigrationsTotal               atomic.Int64
	milvusMmapMigrationFailuresTotal        atomic.Int64
)

// Snapshot is a point-in-time copy of every counter. The field names map
// one-to-one onto the counter identifiers used as expvar keys and slog
// field keys. It carries no maps or interface values so callers can
// compare two snapshots field-by-field in deterministic tests.
type Snapshot struct {
	EmbedBatchesTotal      int64
	EmbedBatchesFailed     int64
	EmbedVectorsTotal      int64
	EmbedLatencyMSSum      int64
	EmbedInflight          int64
	EmbedChunksReusedTotal int64
	EmbedReuseTotals       ReuseTotals
	// EmbedInputsRefusedEmpty counts inputs a provider refused because they carry
	// no non-whitespace character. Its expected steady-state value is zero: the
	// callers that assemble inputs are meant to have excluded such content long
	// before it reaches a provider. A sustained nonzero value is therefore not a
	// workload measurement but a defect report against whoever offered the input,
	// and it is deliberately kept apart from any dropped-content count so a real
	// content loss and an unembeddable input are never summed into one number.
	EmbedInputsRefusedEmpty int64

	ConvergeUpsertTotal     int64
	ConvergeRemoveTotal     int64
	ConvergeCopyChunksTotal int64

	SweepRunsTotal    int64
	SweepChangedTotal int64

	SyncSkippedInflightTotal int64

	JobsCompletedTotal int64
	JobsFailedTotal    int64
	JobsCancelledTotal int64
	BootResumesTotal   int64
	JobsActive         int64

	MilvusCollectionLoadsTotal              int64
	MilvusCollectionLoadFailuresTotal       int64
	MilvusCollectionLoadWaitTimeoutsTotal   int64
	MilvusCollectionLoadInflight            int64
	MilvusCollectionLoadLatencyMSSum        int64
	MilvusCollectionUnloadsTotal            int64
	MilvusCollectionUnloadFailuresTotal     int64
	MilvusCollectionUnloadSkippedInUseTotal int64
	MilvusCollectionUnloadLatencyMSSum      int64
	MilvusCollectionLeasesActive            int64
	MilvusCollectionsIdle                   int64
	MilvusCollectionsLoading                int64
	MilvusCollectionsReady                  int64
	MilvusMmapMigrationsTotal               int64
	MilvusMmapMigrationFailuresTotal        int64
}

// EmbedBatchStarted records that an embedding batch entered flight,
// raising the embed_inflight gauge.
func EmbedBatchStarted() {
	embedInflight.Add(1)
}

// EmbedBatchDone records that an embedding batch left flight. It lowers
// the gauge, counts the batch and its vectors, accumulates latency in
// milliseconds, and counts the batch as failed when failed is true. The
// elapsed duration is passed in so this package depends on neither
// internal/daemon nor internal/clock.
func EmbedBatchDone(vectors int, elapsed time.Duration, failed bool) {
	embedInflight.Add(-1)
	embedBatchesTotal.Add(1)
	embedVectorsTotal.Add(int64(vectors))
	embedLatencyMSSum.Add(elapsed.Milliseconds())
	if failed {
		embedBatchesFailed.Add(1)
	}
}

// ChunksReused counts chunks served from an already-stored vector. Those
// chunks never reach the embedder, so [EmbedBatchDone] never sees them; the
// two counters together report what a batch cost and what it avoided. A count
// of zero or less is ignored, so a caller that computed no reuse cannot move
// the counter.
func ChunksReused(count int) {
	if count <= 0 {
		return
	}

	embedChunksReusedTotal.Add(int64(count))
}

// EmbedInputsRefusedEmpty counts inputs a provider refused as carrying nothing
// to embed. Callers pass the number refused in one batch.
func EmbedInputsRefusedEmpty(inputs int) {
	embedInputsRefusedEmpty.Add(int64(inputs))
}

// ConvergeUpsert counts one converge upsert operation.
func ConvergeUpsert() {
	convergeUpsertTotal.Add(1)
}

// ConvergeRemove counts one converge remove operation.
func ConvergeRemove() {
	convergeRemoveTotal.Add(1)
}

// ConvergeCopyChunks counts one converge copy-chunks fast-path operation.
func ConvergeCopyChunks() {
	convergeCopyChunksTotal.Add(1)
}

// SweepRan counts one reverse-reconcile sweep, also counting it as a
// changed sweep when changed is true.
func SweepRan(changed bool) {
	sweepRunsTotal.Add(1)
	if changed {
		sweepChangedTotal.Add(1)
	}
}

// SyncSkippedInflight counts one sync request skipped because a matching
// job was already in flight.
func SyncSkippedInflight() int64 {
	return syncSkippedInflightTotal.Add(1)
}

// JobStarted raises the jobs_active gauge as a job begins.
func JobStarted() {
	jobsActive.Add(1)
}

// JobFinished lowers the jobs_active gauge as a job ends, regardless of
// terminal state.
func JobFinished() {
	jobsActive.Add(-1)
}

// JobCompleted counts one job that reached the completed state.
func JobCompleted() {
	jobsCompletedTotal.Add(1)
}

// JobFailed counts one job that reached the failed state.
func JobFailed() {
	jobsFailedTotal.Add(1)
}

// JobCancelled counts one job that reached the cancelled state.
func JobCancelled() {
	jobsCancelledTotal.Add(1)
}

// JobResumed counts one job resumed from persisted state at daemon boot.
func JobResumed() {
	bootResumesTotal.Add(1)
}

// MilvusCollectionLoadStarted records one collection load attempt.
func MilvusCollectionLoadStarted() {
	milvusCollectionLoadsTotal.Add(1)
	milvusCollectionLoadInflight.Add(1)
}

// MilvusCollectionLoadDone records one completed collection load attempt.
func MilvusCollectionLoadDone(elapsed time.Duration, failed bool) {
	milvusCollectionLoadInflight.Add(-1)
	milvusCollectionLoadLatencyMSSum.Add(elapsed.Milliseconds())
	if failed {
		milvusCollectionLoadFailuresTotal.Add(1)
	}
}

// MilvusCollectionLoadWaitTimedOut records one caller wait timeout.
func MilvusCollectionLoadWaitTimedOut() {
	milvusCollectionLoadWaitTimeoutsTotal.Add(1)
}

// MilvusCollectionUnloadStarted records one collection unload attempt.
func MilvusCollectionUnloadStarted() {
	milvusCollectionUnloadsTotal.Add(1)
}

// MilvusCollectionUnloadDone records one completed collection unload attempt.
func MilvusCollectionUnloadDone(elapsed time.Duration, failed bool) {
	milvusCollectionUnloadLatencyMSSum.Add(elapsed.Milliseconds())
	if failed {
		milvusCollectionUnloadFailuresTotal.Add(1)
	}
}

// MilvusCollectionUnloadSkippedInUse records an unload prevented by protection.
func MilvusCollectionUnloadSkippedInUse() {
	milvusCollectionUnloadSkippedInUseTotal.Add(1)
}

// MilvusCollectionLeaseAcquired raises the active lease gauge.
func MilvusCollectionLeaseAcquired() {
	milvusCollectionLeasesActive.Add(1)
}

// MilvusCollectionLeaseReleased lowers the active lease gauge.
func MilvusCollectionLeaseReleased() {
	milvusCollectionLeasesActive.Add(-1)
}

// SetMilvusCollectionStates replaces aggregate non-staging residency gauges.
func SetMilvusCollectionStates(idle, loading, ready int) {
	milvusCollectionsIdle.Store(int64(idle))
	milvusCollectionsLoading.Store(int64(loading))
	milvusCollectionsReady.Store(int64(ready))
}

// MilvusMmapMigrationDone records one mmap migration attempt.
func MilvusMmapMigrationDone(failed bool) {
	milvusMmapMigrationsTotal.Add(1)
	if failed {
		milvusMmapMigrationFailuresTotal.Add(1)
	}
}

// Read returns a consistent-enough snapshot of every counter. Each load
// is individually atomic; the snapshot is not a single transactional
// read, which is acceptable for monitoring counters.
func Read() Snapshot {
	return Snapshot{
		EmbedBatchesTotal:                       embedBatchesTotal.Load(),
		EmbedBatchesFailed:                      embedBatchesFailed.Load(),
		EmbedVectorsTotal:                       embedVectorsTotal.Load(),
		EmbedLatencyMSSum:                       embedLatencyMSSum.Load(),
		EmbedInflight:                           embedInflight.Load(),
		EmbedChunksReusedTotal:                  embedChunksReusedTotal.Load(),
		EmbedReuseTotals:                        snapshotReuseTotals(),
		EmbedInputsRefusedEmpty:                 embedInputsRefusedEmpty.Load(),
		ConvergeUpsertTotal:                     convergeUpsertTotal.Load(),
		ConvergeRemoveTotal:                     convergeRemoveTotal.Load(),
		ConvergeCopyChunksTotal:                 convergeCopyChunksTotal.Load(),
		SweepRunsTotal:                          sweepRunsTotal.Load(),
		SweepChangedTotal:                       sweepChangedTotal.Load(),
		SyncSkippedInflightTotal:                syncSkippedInflightTotal.Load(),
		JobsCompletedTotal:                      jobsCompletedTotal.Load(),
		JobsFailedTotal:                         jobsFailedTotal.Load(),
		JobsCancelledTotal:                      jobsCancelledTotal.Load(),
		BootResumesTotal:                        bootResumesTotal.Load(),
		JobsActive:                              jobsActive.Load(),
		MilvusCollectionLoadsTotal:              milvusCollectionLoadsTotal.Load(),
		MilvusCollectionLoadFailuresTotal:       milvusCollectionLoadFailuresTotal.Load(),
		MilvusCollectionLoadWaitTimeoutsTotal:   milvusCollectionLoadWaitTimeoutsTotal.Load(),
		MilvusCollectionLoadInflight:            milvusCollectionLoadInflight.Load(),
		MilvusCollectionLoadLatencyMSSum:        milvusCollectionLoadLatencyMSSum.Load(),
		MilvusCollectionUnloadsTotal:            milvusCollectionUnloadsTotal.Load(),
		MilvusCollectionUnloadFailuresTotal:     milvusCollectionUnloadFailuresTotal.Load(),
		MilvusCollectionUnloadSkippedInUseTotal: milvusCollectionUnloadSkippedInUseTotal.Load(),
		MilvusCollectionUnloadLatencyMSSum:      milvusCollectionUnloadLatencyMSSum.Load(),
		MilvusCollectionLeasesActive:            milvusCollectionLeasesActive.Load(),
		MilvusCollectionsIdle:                   milvusCollectionsIdle.Load(),
		MilvusCollectionsLoading:                milvusCollectionsLoading.Load(),
		MilvusCollectionsReady:                  milvusCollectionsReady.Load(),
		MilvusMmapMigrationsTotal:               milvusMmapMigrationsTotal.Load(),
		MilvusMmapMigrationFailuresTotal:        milvusMmapMigrationFailuresTotal.Load(),
	}
}

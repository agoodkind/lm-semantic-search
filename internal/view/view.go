// Package view holds the typed view models the render layer formats. Every
// field is plain data already resolved at the daemon boundary, so a renderer
// never decides presentation from a raw record. The render layer imports this
// package and never internal/model; that import wall is the choke point.
package view

// Display is the resolved codebase presentation status word.
type Display string

// JobSurface is the resolved presentation of one job.
type JobSurface struct {
	StateLabel        string
	ErrorLine         string
	Superseded        bool
	SupersededByJobID string
	Scheduling        SchedulingView
}

// MaintenanceView is the resolved operator maintenance mode for the banner and
// the mode-change acknowledgement. SinceLabel is already formatted for a
// person; ActiveJobs is how many jobs were still running when the mode changed.
type MaintenanceView struct {
	Enabled    bool
	Reason     string
	SinceLabel string
	ActiveJobs int
}

// FailureSurface is the resolved failure detail for a codebase.
type FailureSurface struct {
	HasFailure    bool
	Message       string
	FailedAtLabel string
	JobID         string
	TraceID       string
}

// QuarantineSurface is the resolved detail for a codebase whose destructive
// sync is paused after a suspicious large disappearance.
type QuarantineSurface struct {
	HasQuarantine      bool
	Reason             string
	FirstObservedLabel string
	LastObservedLabel  string
	ObservationCount   int32
	MissingCount       int32
	TotalCount         int32
	Trigger            string
}

// RunMode names what kind of pass a job is making.
type RunMode string

// RunMode values.
const (
	RunModeFirstBuild    RunMode = "first_build"
	RunModeChanged       RunMode = "changed"
	RunModeForcedReindex RunMode = "forced_reindex"
	RunModeResuming      RunMode = "resuming"
)

// OutcomeKind is the semantic identity of one outcome row. It carries no
// presentation: the render layer maps a kind to its glyph and label, so the
// kind is the single wire-safe representation shared by text, the TUI, and JSON.
type OutcomeKind string

// Outcome kinds, in the fixed display order ResolveBreakdown emits them.
const (
	KindEmbedded   OutcomeKind = "embedded"
	KindUnchanged  OutcomeKind = "unchanged"
	KindRemoved    OutcomeKind = "removed"
	KindPending    OutcomeKind = "pending"
	KindOversize   OutcomeKind = "oversize"
	KindUnreadable OutcomeKind = "unreadable"
	KindAdded      OutcomeKind = "added"
	KindReused     OutcomeKind = "reused"
)

// OutcomeRow is one child line in an outcome tree: a semantic kind and a count.
// The render layer derives the glyph and label from the kind. Its fields are
// unexported so a row cannot be hand-assembled as a literal outside this
// package; NewOutcomeRow is the only constructor, which keeps the breakdown
// vocabulary funnelled through ResolveBreakdown and pbconv.
type OutcomeRow struct {
	kind  OutcomeKind
	count int32
}

// NewOutcomeRow builds one outcome row. It is the only way to construct a row
// outside this package (the proto rebuild in pbconv uses it).
func NewOutcomeRow(kind OutcomeKind, count int32) OutcomeRow {
	return OutcomeRow{kind: kind, count: count}
}

// Kind returns the row's semantic kind.
func (row OutcomeRow) Kind() OutcomeKind {
	return row.kind
}

// Count returns the row's count.
func (row OutcomeRow) Count() int32 {
	return row.count
}

// OutcomeBreakdown is the resolved file-and-chunk outcome tree shared by every
// status surface. It is built once at the daemon boundary (resolveOutcomeBreakdown)
// so the compact job views and the codebase status templates render a
// byte-identical tree, which is the structural guard against diverging status
// vocabularies. The file rows always sum to Processed, and a zero bucket is
// omitted, except the embedded file row and the added chunk row, which always
// render.
type OutcomeBreakdown struct {
	// ScopeLabel types the denominator, for example "changed files" or
	// "files (full build)".
	ScopeLabel string
	// Processed is the N in "N of M ... processed"; it equals the sum of the
	// FileRows counts.
	Processed int32
	// ScopeTotal is the M denominator.
	ScopeTotal int32
	// FileRows are the per-outcome file children in fixed order: embedded,
	// unchanged, removed, pending, too-large, error. Empty when no scope is
	// measured yet.
	FileRows []OutcomeRow
	// ChunksTotal is the whole-collection chunk count for the chunk tree header.
	ChunksTotal int32
	// ChunkRows are the chunk children: added always (even at zero), reused on
	// reuse-capable passes and on first builds that loaded or served reuse. Nil
	// only when chunks are not being reported at all.
	ChunkRows []OutcomeRow
}

// ProgressCounts is the raw counter input to ResolveBreakdown. It is a plain
// struct, not a model type, so internal/view keeps its no-model import wall
// while still owning the one resolver.
type ProgressCounts struct {
	RunMode                string
	Unit                   string
	FilesTotal             int32
	FilesProcessed         int32
	FilesAdded             int32
	FilesModified          int32
	FilesRemoved           int32
	FilesEmbedded          int32
	FilesSkippedOversize   int32
	FilesSkippedUnreadable int32
	FilesPending           int32
	ChunksTotal            int32
	ChunksProcessed        int32
	ChunksReused           int32
	ChunksEmbedded         int32
	ChunksGenerated        int32
	ReuseVectorsLoaded     int32
	// EmbeddingBatchesTotal and EmbeddingBatchesCompleted are the current item's
	// embed-loop denominator and cursor. ResolvePhasePercent reads them;
	// ResolveBreakdown ignores them, because a batch is not an outcome.
	EmbeddingBatchesTotal     int32
	EmbeddingBatchesCompleted int32
}

// ResolveBreakdown is the single source of truth for the outcome tree. Every
// surface (CLI text, the TUI, the status templates, and the wire breakdown)
// projects from the value it returns, so a status can never diverge between
// commands. The file rows partition the processed set and always sum to
// Processed; a zero bucket is omitted except embedded and the added chunk row.
func ResolveBreakdown(counts ProgressCounts) OutcomeBreakdown {
	unit := counts.Unit
	if unit == "" {
		unit = "file"
	}

	embedded := counts.FilesEmbedded
	oversize := counts.FilesSkippedOversize
	unreadable := counts.FilesSkippedUnreadable
	pending := counts.FilesPending
	removed := counts.FilesRemoved
	unchanged := max(counts.FilesProcessed-embedded-oversize-unreadable-pending, 0)

	// The changed set is known from the diff before the embed loop reports a
	// FilesTotal, so the denominator and the scope gate fold it in. This keeps
	// the file tree showing "0 of N processed" during the pre-embed window.
	changedSet := counts.FilesAdded + counts.FilesModified + counts.FilesRemoved
	hasFileScope := counts.FilesTotal > 0 || counts.FilesProcessed > 0 || removed > 0 ||
		changedSet > 0

	processed := embedded + unchanged + removed + pending + oversize + unreadable
	scopeTotal := max(counts.FilesTotal+removed, changedSet)
	chunksEmbedded, chunksProcessed := resolveChunkTotals(counts)
	chunksTotal := max(counts.ChunksTotal, chunksProcessed)
	reuse := resolveReusePresentation(
		counts.RunMode,
		counts.ChunksReused,
		counts.ReuseVectorsLoaded,
	)
	hasChunks := hasFileScope || chunksTotal > 0 || chunksProcessed > 0 || reuse.hasReuse

	return OutcomeBreakdown{
		ScopeLabel: scopeLabelForRunMode(counts.RunMode, unit, scopeTotal, reuse.seededFirstBuild),
		Processed:  processed,
		ScopeTotal: scopeTotal,
		FileRows: breakdownFileRows(
			hasFileScope,
			embedded,
			unchanged,
			removed,
			pending,
			oversize,
			unreadable,
		),
		ChunksTotal: chunksTotal,
		ChunkRows: breakdownChunkRows(
			hasChunks,
			chunksEmbedded,
			counts.ChunksReused,
			reuse.showReuseRow,
		),
	}
}

// resolveChunkTotals applies the ChunksGenerated fallback to ChunksEmbedded and
// floors chunksProcessed at reused plus embedded. ResolveBreakdown and
// ResolveOverallPercent share this derivation, so extracting it keeps the two
// from silently diverging.
func resolveChunkTotals(counts ProgressCounts) (embedded int32, processed int32) {
	embedded = counts.ChunksEmbedded
	if embedded == 0 && counts.ChunksGenerated > 0 {
		embedded = counts.ChunksGenerated
	}

	processed = max(counts.ChunksProcessed, counts.ChunksReused+embedded)

	return embedded, processed
}

// ResolveOverallPercent returns the headline completion percent for a run. It
// counts chunk work already present (reused plus embedded) against a known
// corpus chunk total, so a reuse-heavy or superseded-and-restarted run reads by
// how much of the corpus is already embedded rather than by this run's reset
// file cursor. runPercent is the run's own file-cursor percent
// (Progress.OverallPercent); the corpus figure only ever raises it, never
// lowers it, so a genuine high file-progress reading is preserved.
//
// The corpus figure applies only when ChunksTotal is a real corpus denominator,
// which is true only when it exceeds the chunks this run has processed. A
// mid-run ChunksTotal that merely equals the running sum carries no
// corpus-completion signal, so a cold or seeded first build stays on its
// file-cursor percent. This reads the same counters ResolveBreakdown does; it
// adds no new counting.
func ResolveOverallPercent(counts ProgressCounts, runPercent float64) float64 {
	_, chunksProcessed := resolveChunkTotals(counts)
	if counts.ChunksTotal > chunksProcessed {
		corpusPercent := float64(chunksProcessed) / float64(counts.ChunksTotal) * 100
		if corpusPercent > runPercent {
			return corpusPercent
		}
	}

	return runPercent
}

// ResolvePhasePercent returns how far the run is through the work it is doing
// right now, as distinct from ResolveOverallPercent, which answers how much of
// the corpus is embedded. A run scanning and embedding a changed-file set reads
// by its file cursor; a run whose only measured scope is one item's embed loop
// reads by its batch cursor.
//
// The file cursor wins whenever a file scope exists, because the batch
// denominator belongs to the item being embedded and resets when the next item
// starts. Reading batches while files are also in flight would saw-tooth
// between items rather than climb.
//
// A run with neither scope measured yet returns zero, matching how the surfaces
// already treat an unmeasured scope: nothing is known, so nothing is claimed.
func ResolvePhasePercent(counts ProgressCounts) float64 {
	if counts.FilesTotal > 0 {
		return clampPercent(float64(counts.FilesProcessed) / float64(counts.FilesTotal) * 100)
	}

	if counts.EmbeddingBatchesTotal > 0 {
		return clampPercent(
			float64(counts.EmbeddingBatchesCompleted) / float64(counts.EmbeddingBatchesTotal) * 100,
		)
	}

	return 0
}

// clampPercent holds a derived percent inside [0, 100]. A cursor can exceed its
// denominator when a run counts an item the scope was measured before, and a
// percent above 100 reads as a defect on every surface.
func clampPercent(percent float64) float64 {
	if percent < 0 {
		return 0
	}

	if percent > 100 {
		return 100
	}

	return percent
}

// breakdownFileRows builds the file children in fixed order, omitting a zero
// bucket except embedded, which always renders.
func breakdownFileRows(
	hasScope bool,
	embedded int32,
	unchanged int32,
	removed int32,
	pending int32,
	oversize int32,
	unreadable int32,
) []OutcomeRow {
	if !hasScope {
		return nil
	}

	rows := []OutcomeRow{NewOutcomeRow(KindEmbedded, embedded)}
	if unchanged > 0 {
		rows = append(rows, NewOutcomeRow(KindUnchanged, unchanged))
	}

	if removed > 0 {
		rows = append(rows, NewOutcomeRow(KindRemoved, removed))
	}

	if pending > 0 {
		rows = append(rows, NewOutcomeRow(KindPending, pending))
	}

	if oversize > 0 {
		rows = append(rows, NewOutcomeRow(KindOversize, oversize))
	}

	if unreadable > 0 {
		rows = append(rows, NewOutcomeRow(KindUnreadable, unreadable))
	}

	return rows
}

// breakdownChunkRows builds the chunk children: added always, reused when the
// run mode or reuse counters make that bucket meaningful.
func breakdownChunkRows(hasChunks bool, added, reused int32, showReused bool) []OutcomeRow {
	if !hasChunks {
		return nil
	}

	rows := []OutcomeRow{NewOutcomeRow(KindAdded, added)}
	if showReused {
		rows = append(rows, NewOutcomeRow(KindReused, reused))
	}

	return rows
}

// ZeroBreakdown returns an empty breakdown. It is the one blank constructor, so
// no caller hand-writes an OutcomeBreakdown literal for the empty case and the
// construction-site guard can lock every literal to this package and pbconv.
func ZeroBreakdown() OutcomeBreakdown {
	return OutcomeBreakdown{
		ScopeLabel:  "",
		Processed:   0,
		ScopeTotal:  0,
		FileRows:    nil,
		ChunksTotal: 0,
		ChunkRows:   nil,
	}
}

type reusePresentation struct {
	hasReuse         bool
	seededFirstBuild bool
	showReuseRow     bool
}

// resolveReusePresentation reports how reuse should appear in the shared
// breakdown. A first build can now load sibling vectors, so first-build reuse is
// driven by the counters instead of the run mode alone.
func resolveReusePresentation(
	runMode string,
	chunksReused int32,
	reuseVectorsLoaded int32,
) reusePresentation {
	hasReuse := chunksReused > 0 || reuseVectorsLoaded > 0
	switch RunMode(runMode) {
	case RunModeChanged, RunModeResuming, RunModeForcedReindex:
		return reusePresentation{
			hasReuse:         hasReuse,
			seededFirstBuild: false,
			showReuseRow:     true,
		}
	case RunModeFirstBuild:
		return reusePresentation{
			hasReuse:         hasReuse,
			seededFirstBuild: reuseVectorsLoaded > 0,
			showReuseRow:     hasReuse,
		}
	default:
		return reusePresentation{
			hasReuse:         hasReuse,
			seededFirstBuild: false,
			showReuseRow:     hasReuse,
		}
	}
}

// scopeLabelForRunMode types the "N of M ..." denominator from the run mode and
// unit, for example "changed files" or "documents (full build)".
func scopeLabelForRunMode(runMode string, unit string, total int32, seededFirstBuild bool) string {
	plural := unit
	if total != 1 {
		plural = unit + "s"
	}

	switch RunMode(runMode) {
	case RunModeFirstBuild:
		if seededFirstBuild {
			return plural + " (first build, reusing prior vectors)"
		}

		return plural + " (full build)"
	case RunModeForcedReindex:
		return plural + " (forced reindex)"
	case RunModeResuming, RunModeChanged:
		return "changed " + plural
	default:
		return plural
	}
}

// ProgressSurface is the resolved progress view for the compact job surfaces.
type ProgressSurface struct {
	// Heading names the pass in plain words, empty for terminal entries.
	Heading string
	// Breakdown is the shared file-and-chunk outcome tree, rendered identically
	// here and in the codebase status templates.
	Breakdown OutcomeBreakdown
	// ScopeLine is the classification line with its own unit, for example
	// "Changed since last sync: 1,004 conversations added · 7 modified".
	// Empty when the run classified nothing.
	ScopeLine string
	// PercentLabel is the run-progress figure on its own ("23.5%"), or the
	// preparing label when the scope is not measured yet. Surfaces that print
	// their own key, such as the job detail block's "Run progress:" line, use
	// this one so the scope is named exactly once.
	PercentLabel string
	// PercentScopeLabel is the same value with its scope named inline
	// ("23.5% run progress"), for surfaces with no adjacent key, such as the
	// job-list bracket. It equals PercentLabel when the value is a preparing
	// label rather than a figure, since that text already reads as a sentence.
	PercentScopeLabel string
	// BatchLine is the within-item embed progress ("embedding batch 34 of 120")
	// for an active run, so a single large item shows a bounded denominator while
	// it embeds. Empty for a terminal entry or before any batch.
	BatchLine string
	// ReuseCounts attributes reused chunks to the lookup that supplied them.
	ReuseCounts ReuseCounts
}

// ReuseCounts contains the source breakdown for reused chunks.
type ReuseCounts struct {
	Catalog      int32
	MainCheckout int32
	Other        int32
}

// TimingView is the resolved timing block for a job.
type TimingView struct {
	StartedLabel   string
	UpdatedLabel   string
	CompletedLabel string
	DurationLabel  string
	DurationWord   string
}

// JobEntryView is one fully resolved job for the list and detail surfaces.
type JobEntryView struct {
	ID            string
	CanonicalPath string
	Operation     string
	PhaseLabel    string
	Surface       JobSurface
	Progress      ProgressSurface
	Timing        TimingView
}

// ListSummary is the resolved job list tally.
type ListSummary struct {
	Total      int
	Queued     int
	Running    int
	Paused     int
	Canceling  int
	Completed  int
	Failed     int
	Superseded int
	Canceled   int
}

// CurrentIndexCounts holds independently available live index totals.
type CurrentIndexCounts struct {
	IndexedFiles *int32
	TotalChunks  *int32
}

// StatusView is the codebase status template view.
type StatusView struct {
	Name            string
	Path            string
	UpdatedAt       string
	Scheduling      SchedulingView
	PrepareLabel    string
	WaitLabel       string
	Heading         string
	Percent         int32
	FilesInCodebase int32
	FilesChanged    int32
	FilesUnchanged  int32
	// Breakdown is the shared outcome tree; the status template emits it as one
	// block via BreakdownBlock, so it stays identical to the compact job view.
	Breakdown                    OutcomeBreakdown
	HeldForSiblingBuild          bool
	RawStatus                    string
	CurrentIndex                 CurrentIndexCounts
	Files                        int32
	Chunks                       int32
	LastSuccessfulRunCompletedAt string
	SkippedLine                  string
	SyncNote                     string
	// GraphUpdatedAt is the pre-formatted last-build stamp for the graph: an
	// absolute local time with a relative value in parentheses, for example
	// "9:20 AM PDT (44m ago)". Non-empty renders "Code graph: updated <stamp>".
	GraphUpdatedAt string
	// GraphBuilding means a graph index is in flight.
	GraphBuilding bool
	// GraphFailed means the latest graph index did not finish.
	GraphFailed bool
	// GraphReadyNoTime means the graph is ready but the registry record predates
	// the persisted build timestamp.
	GraphReadyNoTime bool
	// GraphNotBuilt means the graph is not ready and has no recorded successful build time.
	GraphNotBuilt bool
	HasStats      bool
}

// BannerView is the dependency health banner.
type BannerView struct {
	Headline string
	Detail   string
}

// SearchResultView is one reduced search hit.
type SearchResultView struct {
	Backend      string
	RelativePath string
	StartLine    int32
	EndLine      int32
	Language     string
	Score        float64
	Content      string
}

// SearchView is the code search response view.
type SearchView struct {
	RequestedPath          string
	Query                  string
	CodebaseName           string
	CodebasePath           string
	Results                []SearchResultView
	StateNote              string
	InFlight               bool
	InFlightStatus         StatusView
	InFlightTemplateName   string
	InFlightPercent        int32
	InFlightBackgroundSync bool
	Degraded               bool
	ResolutionLines        []string
}

// ConversationSearchView is the conversation search response view.
type ConversationSearchView struct {
	CollectionID string
	Query        string
	Results      []ConversationResultView
	StateNote    string
}

// ConversationResultView is one reduced conversation hit.
type ConversationResultView struct {
	ConversationID string
	MessageIndex   int32
	Role           string
	TimestampUnix  int64
	Score          float64
	Content        string
}

// RawStatus holds the literal stored values the human codebase status prints.
// Each field is copied from the registry record, the live job, or the collection
// probe without mapping it to a display word. Times are pre-formatted in the
// host's zone.
type RawStatus struct {
	CodebaseID   string
	StoredStatus string
	Collection   string
	// CollectionRows is the row count the collection probe observed, nil when
	// the probe did not count rows.
	CollectionRows *int32
	// HeldForSiblingBuild is true while the codebase build waits for the recorded source's first build.
	HeldForSiblingBuild bool
	// The fields store the recorded worktree source path, source codebase identifier, and starting commit; each field is empty when its value has not been recorded.
	WorktreeSourcePath     string
	WorktreeSourceID       string
	WorktreeStartingCommit string
	// WorktreeReuseUnavailableReason contains the reason source reuse is unavailable.
	// The field is empty when reuse is available or the daemon reports no reason.
	WorktreeReuseUnavailableReason WorktreeReuseReason

	HasJob         bool
	JobID          string
	Operation      string
	JobState       string
	Trigger        string
	Phase          string
	FilesProcessed int32
	FilesTotal     int32
	ChunksEmbedded int32
	ChunksReused   int32
	OverallPercent float64
	LastEventAt    string

	HasLastRun       bool
	LastRunFiles     int32
	LastRunChunks    int32
	LastRunCompleted string

	HasFailure      bool
	FailureMessage  string
	FailureJobID    string
	FailureFailedAt string

	GraphState     string
	GraphUpdatedAt string
}

// GetIndexView is the resolved codebase status response.
type GetIndexView struct {
	Tracked            bool
	RequestedPath      string
	CanonicalPath      string
	Display            Display
	Raw                RawStatus
	Status             StatusView
	WaitLabel          string
	ClassificationLine string
	ResolutionLines    []string
	CoverageLine       string
	PathErrorLine      string
	DescendantsHint    string
	SyncNote           string
}

// StartIndexView is the start acknowledgment.
type StartIndexView struct {
	RequestedPath      string
	CanonicalPath      string
	CodebaseID         string
	JobID              string
	SplitterType       string
	Deduplicated       bool
	OverlapsCodebaseID string
	MergeNote          string
}

// MutationAckView covers clear, cancel, sync, collection, and conversation acks. Exactly
// one Kind renders per call. ConversationID stores the conversation id of a
// conversation delete ack and the item id of a collection item delete ack.
type MutationAckView struct {
	Kind            string
	Path            string
	JobID           string
	StateLabel      string
	AlreadyTerminal bool
	Deduplicated    bool
	CollectionID    string
	CollectionName  string
	CodebaseID      string
	ConversationID  string
	DocumentCount   int
	NeededCount     int
	TotalCount      int
}

// MutationAckView kinds.
const (
	AckClear                 = "clear"
	AckCancel                = "cancel"
	AckSync                  = "sync"
	AckUpdatePolicy          = "update_policy"
	AckRegisterConversation  = "register_conversation"
	AckRegisterCollection    = "register_collection"
	AckUpsertConversation    = "upsert_conversation"
	AckDeleteConversation    = "delete_conversation"
	AckManifest              = "manifest"
	AckUpsertCollectionItems = "upsert_collection_items"
	AckCollectionManifest    = "collection_manifest"
	AckDeleteCollectionItem  = "delete_collection_item"
)

// DoctorView is the doctor response view.
type DoctorView struct {
	Diagnostics []string
	Dropped     []string
	Quarantined []string
}

// WorktreeReuseReason is the reason a build cannot reuse vectors from a declared source.
type WorktreeReuseReason string

// The empty value means a source is selected.
// no_source_recorded means the codebase records no source.
// source_not_registered means no codebase is registered at the source path.
// source_not_indexed means the source owns no live collection.
// source_embedding_configuration_differs means the source uses a different embedding provider, model, or dimension.
const (
	WorktreeReuseAvailable                           WorktreeReuseReason = ""
	WorktreeReuseNoSourceRecorded                    WorktreeReuseReason = "no_source_recorded"
	WorktreeReuseSourceNotRegistered                 WorktreeReuseReason = "source_not_registered"
	WorktreeReuseSourceNotIndexed                    WorktreeReuseReason = "source_not_indexed"
	WorktreeReuseSourceEmbeddingConfigurationDiffers WorktreeReuseReason = "source_embedding_configuration_differs"
)

// CodebaseRowView is one row of the codebase list.
type CodebaseRowView struct {
	ID            string
	CanonicalPath string
	Display       Display
	Scheduling    SchedulingView
	// WorktreeSourcePath contains the declared source path or an empty string when no source is recorded.
	WorktreeSourcePath string
	// ReuseUnavailableReason contains the reason source reuse is unavailable.
	// The field is empty when reuse is available or the daemon reports no reason.
	ReuseUnavailableReason WorktreeReuseReason
	// Active reports whether the codebase has a live indexing job, so the list
	// renders its breakdown tree inline. Breakdown is the same value the status
	// surface shows; it is empty when Active is false.
	Active    bool
	Breakdown OutcomeBreakdown
}

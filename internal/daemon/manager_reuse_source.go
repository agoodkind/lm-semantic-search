package daemon

import (
	"context"
	"log/slog"
	"sync/atomic"

	"goodkind.io/lm-semantic-search/internal/gitworktree"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/view"
)

type worktreeReuseSelection struct {
	sourcePath       string
	sourceCodebaseID string
	sourceCollection string
	unavailable      view.WorktreeReuseReason
}

type jobSourceReuse struct {
	jobID      string
	sourcePath string
	collection string
	origin     model.ReuseOrigin
	disabled   atomic.Bool
}

type contentReuseLookup int

const (
	contentReuseLookupStoreWide contentReuseLookup = iota
	contentReuseLookupListedCollections
)

type jobContentReusePlan struct {
	lookup  contentReuseLookup
	sources []*jobSourceReuse
}

func (manager *Manager) selectWorktreeReuseSourceLocked(
	sourcePath string,
	indexConfig model.IndexConfig,
) worktreeReuseSelection {
	selection := worktreeReuseSelection{
		sourcePath:       sourcePath,
		sourceCodebaseID: "",
		sourceCollection: "",
		unavailable:      view.WorktreeReuseNoSourceRecorded,
	}
	if sourcePath == "" {
		return selection
	}

	source, found := manager.findCodebaseByExactRoot(sourcePath)
	if !found || source.Kind == model.CodebaseKindDocument {
		selection.unavailable = view.WorktreeReuseSourceNotRegistered
		return selection
	}

	selection.sourceCodebaseID = source.ID
	if source.CollectionName == "" || !ownsLiveCollection(source) {
		selection.unavailable = view.WorktreeReuseSourceNotIndexed
		return selection
	}

	if !reuseModelMatches(source.EffectiveConfig, indexConfig) {
		selection.unavailable = view.WorktreeReuseSourceEmbeddingConfigurationDiffers
		return selection
	}

	selection.sourceCollection = source.CollectionName
	selection.unavailable = view.WorktreeReuseAvailable

	return selection
}

func (manager *Manager) selectWorktreeReuseSource(codebase model.Codebase) worktreeReuseSelection {
	manager.mu.Lock()
	defer manager.mu.Unlock()

	return manager.selectWorktreeReuseSourceLocked(
		codebase.WorktreeSourcePath,
		codebase.EffectiveConfig,
	)
}

func (manager *Manager) worktreeReuseStatus(
	codebase model.Codebase,
	discovered bool,
) worktreeReuseSelection {
	if codebase.Kind == model.CodebaseKindDocument ||
		(codebase.WorktreeSourcePath == "" && !discovered) {
		return worktreeReuseSelection{
			sourcePath:       "",
			sourceCodebaseID: "",
			sourceCollection: "",
			unavailable:      view.WorktreeReuseAvailable,
		}
	}

	return manager.selectWorktreeReuseSource(codebase)
}

func (manager *Manager) jobContentReusePlan(
	ctx context.Context,
	job model.Job,
) jobContentReusePlan {
	info, inRepository := gitworktree.Resolve(job.CanonicalPath)
	if !inRepository {
		return jobContentReusePlan{lookup: contentReuseLookupStoreWide, sources: nil}
	}

	manager.mu.Lock()
	target := manager.codebases[job.CodebaseID]
	recorded := manager.selectWorktreeReuseSourceLocked(target.WorktreeSourcePath, job.Config)
	main := manager.selectMainReuseSourceLocked(info, job.Config)
	manager.mu.Unlock()

	plan := jobContentReusePlan{lookup: contentReuseLookupListedCollections, sources: nil}
	if recorded.unavailable == view.WorktreeReuseAvailable {
		origin := model.ReuseOriginOther
		if recorded.sourceCollection == main.sourceCollection {
			origin = model.ReuseOriginMainCheckout
		}

		plan.sources = append(plan.sources, sourceReuseForJob(job.ID, recorded, origin))
		slog.InfoContext(
			ctx,
			"job reuses vectors from the recorded source",
			"job_id",
			job.ID,
			"codebase_id",
			job.CodebaseID,
			"source_path",
			recorded.sourcePath,
			"source_codebase_id",
			recorded.sourceCodebaseID,
			"source_collection",
			recorded.sourceCollection,
		)
	} else {
		slog.InfoContext(
			ctx,
			"job reads no recorded source collection",
			"job_id",
			job.ID,
			"codebase_id",
			job.CodebaseID,
			"source_path",
			recorded.sourcePath,
			"reason",
			string(recorded.unavailable),
		)
	}

	if main.sourceCollection != "" && main.sourceCollection != recorded.sourceCollection {
		plan.sources = append(
			plan.sources,
			sourceReuseForJob(job.ID, main, model.ReuseOriginMainCheckout),
		)
		slog.DebugContext(
			ctx,
			"job can reuse vectors from the main checkout",
			"job_id",
			job.ID,
			"codebase_id",
			job.CodebaseID,
			"source_path",
			main.sourcePath,
			"source_codebase_id",
			main.sourceCodebaseID,
			"source_collection",
			main.sourceCollection,
		)
	}

	return plan
}

func (manager *Manager) selectMainReuseSourceLocked(
	info gitworktree.Info,
	indexConfig model.IndexConfig,
) worktreeReuseSelection {
	if !info.Linked {
		var selection worktreeReuseSelection
		return selection
	}

	return manager.selectWorktreeReuseSourceLocked(
		gitworktree.MainWorktreeRoot(info.CommonDir),
		indexConfig,
	)
}

func sourceReuseForJob(
	jobID string,
	selection worktreeReuseSelection,
	origin model.ReuseOrigin,
) *jobSourceReuse {
	return &jobSourceReuse{
		jobID:      jobID,
		sourcePath: selection.sourcePath,
		collection: selection.sourceCollection,
		origin:     origin,
		disabled:   atomic.Bool{},
	}
}

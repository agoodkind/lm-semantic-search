package daemon

import (
	"strconv"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
)

// indexingMetrics uses the registry ID to keep each measurement associated
// with its codebase when another codebase enters or leaves the registry.
func indexingMetrics(views []CodebaseView) []*pb.Metric {
	var list []*pb.Metric

	for _, entry := range views {
		codebase := entry.Codebase
		prefix := "codebases." + codebase.ID + "."
		group := statusGroupCodebases
		list = append(
			list,
			stringMetric(group, prefix+"id", codebase.ID),
			stringMetric(group, prefix+"canonical_path", codebase.CanonicalPath),
			stringMetric(group, prefix+"status", string(codebase.Status)),
			stringMetric(group, prefix+"active_job_id", codebase.ActiveJobID),
			boolMetric(group, prefix+"auto_indexing_paused", codebase.AutoIndexingPaused),
			intMetric(group, prefix+"liveFileTotal", int64(codebase.LiveFileTotal), unitFiles),
			intMetric(group, prefix+"liveChunkTotal", int64(codebase.LiveChunkTotal), unitChunks),
		)

		if run := codebase.LastSuccessfulRun; run != nil {
			key := prefix + "last_successful_run."
			list = append(
				list,
				intMetric(group, key+"indexed_files", int64(run.IndexedFiles), unitFiles),
				intMetric(group, key+"total_chunks", int64(run.TotalChunks), unitChunks),
				intMetric(group, key+"total_bytes", run.TotalBytes, unitBytes),
				stringMetric(group, key+"status", run.Status),
				timeMetric(group, key+"completed_at", run.CompletedAt),
			)

			for index, path := range run.SkippedFiles {
				name := key + "skipped_files[" + strconv.Itoa(index) + "]"
				list = append(list, stringMetric(group, name, path))
			}
		}

		if failed := codebase.LastFailedRun; failed != nil {
			key := prefix + "last_failed_run."
			list = append(
				list,
				stringMetric(group, key+"job_id", failed.JobID),
				stringMetric(group, key+"trace_id", failed.TraceID),
				stringMetric(group, key+"code", failed.Code),
				timeMetric(group, key+"failed_at", failed.FailedAt),
				intMetric(
					group,
					key+"last_attempted_percentage",
					int64(failed.LastAttemptedPercentage),
					unitPercent,
				),
			)
		}
	}

	return list
}

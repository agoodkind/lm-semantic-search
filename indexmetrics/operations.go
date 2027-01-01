package indexmetrics

import "time"

// Write measures an indexing call from input preparation through storage.
//
// Successful calls count committed rows and distinguish new and reused vectors.
// A failed call contributes elapsed time and one error.
//
// Example measurements:
//
//	local.write 12 rows
//	local.embedded 5 vectors
//	local.reused 7 vectors
func Write(backend string, started time.Time, rows, embedded, reused, skipped int, err error) {
	if err != nil {
		Record(backend+".write_failed", "errors", 1, time.Since(started))

		return
	}

	Record(backend+".write", "rows", rows, time.Since(started))
	Record(backend+".embedded", "vectors", embedded, 0)
	Record(backend+".reused", "vectors", reused, 0)
	Record(backend+".skipped", "inputs", skipped, 0)
}

// Search measures one backend attempt including query preparation and lookup.
//
// Failed attempts count errors separately from successful empty results.
//
// Example measurement:
//
//	milvus.search 5 hits
func Search(backend string, started time.Time, hits int, err error) {
	elapsed := time.Since(started)
	Record("search.backend", "queries", 1, elapsed)
	if err != nil {
		Record(backend+".search_failed", "errors", 1, elapsed)

		return
	}

	Record(backend+".search", "hits", hits, elapsed)
	Record("search.results", "hits", hits, 0)
}

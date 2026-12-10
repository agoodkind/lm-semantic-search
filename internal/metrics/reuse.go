package metrics

import (
	"expvar"
	"log/slog"
	"sync/atomic"
)

var (
	reusedFromCatalog      atomic.Int64
	reusedFromMainCheckout atomic.Int64
	reusedFromOther        atomic.Int64
)

// ReuseTotals counts the lookups that supplied reused vectors.
type ReuseTotals struct {
	Catalog      int64
	MainCheckout int64
	Other        int64
}

// ChunksReusedBySource records reuse and attributes it to the lookup that won.
//
// Other lookups contribute the difference between the total and the two
// named lookups. A zero count leaves every counter at its current value.
//
// Example:
//
//	before := Read().EmbedReuseTotals.MainCheckout
//	ChunksReusedBySource(12, 0, 12)
//	after := Read().EmbedReuseTotals.MainCheckout
//	fmt.Println(after - before)
//	// Output: 12
func ChunksReusedBySource(total int, catalog int32, mainCheckout int32) {
	ChunksReused(total)
	reusedFromCatalog.Add(int64(catalog))
	reusedFromMainCheckout.Add(int64(mainCheckout))
	reusedFromOther.Add(int64(total) - int64(catalog) - int64(mainCheckout))
}

func snapshotReuseTotals() ReuseTotals {
	return ReuseTotals{
		Catalog:      reusedFromCatalog.Load(),
		MainCheckout: reusedFromMainCheckout.Load(),
		Other:        reusedFromOther.Load(),
	}
}

func publishReuseCounters() {
	expvar.Publish(
		expvarPrefix+"embed_chunks_reused_from_catalog_total",
		counterVar{value: &reusedFromCatalog},
	)
	expvar.Publish(
		expvarPrefix+"embed_chunks_reused_from_main_checkout_total",
		counterVar{value: &reusedFromMainCheckout},
	)
	expvar.Publish(
		expvarPrefix+"embed_chunks_reused_from_other_total",
		counterVar{value: &reusedFromOther},
	)
}

func reuseReport(counts ReuseTotals) slog.Attr {
	return slog.GroupAttrs(
		"",
		slog.Int64("embed_chunks_reused_from_catalog_total", counts.Catalog),
		slog.Int64("embed_chunks_reused_from_main_checkout_total", counts.MainCheckout),
		slog.Int64("embed_chunks_reused_from_other_total", counts.Other),
	)
}

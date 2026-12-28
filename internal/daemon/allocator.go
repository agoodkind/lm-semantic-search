package daemon

import (
	"runtime"
	"strconv"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
)

// runtimeMetrics keeps the existing counter names and reports the raw
// memstats fields from one sample of the runtime.
func runtimeMetrics() []*pb.Metric {
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)

	return allocatorMetrics(&mem)
}

func allocatorMetrics(mem *runtime.MemStats) []*pb.Metric {
	metric := func(name string, value uint64, unit string) *pb.Metric {
		return intMetric(statusGroupRuntime, name, safeInt64FromUint64(value), unit)
	}
	const (
		scalarCount  = 33
		pauseFields  = 2
		bucketFields = 3
	)

	capacity := scalarCount + pauseFields*len(mem.PauseNs) + bucketFields*len(mem.BySize)
	list := make([]*pb.Metric, 0, capacity)
	list = append(
		list,
		intMetric(
			statusGroupRuntime,
			"num_goroutine",
			int64(runtime.NumGoroutine()),
			unitGoroutines,
		),
		metric("heap_alloc_bytes", mem.HeapAlloc, unitBytes),
		metric("heap_inuse_bytes", mem.HeapInuse, unitBytes),
		intMetric(statusGroupRuntime, "num_gc", int64(mem.NumGC), unitCycles),
		metric("memstats.Alloc", mem.Alloc, unitBytes),
		metric("memstats.TotalAlloc", mem.TotalAlloc, unitBytes),
		metric("memstats.Sys", mem.Sys, unitBytes),
		metric("memstats.Lookups", mem.Lookups, "objects"),
		metric("memstats.Mallocs", mem.Mallocs, "objects"),
		metric("memstats.Frees", mem.Frees, "objects"),
		metric("memstats.HeapAlloc", mem.HeapAlloc, unitBytes),
		metric("memstats.HeapSys", mem.HeapSys, unitBytes),
		metric("memstats.HeapIdle", mem.HeapIdle, unitBytes),
		metric("memstats.HeapInuse", mem.HeapInuse, unitBytes),
		metric("memstats.HeapReleased", mem.HeapReleased, unitBytes),
		metric("memstats.HeapObjects", mem.HeapObjects, "objects"),
		metric("memstats.StackInuse", mem.StackInuse, unitBytes),
		metric("memstats.StackSys", mem.StackSys, unitBytes),
		metric("memstats.MSpanInuse", mem.MSpanInuse, unitBytes),
		metric("memstats.MSpanSys", mem.MSpanSys, unitBytes),
		metric("memstats.MCacheInuse", mem.MCacheInuse, unitBytes),
		metric("memstats.MCacheSys", mem.MCacheSys, unitBytes),
		metric("memstats.BuckHashSys", mem.BuckHashSys, unitBytes),
		metric("memstats.GCSys", mem.GCSys, unitBytes),
		metric("memstats.OtherSys", mem.OtherSys, unitBytes),
		metric("memstats.NextGC", mem.NextGC, unitBytes),
		metric("memstats.LastGC", mem.LastGC, "ns"),
		metric("memstats.PauseTotalNs", mem.PauseTotalNs, "ns"),
		metric("memstats.NumGC", uint64(mem.NumGC), unitCycles),
		metric("memstats.NumForcedGC", uint64(mem.NumForcedGC), unitCycles),
		doubleMetric(statusGroupRuntime, "memstats.GCCPUFraction", mem.GCCPUFraction, ""),
		boolMetric(statusGroupRuntime, "memstats.EnableGC", mem.EnableGC),
		boolMetric(statusGroupRuntime, "memstats.DebugGC", mem.DebugGC),
	)

	for index, pause := range mem.PauseNs {
		suffix := "[" + strconv.Itoa(index) + "]"
		list = append(
			list,
			metric("memstats.PauseNs"+suffix, pause, "ns"),
			metric("memstats.PauseEnd"+suffix, mem.PauseEnd[index], "ns"),
		)
	}

	for index, bucket := range mem.BySize {
		prefix := "memstats.BySize[" + strconv.Itoa(index) + "]."
		list = append(
			list,
			metric(prefix+"Size", uint64(bucket.Size), unitBytes),
			metric(prefix+"Mallocs", bucket.Mallocs, "objects"),
			metric(prefix+"Frees", bucket.Frees, "objects"),
		)
	}

	return list
}

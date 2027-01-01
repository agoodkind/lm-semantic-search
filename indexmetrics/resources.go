//go:build darwin || linux

package indexmetrics

import (
	"runtime"
	"syscall"
)

func resources() []Metric {
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		return nil
	}

	peak := usage.Maxrss
	if runtime.GOOS == "linux" {
		peak *= 1024
	}

	return []Metric{
		{
			Name:  "indexing.process.cpu_ns_total",
			Unit:  "ns",
			Value: usage.Stime.Nano() + usage.Utime.Nano(),
		},
		{Name: "indexing.process.peak_rss_bytes", Unit: "bytes", Value: peak},
	}
}

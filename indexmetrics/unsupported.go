//go:build !darwin && !linux

package indexmetrics

func resources() []Metric { return nil }

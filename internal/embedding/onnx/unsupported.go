//go:build !darwin

package onnx

func hostIdleSampler() idleSampler {
	return nil
}

// Command onnxruntime-dep stages ONNX Runtime for cgo.
package main

import (
	"log/slog"
	"os"

	"goodkind.io/lm-semantic-search/internal/onnxruntimedist"
)

func main() {
	slog.Debug("onnxruntime dependency command entry")
	os.Exit(onnxruntimedist.Run())
}

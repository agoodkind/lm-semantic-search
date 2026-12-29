// Command verify-release checks the daemon in each release artifact.
package main

import (
	"log/slog"
	"os"

	"goodkind.io/lm-semantic-search/internal/releasecheck"
)

func main() {
	slog.Info("verify-release invoked")
	os.Exit(releasecheck.Run())
}

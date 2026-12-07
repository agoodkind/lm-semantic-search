// Command ci-auto-update verifies LMS's published automatic update path.
package main

import (
	"log/slog"
	"os"

	"goodkind.io/lm-semantic-search/internal/autoupdate"
)

func main() {
	slog.Info("ci.auto_update.invoked")
	os.Exit(autoupdate.Run())
}

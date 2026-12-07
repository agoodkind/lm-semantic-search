// Command lm-semantic-search-daemon runs the local gRPC daemon.
package main

import (
	"log/slog"
	"os"

	"goodkind.io/lm-semantic-search/internal/daemonapp"
)

func main() {
	slog.Debug("daemon.main.entry")
	os.Exit(daemonapp.Run())
}

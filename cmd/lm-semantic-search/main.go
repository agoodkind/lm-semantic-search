// Command lm-semantic-search is the operator CLI for the local daemon.
package main

import (
	"log/slog"
	"os"

	"goodkind.io/lm-semantic-search/internal/cli"
)

func main() {
	slog.Debug("cli.main.entry", "component", "cli")
	os.Exit(cli.Run())
}

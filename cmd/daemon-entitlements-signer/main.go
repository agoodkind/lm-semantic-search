// Command daemon-entitlements-signer scopes macOS signing entitlements
// to the daemon binary.
package main

import (
	"log/slog"
	"os"

	"goodkind.io/lm-semantic-search/internal/entitlementssigner"
)

func main() {
	slog.Debug("daemon entitlements signer command entry")
	os.Exit(entitlementssigner.Run())
}

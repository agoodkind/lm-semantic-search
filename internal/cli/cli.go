// Package cli implements the operator CLI for the local daemon.
package cli

import (
	"fmt"
	"os"
)

// Run runs the CLI with the arguments in [os.Args] and returns an exit code.
//
// Run writes a failed command's error to standard error and returns 1. A
// successful command returns 0.
//
// For example:
//
//	os.Exit(cli.Run())
func Run() int {
	if err := executeRoot(os.Args[1:]); err != nil {
		_, _ = fmt.Fprint(os.Stderr, formatCLIError(err))

		return 1
	}

	return 0
}

func formatCLIError(err error) string {
	return fmt.Sprintf("Error: %s\n", err.Error())
}

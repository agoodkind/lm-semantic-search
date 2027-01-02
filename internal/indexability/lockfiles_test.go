package indexability

import (
	"path/filepath"
	"testing"
)

func TestGeneratedDependencyLocks(t *testing.T) {
	isolateHome(t)
	root := t.TempDir()
	resolver := NewResolver(nil, nil)

	for _, path := range []string{
		"MODULE.bazel.lock",
		"tools/uv.lock",
		"src/custom.lock",
		"MODULE.bazel",
		"tools/pyproject.toml",
	} {
		file := filepath.Join(root, path)
		writeFile(t, file, "version = 1")
		decision := resolver.Decide(t.Context(), "project", root, path, statInfo(t, file))
		if path == "MODULE.bazel.lock" || path == "tools/uv.lock" {
			assertDecision(t, decision, false, ReasonIgnored)
		} else {
			assertDecision(t, decision, true, Keep)
		}
	}
}

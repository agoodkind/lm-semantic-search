package cbm_test

import (
	"os"
	"slices"
	"testing"

	"goodkind.io/lm-semantic-search/internal/cbm"
)

func TestRustCrossFileCalls(t *testing.T) {
	const project = "rustcalls"
	repository := t.TempDir()
	if err := os.CopyFS(repository, os.DirFS("testdata/rust")); err != nil {
		t.Fatal(err)
	}

	engine, err := cbm.Open(project, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()

	if err := engine.Index(t.Context(), repository, "fast"); err != nil {
		t.Fatal(err)
	}

	targets := queryColumn(t, engine, project, "testdata/rust.cypher")
	slices.Sort(targets)
	want := []string{"rustcalls.alternate.Alternate.stop", "rustcalls.worker.Worker.execute"}
	if !slices.Equal(targets, want) {
		t.Fatalf("Rust call targets = %q, want %q", targets, want)
	}
}

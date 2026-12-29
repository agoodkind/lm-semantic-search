package daemon

import (
	"os"
	"path/filepath"
	"testing"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/embedding/onnx"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/offlinemodel"
	"goodkind.io/lm-semantic-search/internal/sandbox"
)

// BenchmarkOfflineIndex measures three concurrent first builds through index promotion.
// Each iteration starts with empty stores and a warm EmbeddingGemma session.
func BenchmarkOfflineIndex(b *testing.B) {
	const workers = 3

	roots := make([]string, workers)
	for i := range roots {
		roots[i] = b.TempDir()
	}

	count := 0

	for _, pkg := range []string{"config", "indexer", "model"} {
		paths, err := filepath.Glob(filepath.Join("..", pkg, "*.go"))
		if err != nil || len(paths) == 0 {
			b.Fatalf("read benchmark sources for %s: %v", pkg, err)
		}

		for _, path := range paths {
			content, err := os.ReadFile(path)
			if err != nil {
				b.Fatal(err)
			}

			destination := filepath.Join(roots[count%workers], filepath.Base(path))
			if err := os.WriteFile(destination, content, 0o600); err != nil {
				b.Fatal(err)
			}

			count++
		}
	}

	cfg, err := config.Default()
	if err != nil {
		b.Fatal(err)
	}

	provider, err := onnx.NewProviderForModel(
		b.Context(),
		offlinemodel.EmbeddingGemma,
		cfg.ModelCacheRoot,
	)
	if err != nil {
		b.Fatal(err)
	}

	if _, err := provider.Embed(b.Context(), "warmup"); err != nil {
		b.Fatal(err)
	}

	b.ResetTimer()

	for range b.N {
		b.StopTimer()
		manager := benchmarkManager(b, workers)
		b.StartTimer()

		chunks := benchmarkFirstBuilds(b, manager, roots)

		b.StopTimer()
		if err := manager.Close(b.Context()); err != nil {
			b.Fatal(err)
		}

		b.ReportMetric(float64(chunks), "chunks/op")
		b.ReportMetric(float64(count), "files/op")
	}
}

func benchmarkManager(b *testing.B, workers int) *Manager {
	b.Helper()

	for _, variable := range sandbox.Env(b.TempDir()) {
		b.Setenv(variable.Name, variable.Value)
	}

	b.Setenv("OFFLINE_EMBEDDING_MODEL", offlinemodel.EmbeddingGemma)
	cfg, err := config.Default()
	if err != nil {
		b.Fatal(err)
	}

	cfg.MaxConcurrentIndexJobs = workers
	cfg.EmbeddingBatchSize = 256

	cfg.EmbeddingBatchTokenBudget = 6000
	for _, dir := range sandbox.Directories(cfg) {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			b.Fatal(err)
		}
	}

	manager, err := NewManager(b.Context(), cfg)
	if err != nil {
		b.Fatal(err)
	}

	return manager
}

func benchmarkFirstBuilds(b *testing.B, manager *Manager, roots []string) int32 {
	b.Helper()
	var ids []string

	for _, root := range roots {
		job, _, _, _, err := manager.StartIndex(
			b.Context(),
			root,
			testClientInfo(),
			defaultIndexConfig(),
			false,
			emptyAdmissionBudget,
		)
		if err != nil {
			b.Fatal(err)
		}

		ids = append(ids, job.ID)
	}

	var embedded int32

	for _, id := range ids {
		manager.mu.Lock()
		done := manager.done[id]
		manager.mu.Unlock()
		if done != nil {
			<-done
		}

		job, found := manager.GetJob(id)
		if !found || job.State != model.JobStateCompleted || job.Progress.ChunksEmbedded == 0 ||
			job.Progress.ChunksReused != 0 {
			b.Fatalf("expected a completed first build with new vectors: %+v", job)
		}

		embedded += job.Progress.ChunksEmbedded
	}

	return embedded
}

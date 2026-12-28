package onnx

import (
	"context"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"

	"goodkind.io/lm-semantic-search/internal/offlinemodel"
)

func TestBatchGroupsSimilarLengthsAndRestoresInputOrder(t *testing.T) {
	preset, err := offlinemodel.Resolve(offlinemodel.EmbeddingGemma)
	if err != nil {
		t.Fatal(err)
	}

	var rows []batchRow

	for index, count := range []int{3, 2048, 5, 2048} {
		mask := make([]int64, count)
		for i := range mask {
			mask[i] = 1
		}

		ids := make([]int64, count)
		ids[0] = int64(index + 1)
		rows = append(
			rows,
			batchRow{
				index: index,
				encodedONNXInput: encodedONNXInput{
					inputIDs:      ids,
					attentionMask: mask,
					tokenTypeIDs:  make([]int64, count),
					tokenCount:    count,
				},
			},
		)
	}

	var shapes [][2]int

	run := func(_ context.Context, input batchTensors) ([]float32, error) {
		shapes = append(shapes, [2]int{input.rows, input.width})
		if input.rows == 2 && !slices.Equal(input.mask, []int64{1, 1, 1, 0, 0, 1, 1, 1, 1, 1}) {
			t.Fatalf("incorrect padding mask %v", input.mask)
		}

		stride := int(preset.Dimension) * input.width

		output := make([]float32, input.rows*stride)
		for index := range input.rows {
			column := int(input.ids[index*input.width]) - 1
			output[index*stride+column] = 1
		}

		return output, nil
	}

	outcomes := make([]onnxEmbedOutcome, len(rows))
	if err := embedRows(t.Context(), rows, outcomes, preset, run); err != nil {
		t.Fatal(err)
	}

	want := [][2]int{{2, 5}, {1, 2048}, {1, 2048}}
	if !slices.Equal(shapes, want) {
		t.Fatalf("model received batch shapes %v, want %v", shapes, want)
	}

	for index, outcome := range outcomes {
		if math.Abs(float64(outcome.vector[index])-1) > 1e-6 {
			t.Fatalf("input %d received the wrong vector", index)
		}
	}
}

func TestConcurrentBatchesKeepTheirOwnVectors(t *testing.T) {
	provider, err := NewProviderForModel(
		t.Context(),
		offlinemodel.EmbeddingGemma,
		offlineModelCacheRoot(t),
	)
	if err != nil {
		skipIfArtifactUnavailable(t, err)
		t.Fatal(err)
	}

	texts := []string{"write a file", "open the socket", "close a database"}
	reference, err := provider.EmbedBatch(t.Context(), texts)
	if err != nil {
		t.Fatal(err)
	}

	var workers sync.WaitGroup

	start := make(chan struct{})

	for index := range texts {
		workers.Go(func() {
			<-start
			next := (index + 1) % len(texts)
			got, err := provider.EmbedBatch(t.Context(), []string{texts[index], texts[next]})
			if err != nil {
				t.Error(err)

				return
			}

			for row, original := range []int{index, next} {
				var cosine float64

				for column, value := range got.Vectors[row] {
					cosine += float64(value) * float64(reference.Vectors[original][column])
				}

				if math.IsNaN(cosine) || math.Abs(1-cosine) > 1e-5 {
					t.Errorf("batch %d row %d returned similarity %v, want 1", index, row, cosine)
				}
			}
		})
	}

	close(start)
	workers.Wait()
}

func TestBatchMatchesSingleEmbeddings(t *testing.T) {
	for _, name := range []string{offlinemodel.EmbeddingGemma, offlinemodel.BGESmall} {
		t.Run(
			name,
			func(t *testing.T) {
				provider, err := NewProviderForModel(t.Context(), name, offlineModelCacheRoot(t))
				if err != nil {
					skipIfArtifactUnavailable(t, err)
					t.Fatal(err)
				}

				texts := []string{
					"package example",
					" ",
					"hello",
					strings.Repeat("tokenizer ", 2500),
					"func hello() {}",
					"invalid\x00suffix",
					"package main",
				}
				got, err := provider.EmbedBatch(t.Context(), texts)
				if err != nil {
					t.Fatal(err)
				}

				var skipped []int

				for _, skip := range got.Skipped {
					skipped = append(skipped, skip.Index)
				}

				if !slices.Equal(skipped, []int{1, 3, 5}) {
					t.Fatalf("provider skipped positions %v, want [1 3 5]", skipped)
				}

				for index, text := range texts {
					vector := got.Vectors[index]
					if slices.Contains(skipped, index) {
						if vector != nil {
							t.Fatalf("provider returned a vector for skipped input %d", index)
						}

						continue
					}

					want, err := provider.Embed(t.Context(), text)
					if err != nil {
						t.Fatal(err)
					}

					if len(vector) != len(want) {
						t.Fatalf(
							"input %d returned dimension %d, want %d",
							index,
							len(vector),
							len(want),
						)
					}

					var similarity float64

					for i, value := range vector {
						similarity += float64(value) * float64(want[i])
					}

					t.Logf("input %d similarity %.9f", index, similarity)
					if math.IsNaN(similarity) || math.Abs(1-similarity) > 1e-5 {
						t.Fatalf("input %d has cosine similarity %.9f, want 1", index, similarity)
					}
				}
			},
		)
	}
}

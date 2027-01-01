package onnx

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"

	"goodkind.io/lm-semantic-search/indexmetrics"

	"goodkind.io/lm-semantic-search/internal/offlinemodel"
)

const (
	// Bound both token storage and the square attention matrices. A single
	// 2048-token sequence sets the peak attention budget for the largest preset.
	maxBatchRows            = 32
	maxPaddedTokens         = 4096
	maxAttentionCells       = 2048 * 2048
	paddingDivisor          = 4
	minimumPaddingAllowance = 8
)

var (
	errInvalidBatch = errors.New("invalid ONNX batch dimensions")
	errInference    = errors.New("run ONNX embedding model")
)

type batchRow struct {
	encodedONNXInput

	index int
}

type batchTensors struct {
	rows  int
	width int
	ids   []int64
	mask  []int64
	types []int64
}

func (input batchTensors) valid() bool {
	if input.rows <= 0 || input.rows > maxBatchRows || input.width <= 0 ||
		input.width > maxPaddedTokens/input.rows {
		return false
	}

	size := input.rows * input.width

	return len(input.ids) == size && len(input.mask) == size && len(input.types) == size
}

func (runtime *inProcessONNXRuntime) encode(
	ctx context.Context,
	text string,
) (encodedONNXInput, error) {
	if err := ctx.Err(); err != nil {
		slog.WarnContext(ctx, "ONNX input preparation cancelled", "err", err)

		return emptyEncodedONNXInput(), fmt.Errorf("prepare ONNX input: %w", err)
	}

	// Reject invalid input before waiting for other users of the model.
	if rejection := runtime.tokenizer.classifyInput(text); rejection != onnxInputAccepted {
		return rejectedEncodedONNXInput(rejection, 0), nil
	}

	runtime.mutex.Lock()
	defer runtime.mutex.Unlock()

	if err := ctx.Err(); err != nil {
		slog.WarnContext(ctx, "ONNX tokenizer wait cancelled", "err", err)

		return emptyEncodedONNXInput(), fmt.Errorf("wait for ONNX tokenizer: %w", err)
	}

	return runtime.tokenizer.encode(text)
}

func (runtime *inProcessONNXRuntime) embed(
	ctx context.Context,
	texts []string,
) ([]onnxEmbedOutcome, error) {
	outcomes := make([]onnxEmbedOutcome, len(texts))
	rows := make([]batchRow, 0, min(maxBatchRows, len(texts)))

	for index, text := range texts {
		endtokenize := indexmetrics.Start("local.tokenize", "bytes", len(text))
		encoded, err := runtime.encode(ctx, text)
		endtokenize()
		if err != nil {
			return nil, err
		}

		outcomes[index] = onnxEmbedOutcome{
			tokenCount: encoded.tokenCount,
			rejection:  encoded.rejection,
			vector:     nil,
		}
		if encoded.rejection == onnxInputAccepted {
			rows = append(rows, batchRow{index: index, encodedONNXInput: encoded})
		}

		if len(rows) == maxBatchRows || index == len(texts)-1 {
			if err := embedRows(ctx, rows, outcomes, runtime.preset, runtime.run); err != nil {
				return nil, err
			}

			rows = rows[:0]
		}
	}

	return outcomes, nil
}

func embedRows(
	ctx context.Context,
	rows []batchRow,
	outcomes []onnxEmbedOutcome,
	preset offlinemodel.Preset,
	run func(context.Context, batchTensors) ([]float32, error),
) error {
	// Group similar lengths to limit padding. The original index restores
	// caller order even when the tokenizer refused intervening inputs.
	slices.SortFunc(
		rows,
		func(left, right batchRow) int {
			return cmp.Compare(left.tokenCount, right.tokenCount)
		},
	)

	for len(rows) > 0 {
		count := batchSize(rows)
		if count == 0 {
			return errInvalidBatch
		}

		input := packRows(rows[:count])
		tokens := 0

		for _, row := range rows[:count] {
			tokens += row.tokenCount
		}

		indexmetrics.Record("local.input", "tokens", tokens, 0)
		indexmetrics.Record("local.padding", "tokens", len(input.ids)-tokens, 0)
		output, err := run(ctx, input)
		if err != nil {
			return err
		}

		dimension := int(preset.Dimension)
		stride := input.width * dimension

		for index, row := range rows[:count] {
			vector, poolErr := poolAndNormalize(
				output[index*stride:(index+1)*stride],
				input.mask[index*input.width:(index+1)*input.width],
				dimension,
				preset.Pooling,
			)
			if poolErr != nil {
				return poolErr
			}

			outcomes[row.index].vector = vector
		}

		rows = rows[count:]
	}

	return nil
}

// batchSize selects a prefix of rows sorted by token count.
func batchSize(rows []batchRow) int {
	shortest := rows[0].tokenCount
	limit := shortest + max(minimumPaddingAllowance, shortest/paddingDivisor)

	for index, row := range rows {
		width := row.tokenCount
		if width <= 0 || width > limit || index >= maxBatchRows ||
			width > maxPaddedTokens/(index+1) || width > maxAttentionCells/width/(index+1) {
			return index
		}
	}

	return len(rows)
}

func packRows(rows []batchRow) batchTensors {
	width := rows[len(rows)-1].tokenCount
	size := width * len(rows)
	batch := batchTensors{
		rows:  len(rows),
		width: width,
		ids:   make([]int64, size),
		mask:  make([]int64, size),
		types: make([]int64, size),
	}

	// Right padding keeps every token at its original position. Zero mask
	// entries exclude the padded positions from attention and mean pooling.
	for index, row := range rows {
		start := index * width
		copy(batch.ids[start:], row.inputIDs)
		copy(batch.mask[start:], row.attentionMask)
		copy(batch.types[start:], row.tokenTypeIDs)
	}

	return batch
}

// Package onnx implements the in-process ONNX Runtime embedding provider.
package onnx

/*
#cgo darwin LDFLAGS: -Wl,-rpath,@loader_path
#cgo linux LDFLAGS: -Wl,-rpath,$ORIGIN -ldl
#cgo pkg-config: onnxruntime
#include <stdlib.h>
#include "onnx_bridge.h"
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	goruntime "runtime"
	"sync"
	"unsafe"

	"goodkind.io/lm-semantic-search/indexmetrics"

	"goodkind.io/lm-semantic-search/embedding"
	"goodkind.io/lm-semantic-search/internal/adapterr"
	"goodkind.io/lm-semantic-search/internal/clock"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/metrics"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/offlinemodel"
)

const (
	onnxErrorBufferBytes = 2048
	onnxHealthToken      = "x"
)

// onnxProviderName is what this runtime calls itself, taken from the closed set
// so the name it reports is the same value the configuration parses to.
const onnxProviderName = model.EmbeddingProviderONNX

var (
	onnxRuntimesMutex sync.Mutex
	onnxRuntimes      = make(map[string]*inProcessONNXRuntime)
)

type onnxProvider struct {
	runtime *inProcessONNXRuntime
}

type inProcessONNXRuntime struct {
	session   *C.lms_onnx_session
	tokenizer *genericTokenizer
	preset    offlinemodel.Preset
	mutex     sync.Mutex // Protect the tokenizer while native inference runs independently.
	runs      *runLimiter
}

// NewProvider returns the in-process ONNX provider for the offline model the
// configuration selects. Providers that load the same model file share one
// runtime.
func NewProvider(
	ctx context.Context,
	cfg config.Config,
) (embedding.Provider, error) {
	return NewProviderForModel(ctx, cfg.OfflineEmbeddingModel, cfg.ModelCacheRoot)
}

// NewProviderForModel returns the in-process ONNX provider for one offline
// model preset. An empty modelName selects the default preset. cacheRoot is the
// directory that stores the downloaded model files.
func NewProviderForModel(
	ctx context.Context,
	modelName string,
	cacheRoot string,
) (embedding.Provider, error) {
	preset, err := offlinemodel.Resolve(modelName)
	if err != nil {
		slog.ErrorContext(
			ctx,
			"resolve offline embedding model failed",
			"model",
			modelName,
			"err",
			err,
		)
		return nil, fmt.Errorf("resolve offline embedding model: %w", err)
	}
	files, err := ensureModelFiles(ctx, http.DefaultClient, cacheRoot, preset, nil, nil)
	if err != nil {
		return nil, err
	}
	return providerForFiles(files, preset)
}

func providerForFiles(
	files cachedModelFiles,
	preset offlinemodel.Preset,
) (embedding.Provider, error) {
	onnxRuntimesMutex.Lock()
	defer onnxRuntimesMutex.Unlock()
	if runtime, found := onnxRuntimes[files.modelPath]; found {
		return &onnxProvider{runtime: runtime}, nil
	}
	if err := loadRuntimeLibraryLocked(); err != nil {
		return nil, err
	}
	runtime, err := initializeONNXRuntime(files, preset)
	if err != nil {
		return nil, err
	}
	onnxRuntimes[files.modelPath] = runtime
	return &onnxProvider{runtime: runtime}, nil
}

func initializeONNXRuntime(
	files cachedModelFiles,
	preset offlinemodel.Preset,
) (*inProcessONNXRuntime, error) {
	tokenizer, err := newGenericTokenizer(files.tokenizerPath, preset.MaximumTokens)
	if err != nil {
		return nil, err
	}

	modelPath := C.CString(files.modelPath)
	defer C.free(unsafe.Pointer(modelPath))
	errorBuffer := make([]byte, onnxErrorBufferBytes)
	// Concurrent runs share the session's worker pool. Reserve one caller
	// per run and bound the number of simultaneous attention tensors.
	const (
		maxRuns                = 3
		maxThreads             = 10
		maxAppleSiliconThreads = 4
		coresPerRun            = 2
	)
	cores := min(goruntime.GOMAXPROCS(0), goruntime.NumCPU())
	runs := min(maxRuns, (cores+coresPerRun-1)/coresPerRun)
	threads := min(maxThreads, cores-runs+1)
	if goruntime.GOOS == "darwin" && goruntime.GOARCH == "arm64" {
		// More workers cost CPU time during concurrent builds on Apple silicon.
		threads = min(threads, maxAppleSiliconThreads)
	}
	session := C.lms_onnx_session_create(
		modelPath,
		C.int(threads),
		(*C.char)(unsafe.Pointer(&errorBuffer[0])),
	)
	if session == nil {
		sessionErr := fmt.Errorf(
			"initialize ONNX Runtime for %q: %s",
			preset.Name,
			cErrorMessage(errorBuffer),
		)
		if closeErr := tokenizer.Close(); closeErr != nil {
			slog.Error(
				"close tokenizer after ONNX Runtime initialization failed",
				"model",
				preset.Name,
				"err",
				closeErr,
			)
			return nil, errors.Join(sessionErr, closeErr)
		}
		return nil, sessionErr
	}
	return &inProcessONNXRuntime{
		session:   session,
		tokenizer: tokenizer,
		preset:    preset,
		mutex:     sync.Mutex{},
		runs:      newRunLimiter(runs, hostIdleSampler()),
	}, nil
}

func (provider *onnxProvider) ProviderName() model.EmbeddingProvider {
	return onnxProviderName
}

func (provider *onnxProvider) Health(ctx context.Context) error {
	if _, err := provider.Embed(ctx, onnxHealthToken); err != nil {
		slog.WarnContext(ctx, "ONNX embedding provider health probe failed", "err", err)
		return fmt.Errorf("ONNX embedding provider health probe: %w", err)
	}
	return nil
}

// onnxEmbedOutcome is the result of embedding one input in process. An input the
// provider refused comes back carrying the rejection reason, a nil vector, and
// the token count when the input got far enough to be measured, so the caller
// reports it as skipped rather than embedding part of the content.
type onnxEmbedOutcome struct {
	vector     []float32
	tokenCount int
	rejection  onnxInputRejection
}

// Embed returns the vector for one input. An input the provider refuses is an
// error rather than a vector over part of the content, which matches the
// OpenAI-compatible provider's behavior for an input the endpoint rejects.
func (provider *onnxProvider) Embed(
	ctx context.Context,
	text string,
) ([]float32, error) {
	outcomes, err := provider.runtime.embed(ctx, []string{text})
	if err != nil {
		return nil, err
	}

	outcome := outcomes[0]
	if outcome.rejection != onnxInputAccepted {
		preset := provider.runtime.preset
		rejectionErr := provider.explainRejection(outcome, len(text))
		slog.WarnContext(
			ctx,
			"ONNX embedding input rejected without embedding",
			"model",
			preset.Name,
			"reason",
			string(outcome.rejection),
			"input_bytes",
			len(text),
			"reported_tokens",
			outcome.tokenCount,
			"model_max_tokens",
			preset.MaximumTokens,
			"err",
			rejectionErr,
		)
		return nil, fmt.Errorf(
			"generate ONNX embedding for %q: %w",
			preset.Name,
			adapterr.NewEmbedInputRejected(
				provider.clientRejection(outcome, len(text)),
				rejectionErr,
			),
		)
	}
	return outcome.vector, nil
}

// clientRejection renders one refused input for the client-visible error. Each
// reason names the limit that actually refused the input: the model's token
// window for an input the tokenizer measured, the byte ceiling for an input
// refused before tokenizing, and no limit at all for a NUL byte, which is not a
// size problem and would send the caller after the wrong fix if a limit were
// quoted beside it.
func (provider *onnxProvider) clientRejection(
	outcome onnxEmbedOutcome,
	inputBytes int,
) adapterr.EmbedInputRejection {
	reason := adapterr.EmbedRejectionReason(outcome.rejection)
	switch outcome.rejection {
	case onnxInputOverTokenLimit:
		return adapterr.EmbedInputRejection{
			Reason:   reason,
			Limit:    adapterr.EmbedLimitTokens,
			Measured: adapterr.ReportedFigure(outcome.tokenCount),
			Maximum:  adapterr.ReportedFigure(int(provider.runtime.preset.MaximumTokens)),
		}
	case onnxInputBytesExceeded:
		return adapterr.EmbedInputRejection{
			Reason:   reason,
			Limit:    adapterr.EmbedLimitBytes,
			Measured: adapterr.ReportedFigure(inputBytes),
			Maximum:  adapterr.ReportedFigure(provider.runtime.tokenizer.maximumInputBytes()),
		}
	case onnxInputContainsNUL, onnxInputEmpty, onnxInputAccepted:
		return adapterr.EmbedInputRejection{
			Reason:   reason,
			Limit:    adapterr.EmbedLimitNone,
			Measured: adapterr.UnreportedFigure(),
			Maximum:  adapterr.UnreportedFigure(),
		}
	default:
		return adapterr.EmbedInputRejection{
			Reason:   reason,
			Limit:    adapterr.EmbedLimitNone,
			Measured: adapterr.UnreportedFigure(),
			Maximum:  adapterr.UnreportedFigure(),
		}
	}
}

// The entry reports both token figures only for a rejection the tokenizer
// measured against the model's window. The provider refuses a NUL byte and an
// over-long input before tokenizing, and both figures are unreported for them.
func (provider *onnxProvider) skippedInput(
	index int,
	outcome onnxEmbedOutcome,
) embedding.SkippedInput {
	reportedTokens := adapterr.UnreportedFigure()
	maximumTokens := adapterr.UnreportedFigure()
	if outcome.rejection == onnxInputOverTokenLimit {
		reportedTokens = adapterr.ReportedFigure(outcome.tokenCount)
		maximumTokens = adapterr.ReportedFigure(int(provider.runtime.preset.MaximumTokens))
	}
	return embedding.SkippedInput{
		Index:          index,
		Reason:         adapterr.EmbedRejectionReason(outcome.rejection),
		ReportedTokens: reportedTokens,
		MaxTokens:      maximumTokens,
	}
}

// explainRejection states why one input was not embedded, naming the figure that
// blocked it so an operator can size the offending content.
func (provider *onnxProvider) explainRejection(
	outcome onnxEmbedOutcome,
	inputBytes int,
) error {
	switch outcome.rejection {
	case onnxInputEmpty:
		return errors.New("input carries no non-whitespace character, so there is nothing to embed")
	case onnxInputContainsNUL:
		return errors.New("input contains a NUL byte, which the tokenizer cannot read past")
	case onnxInputBytesExceeded:
		return fmt.Errorf(
			"input is %d bytes, over the %d-byte tokenizer bound",
			inputBytes,
			provider.runtime.tokenizer.maximumInputBytes(),
		)
	case onnxInputOverTokenLimit:
		return fmt.Errorf(
			"input is %d tokens, over the %d-token limit",
			outcome.tokenCount,
			provider.runtime.preset.MaximumTokens,
		)
	case onnxInputAccepted:
		// Unreachable: the caller asks for an explanation only after seeing a
		// rejection, and an accepted input carries none.
		return errors.New("input carries no rejection")
	default:
		return fmt.Errorf("input was rejected as %q", string(outcome.rejection))
	}
}

func (runtime *inProcessONNXRuntime) run(
	ctx context.Context,
	input batchTensors,
) ([]float32, error) {
	endWait := indexmetrics.Start("local.wait", "inputs", input.rows)
	select {
	case <-runtime.runs.available:
		endWait()
		defer runtime.runs.release()
	case <-ctx.Done():
		return nil, fmt.Errorf("wait for ONNX inference: %w", ctx.Err())
	}

	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("start ONNX inference: %w", err)
	}

	preset := runtime.preset
	dimension := int(preset.Dimension)
	if !input.valid() || dimension <= 0 || dimension > math.MaxInt/len(input.ids) {
		return nil, errInvalidBatch
	}

	output := make([]float32, len(input.ids)*dimension)
	var outputCount C.size_t

	errorBuffer := make([]byte, onnxErrorBufferBytes)
	useTokenTypeIDs := C.int(0)
	if preset.UsesTokenTypeIDs {
		useTokenTypeIDs = 1
	}

	endRun := indexmetrics.Start("local.inference", "inputs", input.rows)
	result := C.lms_onnx_run(
		runtime.session,
		(*C.int64_t)(unsafe.Pointer(&input.ids[0])),
		(*C.int64_t)(unsafe.Pointer(&input.mask[0])),
		(*C.int64_t)(unsafe.Pointer(&input.types[0])),
		useTokenTypeIDs,
		C.size_t(input.rows),
		C.size_t(input.width),
		C.size_t(dimension),
		(*C.float)(unsafe.Pointer(&output[0])),
		C.size_t(len(output)),
		&outputCount,
		(*C.char)(unsafe.Pointer(&errorBuffer[0])),
		C.size_t(len(errorBuffer)),
	)
	endRun()
	if result != 0 {
		err := fmt.Errorf("%w %q: %s", errInference, preset.Name, cErrorMessage(errorBuffer))
		slog.ErrorContext(ctx, "ONNX inference failed", "model", preset.Name, "err", err)

		return nil, err
	}

	if int(outputCount) != len(output) {
		return nil, errInvalidBatch
	}

	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("finish ONNX inference: %w", err)
	}

	return output, nil
}

func (provider *onnxProvider) EmbedBatch(
	ctx context.Context,
	texts []string,
) (result embedding.BatchResult, err error) {
	if len(texts) == 0 {
		return embedding.BatchResult{Vectors: nil, Skipped: nil}, nil
	}

	start := clock.Now()
	metrics.EmbedBatchStarted()
	defer func() {
		metrics.EmbedBatchDone(len(texts), clock.Now().Sub(start), err != nil)
	}()

	// The provider reports every refused input as skipped, with a nil vector
	// and its reason code. A returned vector always covers the whole input, and
	// the split-and-retry loop of the caller divides an input that does not
	// fit.
	outcomes, err := provider.runtime.embed(ctx, texts)
	if err != nil {
		return embedding.BatchResult{}, err
	}

	vectors := make([][]float32, len(texts))
	var skipped []embedding.SkippedInput
	refusedEmpty := 0
	for index, outcome := range outcomes {
		if outcome.rejection != onnxInputAccepted {
			if outcome.rejection == onnxInputEmpty {
				refusedEmpty++
			}
			skipped = append(skipped, provider.skippedInput(index, outcome))
			continue
		}
		vectors[index] = outcome.vector
	}
	if refusedEmpty > 0 {
		metrics.EmbedInputsRefusedEmpty(refusedEmpty)
	}
	return embedding.BatchResult{Vectors: vectors, Skipped: skipped}, nil
}

func poolAndNormalize(
	tokenEmbeddings []float32,
	attentionMask []int64,
	dimension int,
	pooling offlinemodel.Pooling,
) ([]float32, error) {
	if dimension <= 0 ||
		len(tokenEmbeddings) < dimension ||
		len(tokenEmbeddings)%dimension != 0 {
		return nil, fmt.Errorf("ONNX embedding tensor has an invalid shape")
	}
	tokenCount := len(tokenEmbeddings) / dimension
	if len(attentionMask) != tokenCount {
		return nil, fmt.Errorf(
			"ONNX attention mask has %d values for %d tokens",
			len(attentionMask),
			tokenCount,
		)
	}

	vector := make([]float32, dimension)
	switch pooling {
	case offlinemodel.PoolingCLS:
		copy(vector, tokenEmbeddings[:dimension])
	case offlinemodel.PoolingMean:
		attendedTokenCount := 0
		for tokenIndex, attended := range attentionMask {
			if attended == 0 {
				continue
			}
			offset := tokenIndex * dimension
			for dimensionIndex := range vector {
				vector[dimensionIndex] += tokenEmbeddings[offset+dimensionIndex]
			}
			attendedTokenCount++
		}
		if attendedTokenCount == 0 {
			return nil, fmt.Errorf("ONNX attention mask contains no attended tokens")
		}
		inverseTokenCount := float32(1) / float32(attendedTokenCount)
		for dimensionIndex := range vector {
			vector[dimensionIndex] *= inverseTokenCount
		}
	default:
		return nil, fmt.Errorf("ONNX pooling mode %q is not supported", pooling)
	}

	var squaredNorm float64
	for dimensionIndex := range vector {
		squaredNorm += float64(vector[dimensionIndex]) *
			float64(vector[dimensionIndex])
	}
	if squaredNorm == 0 {
		return nil, fmt.Errorf("ONNX embedding model returned a zero vector")
	}
	inverseNorm := float32(1 / math.Sqrt(squaredNorm))
	for dimensionIndex := range vector {
		vector[dimensionIndex] *= inverseNorm
	}
	return vector, nil
}

func cErrorMessage(buffer []byte) string {
	for index, value := range buffer {
		if value == 0 {
			return string(buffer[:index])
		}
	}
	return string(buffer)
}

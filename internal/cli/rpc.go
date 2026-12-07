package cli

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"os/signal"
	"syscall"

	daemonclient "goodkind.io/lm-semantic-search/client"
	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/response"
	grpcstatus "google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
)

var errNegativeSearchLimit = errors.New("limit must be non-negative")

type protoMessage = proto.Message

type rpcCall func(context.Context, pb.SemanticSearchDaemonServiceClient) (protoMessage, error)

type messageError struct {
	message string
}

func (err *messageError) Error() string {
	return err.message
}

// resolveClientInfo builds the caller metadata every daemon RPC carries. It
// owns the log line and the wrapping for that failure, so each command can
// surface the error with a bare return instead of repeating both.
func resolveClientInfo() (*pb.ClientInfo, error) {
	clientInfo, err := response.CurrentClientInfo()
	if err != nil {
		slog.Error("resolve client info failed", "err", err)

		return nil, fmt.Errorf("resolve client info: %w", err)
	}

	return clientInfo, nil
}

// callDaemon dials the daemon, runs one RPC, and returns the raw proto reply.
// It is the shared seam under callAndPrint and the interactive list view, so
// the TUI can fetch records without the print step double-emitting output.
func callDaemon[T protoMessage](
	options cliOptions,
	call func(context.Context, pb.SemanticSearchDaemonServiceClient) (T, error),
) (T, error) {
	var emptyReply T

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	connection, client, err := daemonclient.DialDaemon(ctx, options.socketPath)
	if err != nil {
		slog.Error("dial daemon failed", "socket_path", options.socketPath, "err", err)

		return emptyReply, fmt.Errorf("dial daemon: %w", err)
	}

	defer func() { _ = connection.Close() }()

	result, err := call(ctx, client)
	if err != nil {
		slog.Error("daemon RPC failed", "socket_path", options.socketPath, "err", err)

		return emptyReply, formatCallError(err)
	}

	return result, nil
}

func callAndPrint(options cliOptions, call rpcCall) error {
	result, err := callDaemon(options, call)
	if err != nil {
		return err
	}

	return printResponse(options, result)
}

func printResponse(options cliOptions, result protoMessage) error {
	formatted, err := response.FormatProto(options.outputMode, result)
	if err != nil {
		slog.Error("format response failed", "err", err)

		return fmt.Errorf("format response: %w", err)
	}

	_, err = fmt.Fprintf(os.Stdout, "%s\n", formatted)
	if err != nil {
		return fmt.Errorf("write response output: %w", err)
	}

	return nil
}

func formatCallError(err error) error {
	grpcErr, ok := grpcstatus.FromError(err)
	if ok {
		return &messageError{message: grpcErr.Message()}
	}

	return &messageError{message: err.Error()}
}

func safeSearchLimit(limit int) (int32, error) {
	if limit < 0 {
		return 0, errNegativeSearchLimit
	}

	if limit > math.MaxInt32 {
		return 0, &messageError{message: fmt.Sprintf("limit %d exceeds int32", limit)}
	}

	return int32(limit), nil
}

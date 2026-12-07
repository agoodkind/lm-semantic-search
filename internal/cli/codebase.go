package cli

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"time"

	"github.com/spf13/cobra"
	"golang.org/x/term"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/response"
	"goodkind.io/lm-semantic-search/internal/wait"
)

const (
	pathOrIDArgumentHelp = "  PATH|ID    A codebase path, a symlink to it, or its codebase id"
	defaultWaitTimeout   = 5 * time.Minute
	defaultSearchLimit   = 10
)

var (
	errWaitFlagRequiresHumanOutput = errors.New("--wait requires human output mode")
	errWaitRequiresHumanOutput     = errors.New("wait requires human output mode")
)

type codebaseIndexFlagValues struct {
	force             bool
	splitterType      string
	ignorePatterns    []string
	includeSubmodules []string
	sourcePath        string
	startingCommit    string
	waitTimeout       time.Duration
	scheduling        schedulingFlagValues
}

func newCodebaseCmd(options *rootOptions) *cobra.Command {
	codebase := &cobra.Command{
		Use:   "codebase",
		Short: "Inspect and mutate tracked codebases",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return cmd.Help()
		},
	}
	codebase.AddCommand(newCodebaseListCmd(options))
	codebase.AddCommand(newCodebaseStatusCmd(options))
	codebase.AddCommand(newCodebaseIndexCmd(options))
	codebase.AddCommand(newCodebaseSyncCmd(options))
	codebase.AddCommand(newCodebasePriorityCmd(options))
	codebase.AddCommand(newCodebaseQuietCmd(options))
	codebase.AddCommand(newCodebaseWaitCmd(options))
	codebase.AddCommand(newCodebaseSearchCmd(options))
	codebase.AddCommand(newCodebaseClearCmd(options))

	return codebase
}

func newCodebaseListCmd(options *rootOptions) *cobra.Command {
	return &cobra.Command{
		Use:   "list",
		Short: "List tracked codebases",
		Args:  requireNoArgs("codebase list"),
		Example: strings.Join(
			[]string{
				"  lm-semantic-search codebase list",
				"  lm-semantic-search --json codebase list",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			cliOpts := options.cliOptions()
			if cliOpts.outputMode == response.ModeHuman && term.IsTerminal(int(os.Stdout.Fd())) {
				return runCodebaseListTUI(cliOpts)
			}

			return callAndPrint(
				cliOpts,
				func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
					protoMessage,
					error,
				) {
					return client.ListIndexes(ctx, &pb.ListIndexesRequest{})
				},
			)
		},
	}
}

func newCodebaseStatusCmd(options *rootOptions) *cobra.Command {
	return &cobra.Command{
		Use:   "status PATH|ID",
		Short: "Show indexing status for one codebase path",
		Long: strings.Join(
			[]string{
				"Show indexing status for one codebase path.",
				"",
				argumentsHeading,
				pathOrIDArgumentHelp,
			},
			"\n",
		),
		Args: requireExactArgs("codebase status requires PATH", 1),
		Example: strings.Join(
			[]string{
				"  lm-semantic-search codebase status /abs/path/to/repo",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			clientInfo, err := resolveClientInfo()
			if err != nil {
				return err
			}

			return callAndPrint(
				options.cliOptions(),
				func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
					protoMessage,
					error,
				) {
					return client.GetIndex(
						ctx,
						&pb.GetIndexRequest{Path: args[0], Client: clientInfo},
					)
				},
			)
		},
	}
}

func newCodebaseIndexCmd(options *rootOptions) *cobra.Command {
	flagValues := &codebaseIndexFlagValues{
		force:             false,
		splitterType:      "",
		ignorePatterns:    nil,
		includeSubmodules: nil,
		sourcePath:        "",
		startingCommit:    "",
		waitTimeout:       0,
		scheduling: schedulingFlagValues{
			priority:  "",
			quiet:     false,
			idleAfter: 0,
		},
	}

	cmd := &cobra.Command{
		Use:   "index PATH|ID",
		Short: "Start background indexing for one codebase",
		Long: strings.Join(
			[]string{
				"Start background indexing for one codebase.",
				"",
				argumentsHeading,
				pathOrIDArgumentHelp,
			},
			"\n",
		),
		Args: requireExactArgs("codebase index requires PATH", 1),
		Example: strings.Join(
			[]string{
				"  lm-semantic-search codebase index /abs/path/to/repo",
				"  lm-semantic-search codebase index /abs/path/to/repo --force",
				"  lm-semantic-search codebase index /abs/path/to/repo --splitter ast",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			clientInfo, err := resolveClientInfo()
			if err != nil {
				return err
			}

			cliOpts := options.cliOptions()
			if flagValues.waitTimeout > 0 && cliOpts.outputMode != response.ModeHuman {
				return errWaitFlagRequiresHumanOutput
			}

			schedulingPolicy, err := schedulingPolicyPatch(cmd, flagValues.scheduling)
			if err != nil {
				return err
			}

			request := newStartIndexRequest(args[0], clientInfo, flagValues, schedulingPolicy)

			result, err := callDaemon(
				cliOpts,
				func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
					*pb.StartIndexResponse,
					error,
				) {
					return client.StartIndex(ctx, request)
				},
			)
			if err != nil {
				return err
			}

			if err := printResponse(cliOpts, result); err != nil {
				return err
			}

			if flagValues.waitTimeout > 0 {
				return watchJob(cliOpts, result.GetJobId(), flagValues.waitTimeout)
			}

			return nil
		},
	}
	flagValues.addFlags(cmd)

	return cmd
}

func (values *codebaseIndexFlagValues) addFlags(command *cobra.Command) {
	command.Flags().BoolVar(&values.force, "force", false, "force reindex even if already indexed")
	command.Flags().StringVar(&values.splitterType, "splitter", "", "splitter type: ast|langchain")
	command.Flags().StringArrayVar(
		&values.ignorePatterns,
		"ignore",
		nil,
		"ignore pattern to exclude",
	)
	command.Flags().StringArrayVar(
		&values.includeSubmodules,
		"include-submodule",
		nil,
		"submodule name or path to include",
	)
	command.Flags().StringVar(
		&values.sourcePath,
		"source-path",
		"",
		"Record the source worktree path or codebase identifier in the same Git repository. "+
			"Omit the flag to preserve the stored source.",
	)
	command.Flags().StringVar(
		&values.startingCommit,
		"starting-commit",
		"",
		"Record the known starting commit. "+
			"The daemon rejects the request when the target has no stored source path "+
			"and the request supplies no source path. "+
			"Omit the flag to preserve the stored value.",
	)
	command.Flags().DurationVar(
		&values.waitTimeout,
		"wait",
		0,
		"attach to the job and render progress; value needs the = form (--wait=30s), bare --wait uses 5m",
	)
	command.Flags().Lookup("wait").NoOptDefVal = "5m"
	values.scheduling.addFlags(command)
}

func newStartIndexRequest(
	path string,
	clientInfo *pb.ClientInfo,
	flagValues *codebaseIndexFlagValues,
	schedulingPolicy *pb.SchedulingPolicyPatch,
) *pb.StartIndexRequest {
	request := &pb.StartIndexRequest{
		Path:              path,
		Force:             flagValues.force,
		Splitter:          nil,
		IgnorePatterns:    flagValues.ignorePatterns,
		Client:            clientInfo,
		IncludeSubmodules: flagValues.includeSubmodules,
		MaxJobChunks:      0,
		MaxJobBytes:       0,
		SchedulingPolicy:  schedulingPolicy,
		SourcePath:        flagValues.sourcePath,
		StartingCommit:    flagValues.startingCommit,
	}
	if flagValues.splitterType != "" {
		request.Splitter = &pb.SplitterConfig{
			Type:      flagValues.splitterType,
			ChunkSize: 0,
			Overlap:   0,
		}
	}

	return request
}

func newCodebaseSyncCmd(options *rootOptions) *cobra.Command {
	var waitTimeout time.Duration
	var schedulingFlags schedulingFlagValues

	cmd := &cobra.Command{
		Use:   "sync PATH|ID",
		Short: "Start an incremental sync for one tracked codebase",
		Long: strings.Join(
			[]string{
				"Start an incremental sync for one tracked codebase.",
				"",
				argumentsHeading,
				pathOrIDArgumentHelp,
			},
			"\n",
		),
		Args: requireExactArgs("codebase sync requires PATH", 1),
		Example: strings.Join(
			[]string{
				"  lm-semantic-search codebase sync /abs/path/to/repo",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			clientInfo, err := resolveClientInfo()
			if err != nil {
				return err
			}

			cliOpts := options.cliOptions()
			if waitTimeout > 0 && cliOpts.outputMode != response.ModeHuman {
				return errWaitFlagRequiresHumanOutput
			}

			schedulingPolicy, err := schedulingPolicyPatch(cmd, schedulingFlags)
			if err != nil {
				return err
			}

			result, err := callDaemon(
				cliOpts,
				func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
					*pb.SyncIndexResponse,
					error,
				) {
					return client.SyncIndex(
						ctx,
						&pb.SyncIndexRequest{
							Path:             args[0],
							Client:           clientInfo,
							SchedulingPolicy: schedulingPolicy,
						},
					)
				},
			)
			if err != nil {
				return err
			}

			if err := printResponse(cliOpts, result); err != nil {
				return err
			}

			if waitTimeout > 0 {
				return watchJob(cliOpts, result.GetJobId(), waitTimeout)
			}

			return nil
		},
	}
	cmd.Flags().DurationVar(
		&waitTimeout,
		"wait",
		0,
		"attach to the job and render progress; value needs the = form (--wait=30s), bare --wait uses 5m",
	)
	cmd.Flags().Lookup("wait").NoOptDefVal = "5m"
	schedulingFlags.addFlags(cmd)

	return cmd
}

func newCodebaseWaitCmd(options *rootOptions) *cobra.Command {
	var waitTimeout time.Duration

	cmd := &cobra.Command{
		Use:   "wait PATH|ID",
		Short: "Wait for one codebase to become searchable",
		Long: strings.Join(
			[]string{
				"Wait for one codebase to become searchable.",
				"",
				"This command polls the indexing status until the codebase is ready for",
				"search, reaches a terminal nonready state, the timeout expires, or the",
				"command is interrupted. The operation is read-only and never starts",
				"or mutates an index.",
				"",
				argumentsHeading,
				pathOrIDArgumentHelp,
			},
			"\n",
		),
		Args: requireExactArgs("codebase wait requires PATH|ID", 1),
		Example: strings.Join(
			[]string{
				"  lm-semantic-search codebase wait /abs/path/to/repo",
				"  lm-semantic-search codebase wait /abs/path/to/repo --wait-timeout 1m",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			cliOpts := options.cliOptions()
			if cliOpts.outputMode != response.ModeHuman {
				return errWaitRequiresHumanOutput
			}

			result, err := wait.ForIndexStatus(
				cmd.Context(),
				cliOpts.socketPath,
				args[0],
				waitTimeout,
			)
			if err != nil {
				// The last status the daemon answered still tells the operator how
				// far the build got, so print it before surfacing the failure.
				if result != nil {
					if printErr := printResponse(cliOpts, result); printErr != nil {
						return printErr
					}
				}

				slog.ErrorContext(
					cmd.Context(),
					"wait for indexing failed",
					"path",
					args[0],
					"err",
					err,
				)

				return fmt.Errorf("wait for indexing: %w", err)
			}

			return printResponse(cliOpts, result)
		},
	}
	cmd.Flags().DurationVar(&waitTimeout, "wait-timeout", defaultWaitTimeout, "timeout for waiting")

	return cmd
}

func newCodebaseSearchCmd(options *rootOptions) *cobra.Command {
	var limit int
	var extensions []string

	cmd := &cobra.Command{
		Use:   "search PATH|ID QUERY",
		Short: "Search one indexed codebase",
		Long: strings.Join(
			[]string{
				"Search one indexed codebase.",
				"",
				argumentsHeading,
				pathOrIDArgumentHelp,
				"  QUERY      Natural-language search query",
			},
			"\n",
		),
		Args: requireExactArgs(
			"codebase search requires PATH and QUERY",
			pathAndValueArgumentCount,
		),
		Example: strings.Join(
			[]string{
				"  lm-semantic-search codebase search /abs/path/to/repo \"indexing flow\"",
				"  lm-semantic-search codebase search /abs/path/to/repo splitter --limit 5",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			clientInfo, err := resolveClientInfo()
			if err != nil {
				return err
			}

			searchLimit, err := safeSearchLimit(limit)
			if err != nil {
				return err
			}

			return callAndPrint(
				options.cliOptions(),
				func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
					protoMessage,
					error,
				) {
					return client.SearchCode(
						ctx,
						&pb.SearchCodeRequest{
							Path:            args[0],
							Query:           args[1],
							Limit:           searchLimit,
							ExtensionFilter: extensions,
							Client:          clientInfo,
						},
					)
				},
			)
		},
	}
	cmd.Flags().IntVar(&limit, "limit", defaultSearchLimit, "maximum number of results")
	cmd.Flags().StringArrayVar(&extensions, "extension", nil, "file extension filter")

	return cmd
}

func newCodebaseClearCmd(options *rootOptions) *cobra.Command {
	return &cobra.Command{
		Use:   "clear PATH|ID",
		Short: "Clear one tracked codebase",
		Long: strings.Join(
			[]string{
				"Clear one tracked codebase.",
				"",
				argumentsHeading,
				pathOrIDArgumentHelp,
			},
			"\n",
		),
		Args: requireExactArgs("codebase clear requires PATH", 1),
		Example: strings.Join(
			[]string{
				"  lm-semantic-search codebase clear /abs/path/to/repo",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			clientInfo, err := resolveClientInfo()
			if err != nil {
				return err
			}

			return callAndPrint(
				options.cliOptions(),
				func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
					protoMessage,
					error,
				) {
					return client.ClearIndex(
						ctx,
						&pb.ClearIndexRequest{Path: args[0], Client: clientInfo},
					)
				},
			)
		},
	}
}

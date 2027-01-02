// Package daemonapp runs the local gRPC daemon process.
package daemonapp

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"goodkind.io/gklog"
	"goodkind.io/gklog/correlation"
	"goodkind.io/gklog/version"
	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/cbm"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/daemon"
	"goodkind.io/lm-semantic-search/internal/debugserver"
	"goodkind.io/lm-semantic-search/internal/embedding/onnx"
	"goodkind.io/lm-semantic-search/internal/grpcutil"
	"goodkind.io/lm-semantic-search/internal/logcleanup"
	"goodkind.io/lm-semantic-search/internal/metrics"
	"goodkind.io/lm-semantic-search/internal/store"
	"goodkind.io/lm-semantic-search/internal/updateopts"
	"google.golang.org/grpc"
)

const (
	exitCodeSuccess = 0
	exitCodeFailure = 1
)

// Run runs the daemon process for the arguments in [os.Args].
//
// The version argument prints the daemon version, the sandbox argument runs
// an isolated daemon, and any other arguments start the daemon. Run returns
// exit status 1 when the selected mode fails and 0 otherwise.
//
// Example exit status when the daemon fails to start:
//
//	1
func Run() int {
	if len(os.Args) > 1 && os.Args[1] == cbm.WorkerCommand {
		ctx := context.Background()
		done := make(chan error, 1)
		goSafe(
			ctx,
			func() {
				var signal [1]byte
				_, err := os.Stdin.Read(signal[:])
				done <- errors.Join(io.EOF, err)
			},
		)
		goSafe(ctx, func() { done <- cbm.RunWorker(ctx, os.Args[2:]) })
		if err := <-done; err != nil {
			slog.Error("graph build failed", "err", err)

			return exitCodeFailure
		}

		return exitCodeSuccess
	}

	if len(os.Args) > 1 && os.Args[1] == "version" {
		if err := runVersion(os.Stdout); err != nil {
			_, _ = fmt.Fprintf(os.Stderr, "Error: %v\n", err)

			return exitCodeFailure
		}

		return exitCodeSuccess
	}

	// The subcommand is consumed here rather than through the flag package,
	// which treats a bare word as the end of the flags it will parse.
	if len(os.Args) > 1 && os.Args[1] == sandboxCommandName {
		rootContext := installCorrelationLogger("daemon-sandbox")
		if err := runSandbox(rootContext, os.Args[2:]); err != nil {
			slog.ErrorContext(rootContext, "sandbox failed", "err", err)
			_, _ = fmt.Fprintf(os.Stderr, "Error: %v\n", err)

			return exitCodeFailure
		}

		return exitCodeSuccess
	}

	rootContext := installCorrelationLogger("daemon-boot")
	if err := run(rootContext); err != nil {
		slog.ErrorContext(rootContext, "daemon failed", "err", err)

		return exitCodeFailure
	}

	return exitCodeSuccess
}

// runVersion opens ONNX Runtime before writing the daemon version.
// The installer and update apply use version to check each staged daemon.
// runVersion returns an error without writing output if the library cannot
// open.
func runVersion(writer io.Writer) error {
	if _, err := onnx.LoadRuntimeLibrary(); err != nil {
		slog.Error("open ONNX Runtime for version failed", "err", err)

		return fmt.Errorf("open ONNX Runtime: %w", err)
	}

	return writeVersion(writer)
}

func writeVersion(writer io.Writer) error {
	_, err := fmt.Fprintf(
		writer,
		"version: %s commit=%s build_time=%s\n",
		version.String(),
		version.Commit,
		version.BuildTime,
	)
	if err != nil {
		slog.Error("write version output failed", "err", err)

		return fmt.Errorf("write version output: %w", err)
	}

	return nil
}

func correlationHandlerOptions() correlation.HandlerOptions {
	return correlation.HandlerOptions{
		Strict:   true,
		Required: []string{"trace_id", "span_id"},
	}
}

// installCorrelationLogger wraps the default JSON slog handler with a
// correlation handler in strict mode and returns a root context that
// carries the given origin so boot records inherit a trace_id. The boot
// logger writes only to stderr; once the state paths are known,
// installConcernRouter swaps in per-concern files.
func installCorrelationLogger(origin string) context.Context {
	jsonHandler := slog.NewJSONHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo})
	slog.SetDefault(slog.New(correlation.SlogHandler(jsonHandler, correlationHandlerOptions())))
	rootCorrelation := correlation.New("").WithIdentityAttributes(correlation.IdentityAttribute{
		Key:   "origin",
		Value: origin,
	})

	return correlation.WithContext(context.Background(), rootCorrelation)
}

// minRotationMB is the smallest whole-megabyte cap gklog rotation accepts, so
// a sub-megabyte configured cap still rotates rather than falling back to
// gklog's zero-value default.
const minRotationMB = 1

const bytesPerMegabyte = 1024 * 1024

// rotationConfig converts the configured per-file byte cap into gklog's
// whole-megabyte RotationConfig. It is populated (non-empty) so both the
// per-concern files and the combined service log rotate on write instead of
// growing unbounded.
func rotationConfig(cfg config.Config) gklog.RotationConfig {
	maxSizeMB := max(int(cfg.LogRotationMaxBytes/bytesPerMegabyte), minRotationMB)

	return gklog.RotationConfig{
		MaxSizeMB:  maxSizeMB,
		MaxBackups: 0,
		MaxAgeDays: 0,
		Compress:   nil,
		LocalTime:  nil,
	}
}

// installConcernRouter swaps the default logger so records fan out to
// per-concern rotating JSONL files under logsDir, and routes the combined
// service stream through a rotating gklog file at logPath instead of raw
// stderr, so the top-level combined log is bounded too. The combined file
// handle is released at process exit, matching the per-concern files the router
// opens lazily. The concern is the first dot-separated segment of each message;
// the daemon concern catches anything without a dot.
func installConcernRouter(root, logsDir, logPath string, rot gklog.RotationConfig) {
	combined := gklog.FileJSON(logPath, slog.LevelInfo, rot)
	router := gklog.NewRouter(
		logsDir,
		slog.LevelInfo,
		gklog.NewTeeHandler(combined, activityHandler(root, combined)),
		gklog.RouterOptions{
			FallbackConcern: "daemon",
			Rotation:        rot,
			ConcernAttr:     "",
			PathForConcern:  nil,
			LevelForConcern: nil,
		},
	)
	slog.SetDefault(slog.New(correlation.SlogHandler(router, correlationHandlerOptions())))
}

func parseCommandLineConfig(cfg config.Config) config.Config {
	socketPath := flag.String("socket", cfg.SocketPath, "unix socket path")
	stateRoot := flag.String("state-root", cfg.StateRoot, "state root")
	profile := flag.String("profile", cfg.Profile, "runtime profile: standard, offline or dual")
	offlineEmbeddingModel := flag.String(
		"offline-embedding-model",
		cfg.OfflineEmbeddingModel,
		"offline embedding model: embeddinggemma or bge-small",
	)
	flag.Parse()

	cfg.Profile = *profile
	cfg.OfflineEmbeddingModel = *offlineEmbeddingModel
	cfg = config.ApplyProfile(cfg)

	return applyStatePaths(cfg, *stateRoot, *socketPath)
}

func run(rootContext context.Context) error {
	slog.InfoContext(rootContext, "start daemon")

	cfg, err := config.Default()
	if err != nil {
		slog.ErrorContext(rootContext, "load config failed", "err", err)

		return fmt.Errorf("load default config: %w", err)
	}

	cfg = parseCommandLineConfig(cfg)

	for _, path := range []string{
		cfg.StateRoot,
		cfg.SocketsDir,
		cfg.LogsDir,
		cfg.MerkleDir,
		cfg.LocksDir,
		cfg.ChunksDir,
	} {
		if err := store.EnsureDir(path); err != nil {
			slog.ErrorContext(
				rootContext,
				"ensure state directory failed",
				"path",
				path,
				"err",
				err,
			)

			return fmt.Errorf("ensure state directory %s: %w", path, err)
		}
	}

	return serve(rootContext, cfg, updateSchedulerByBuild)
}

// updateSchedulerPolicy selects whether serve starts the automatic update
// scheduler.
type updateSchedulerPolicy int

const (
	// updateSchedulerByBuild starts the scheduler when the build is a release
	// artifact. The installed daemon uses it.
	updateSchedulerByBuild updateSchedulerPolicy = iota + 1
	// updateSchedulerNever never starts the scheduler. A sandbox daemon uses
	// it. The scheduler replaces binaries in the executable's directory, and a
	// sandbox started from the install directory would replace the production
	// binaries.
	updateSchedulerNever
)

// serve runs the daemon against an already-resolved configuration and returns
// when the process is signalled, a client asks it to stop, or serving fails. It
// is split from run so a throwaway daemon runs the same serving path rather
// than a reduced copy of it. The configuration root and the update scheduler
// policy are the differences between an installed daemon and a sandbox.
func serve(
	rootContext context.Context,
	cfg config.Config,
	updatePolicy updateSchedulerPolicy,
) error {
	var err error
	installConcernRouter(cfg.StateRoot, cfg.LogsDir, cfg.LogPath, rotationConfig(cfg))
	metrics.Register()

	logDaemonIdentity(rootContext, cfg)

	listener, err := listenOnSocket(rootContext, cfg)
	if err != nil {
		return err
	}

	defer func() { _ = listener.Close() }()

	manager, err := daemon.NewManager(rootContext, cfg)
	if err != nil {
		slog.ErrorContext(rootContext, "create manager failed", "err", err)

		return fmt.Errorf("create manager: %w", err)
	}

	defer closeManager(rootContext, manager)
	manager.UseGraphWorker(cbm.Build)

	runtimeContext, cancelRuntime := context.WithCancel(rootContext)
	defer cancelRuntime()
	manager.ResumeOrphanedJobs(runtimeContext)
	daemon.NewBackgroundSync(cfg, manager).Start(runtimeContext)
	// The remote-backend self-check runs in the background and never gates
	// serving. Local stores skip it because a read may perform crash recovery,
	// and ONNX configurations skip it because native inference cannot guarantee
	// cancellation.
	manager.StartBootSelfCheck(runtimeContext)
	startLogRetentionSweep(runtimeContext, cfg)

	metrics.StartReporter(
		runtimeContext,
		time.Duration(cfg.PerfCountersIntervalMS)*time.Millisecond,
	)
	var debugSrv *debugserver.Server
	if cfg.DebugListenerEnabled {
		if debugSrv, err = startDebugServer(runtimeContext, cfg, manager); err != nil {
			return err
		}

		defer stopDebugServer(rootContext, debugSrv)
	}

	shutdownCh := make(chan struct{}, 1)
	server := newDaemonGRPCServer(manager, shutdownCh)
	if updatePolicy == updateSchedulerByBuild {
		startUpdateScheduler(runtimeContext, cfg, shutdownCh)
	} else {
		slog.InfoContext(rootContext, "update scheduler disabled; sandbox daemon")
	}

	serveErrCh := make(chan error, 1)
	goSafe(
		rootContext,
		func() {
			if serveErr := server.Serve(listener); serveErr != nil {
				serveErrCh <- fmt.Errorf("serve gRPC on %s: %w", cfg.SocketPath, serveErr)
			}
		},
	)

	signalCh := make(chan os.Signal, 1)
	signal.Notify(signalCh, syscall.SIGINT, syscall.SIGTERM)

	select {
	case err := <-serveErrCh:
		cancelRuntime()
		server.Stop()

		return err
	case <-signalCh:
	case <-shutdownCh:
	// Serving also ends when the caller cancels the context it passed. Without
	// this the context is accepted and then ignored, so a caller that decides
	// this process should stop has no way to say so except a signal.
	case <-rootContext.Done():
	}

	cancelRuntime()
	server.GracefulStop()

	return nil
}

func listenOnSocket(ctx context.Context, cfg config.Config) (net.Listener, error) {
	if err := refuseIfDaemonAlreadyServing(ctx, cfg.SocketPath); err != nil {
		return nil, err
	}

	if err := os.RemoveAll(cfg.SocketPath); err != nil {
		slog.ErrorContext(ctx, "remove stale socket failed", "path", cfg.SocketPath, "err", err)

		return nil, fmt.Errorf("remove stale socket %s: %w", cfg.SocketPath, err)
	}

	listenConfig := net.ListenConfig{}
	listener, err := listenConfig.Listen(ctx, "unix", cfg.SocketPath)
	if err != nil {
		slog.ErrorContext(ctx, "listen on unix socket failed", "path", cfg.SocketPath, "err", err)

		return nil, fmt.Errorf("listen on unix socket %s: %w", cfg.SocketPath, err)
	}

	return listener, nil
}

func closeManager(ctx context.Context, manager *daemon.Manager) {
	closeContext, cancelClose := context.WithTimeout(
		context.WithoutCancel(ctx),
		managerCloseTimeout,
	)
	defer cancelClose()
	if closeErr := manager.Close(closeContext); closeErr != nil {
		slog.ErrorContext(ctx, "close manager failed", "err", closeErr)
	}
}

func newDaemonGRPCServer(manager *daemon.Manager, shutdownCh chan<- struct{}) *grpc.Server {
	server := grpc.NewServer(
		grpc.MaxRecvMsgSize(grpcutil.MaxMessageBytes),
		grpc.MaxSendMsgSize(grpcutil.MaxMessageBytes),
	)
	pb.RegisterSemanticSearchDaemonServiceServer(
		server,
		daemon.NewGRPCServer(
			manager,
			func() {
				select {
				case shutdownCh <- struct{}{}:
				default:
				}
			},
		),
	)

	return server
}

func logDaemonIdentity(ctx context.Context, cfg config.Config) {
	slog.InfoContext(
		ctx,
		"daemon identity",
		"build",
		version.String(),
		"commit",
		version.Commit,
		"socket",
		cfg.SocketPath,
		"state_root",
		cfg.StateRoot,
		"pid",
		os.Getpid(),
		"milvus_collection_load_wait_timeout_ms",
		cfg.MilvusCollectionLoadWaitTimeoutMS,
		"milvus_collection_idle_timeout_ms",
		cfg.MilvusCollectionIdleTimeoutMS,
	)
}

// startLogRetentionSweep launches the background log retention walker. It runs
// off the log-write path: rotation happens on write via gklog, while this
// walker deletes rotated backups past the retention budget on ctx cancellation
// or its interval. The walker stops when the runtime context cancels at
// shutdown.
func startLogRetentionSweep(ctx context.Context, cfg config.Config) {
	interval := time.Duration(cfg.LogCleanupIntervalMS) * time.Millisecond
	// The combined log lives under LogsDir today, but sweep its own directory
	// explicitly too so an overridden CLAUDE_CONTEXTD_LOG_PATH pointing outside
	// LogsDir still has its rotated backups retained rather than growing unbounded.
	// Dedupe so the common case (both resolve to LogsDir) runs a single walker.
	roots := map[string]struct{}{
		cfg.LogsDir:               {},
		filepath.Dir(cfg.LogPath): {},
	}
	for root := range roots {
		logcleanup.Start(
			ctx,
			logcleanup.Policy{
				Root:           root,
				RetentionBytes: cfg.LogRetentionBytes,
				Enabled:        cfg.LogCleanupEnabled,
			},
			interval,
		)
	}
}

func startUpdateScheduler(ctx context.Context, cfg config.Config, shutdownCh chan<- struct{}) {
	if !updateopts.AutomaticUpdatesEnabled() {
		slog.InfoContext(
			ctx,
			"update scheduler disabled; binary is not a release artifact",
			"version",
			version.Version,
		)

		return
	}

	executablePath, err := os.Executable()
	if err != nil {
		slog.WarnContext(ctx, "update scheduler disabled; executable path unavailable", "err", err)

		return
	}

	overrides := updateopts.Overrides{
		Client:     nil,
		InstallDir: filepath.Dir(executablePath),
		StateRoot:  cfg.StateRoot,
		CacheDir:   "",
		DryRun:     false,
		Log:        slog.Default(),
	}
	goSafe(
		ctx,
		func() {
			updateopts.RunApplyScheduler(
				ctx,
				overrides,
				func() {
					select {
					case shutdownCh <- struct{}{}:
					default:
					}
				},
			)
		},
	)
}

// applyStatePaths derives every state-relative path from the resolved state
// root and socket so the rest of startup reads a fully-populated config.
func applyStatePaths(cfg config.Config, stateRoot string, socketPath string) config.Config {
	cfg.StateRoot = stateRoot
	cfg.SocketPath = socketPath
	cfg.RegistryPath = filepath.Join(cfg.StateRoot, "registry.json")
	cfg.JobsPath = filepath.Join(cfg.StateRoot, "jobs.jsonl")
	cfg.EventsPath = filepath.Join(cfg.StateRoot, "events.jsonl")
	cfg.SocketsDir = filepath.Dir(cfg.SocketPath)
	cfg.LogsDir = filepath.Join(cfg.StateRoot, "logs")
	cfg.LogPath = filepath.Join(cfg.LogsDir, "lm-semantic-search-daemon.log")
	cfg.MerkleDir = filepath.Join(cfg.StateRoot, "merkle")
	cfg.LocksDir = filepath.Join(cfg.StateRoot, "locks")
	cfg.ChunksDir = filepath.Join(cfg.StateRoot, "chunks")

	return cfg
}

// debugShutdownTimeout bounds how long daemon exit waits on the debug
// listener so an in-flight profile request cannot delay shutdown.
const debugShutdownTimeout = 2 * time.Second

const managerCloseTimeout = 15 * time.Second

const daemonProbeTimeout = 500 * time.Millisecond

var (
	errDaemonAlreadyListening = errors.New(
		"another lm-semantic-search-daemon is already listening on",
	)
	errPanic = errors.New("panic")
)

// startDebugServer binds the loopback pprof and expvar listener. The bind is
// eager so a port conflict surfaces during startup rather than inside the
// serving goroutine.
// refuseIfDaemonAlreadyServing returns an error when another
// lm-semantic-search-daemon is already accepting connections on socketPath,
// so a second instance never clobbers the live one's socket and steals its
// clients. A stale socket file with no listener (the normal case after a
// crash or a kill-and-restart) fails to dial and is cleared by the caller
// before binding.
func refuseIfDaemonAlreadyServing(ctx context.Context, socketPath string) error {
	dialContext, cancel := context.WithTimeout(ctx, daemonProbeTimeout)
	defer cancel()

	var dialer net.Dialer
	conn, err := dialer.DialContext(dialContext, "unix", socketPath)
	if err != nil {
		return nil
	}

	if closeErr := conn.Close(); closeErr != nil {
		slog.WarnContext(ctx, "close probe connection failed", "path", socketPath, "err", closeErr)
	}

	conflict := fmt.Errorf("%w %s", errDaemonAlreadyListening, socketPath)
	slog.ErrorContext(
		ctx,
		"another lm-semantic-search-daemon is already serving this socket; refusing to start",
		"path",
		socketPath,
		"err",
		conflict,
	)

	return conflict
}

func startDebugServer(
	ctx context.Context,
	cfg config.Config,
	manager *daemon.Manager,
) (*debugserver.Server, error) {
	srv, err := debugserver.NewWithResidencySnapshot(
		cfg.DebugListenAddr,
		func() ([]byte, error) {
			payload, marshalErr := json.Marshal(manager.ResidencySnapshot())
			if marshalErr != nil {
				return nil, fmt.Errorf("marshal residency snapshot: %w", marshalErr)
			}

			return payload, nil
		},
	)
	if err != nil {
		slog.ErrorContext(
			ctx,
			"create debug listener failed",
			"addr",
			cfg.DebugListenAddr,
			"err",
			err,
		)

		return nil, fmt.Errorf("create debug listener on %s: %w", cfg.DebugListenAddr, err)
	}

	if err := srv.Start(ctx); err != nil {
		slog.ErrorContext(
			ctx,
			"start debug listener failed",
			"addr",
			cfg.DebugListenAddr,
			"err",
			err,
		)

		return nil, fmt.Errorf("start debug listener on %s: %w", cfg.DebugListenAddr, err)
	}

	slog.InfoContext(ctx, "debug listener started", "addr", srv.Addr())

	return srv, nil
}

// stopDebugServer shuts the debug listener within a bounded window. A nil
// server is a no-op so callers need not branch on whether it was started.
func stopDebugServer(ctx context.Context, srv *debugserver.Server) {
	if srv == nil {
		return
	}

	shutdownCtx, cancel := context.WithTimeout(ctx, debugShutdownTimeout)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		slog.WarnContext(ctx, "debug listener shutdown failed", "err", err)
	}
}

func goSafe(ctx context.Context, run func()) {
	go func() {
		defer func() {
			if recovered := recover(); recovered != nil {
				slog.ErrorContext(
					ctx,
					"goroutine panic",
					"err",
					fmt.Errorf("%w: %v", errPanic, recovered),
				)
			}
		}()
		run()
	}()
}

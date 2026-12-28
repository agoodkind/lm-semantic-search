//go:build offlinelive

// Package offlinelive validates the offline daemon profile against an isolated
// fixture and throwaway state.
package offlinelive

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/clock"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/daemon"
	"goodkind.io/lm-semantic-search/internal/grpcutil"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/sandbox"
	"goodkind.io/lm-semantic-search/internal/store"
	"google.golang.org/grpc"
)

// The offline profile replaces both shared backends with local ones, so this
// suite names neither address. A constant for either would suggest it can reach
// them, which is the property the suite exists to disprove.
const (
	daemonProcessName = "lm-semantic-search-daemon"

	// The query describes transferred-data corruption without reusing the target
	// identifier or its archive, checksum, validation, and storage vocabulary.
	fixtureQuery       = "detect corruption in transferred bytes prior to acceptance"
	targetRelativePath = "checksum.go"
	targetFunctionName = "VerifyArchiveChecksum"
	callerFunctionName = "BuildArchiveReport"

	indexedStatus         = "indexed"
	collectionReady       = "ready"
	localCollectionPrefix = "local_code_chunks_"

	searchResultLimit     int32 = 3
	queryMeasurementCount       = 7
	queryLatencyBound           = 200 * time.Millisecond

	jobPollTimeout   = 2 * time.Minute
	graphPollTimeout = 30 * time.Second
	pollInterval     = 100 * time.Millisecond
)

type harness struct {
	t           *testing.T
	config      config.Config
	manager     *daemon.Manager
	connection  *grpc.ClientConn
	client      pb.SemanticSearchDaemonServiceClient
	fixturePath string
	stateRoot   string
	socketPath  string
	stopServer  func()
}

// harnessOptions turns on daemon behavior the default harness leaves off.
type harnessOptions struct {
	fileWatcher bool
	// backgroundSync starts the periodic sweep. Its first pass runs a few
	// seconds after the daemon starts and the next one after syncIntervalMS.
	backgroundSync bool
	// maxConcurrentIndexJobs lets builds run side by side. Zero keeps the
	// harness default of one.
	maxConcurrentIndexJobs int
	// resumeOnBoot resumes builds a previous daemon left mid-flight, as the
	// installed daemon does by default.
	resumeOnBoot bool
	// syncIntervalMS repeats the background sweep at this interval after its
	// first pass. Zero keeps the default, which no test outlasts, so the test
	// sees exactly one pass.
	syncIntervalMS        int
	offlineEmbeddingModel string
}

// harnessShutdownTimeout bounds how long a restart waits for the old daemon's
// jobs to stop.
const harnessShutdownTimeout = 30 * time.Second

func newHarness(t *testing.T) *harness {
	t.Helper()
	return newHarnessWith(t, harnessOptions{fileWatcher: false, backgroundSync: false, maxConcurrentIndexJobs: 0, resumeOnBoot: false})
}

func newHarnessWith(t *testing.T, options harnessOptions) *harness {
	t.Helper()

	offlineHarness := newUnstartedHarness(t)
	offlineHarness.start(options, true)
	t.Cleanup(offlineHarness.teardown)
	return offlineHarness
}

// newUnstartedHarness allocates the state root and socket a daemon runs over
// without starting one.
func newUnstartedHarness(t *testing.T) *harness {
	t.Helper()
	slog.Debug("offline live harness setup started")

	socketDirectory, err := os.MkdirTemp("/tmp", "lms-offline-live-")
	if err != nil {
		t.Fatalf("create short socket directory: %v", err)
	}
	t.Cleanup(func() {
		if removeErr := os.RemoveAll(socketDirectory); removeErr != nil {
			t.Errorf("remove socket directory: %v", removeErr)
		}
	})

	return &harness{
		t:           t,
		fixturePath: fixtureDirectory(t),
		stateRoot:   t.TempDir(),
		socketPath:  filepath.Join(socketDirectory, "daemon.sock"),
	}
}

// start runs a daemon over the harness state root the way the daemon binary
// does. A fresh harness starts from an empty registry; a restart keeps the
// state the previous daemon persisted.
func (harness *harness) start(options harnessOptions, freshState bool) {
	harness.t.Helper()

	offlineConfig := resolveOfflineConfig(harness.t, harness.stateRoot, harness.socketPath, options)
	if freshState {
		prepareState(harness.t, offlineConfig)
	}

	manager, err := daemon.NewManager(context.Background(), offlineConfig)
	if err != nil {
		harness.t.Fatalf("create offline daemon manager: %v", err)
	}
	backgroundContext, stopBackground := context.WithCancel(context.Background())
	manager.ResumeOrphanedJobs(backgroundContext)
	daemon.NewBackgroundSync(offlineConfig, manager).Start(backgroundContext)
	stopListener := startInProcessServer(harness.t, manager, offlineConfig.SocketPath)
	stopServer := func() {
		stopBackground()
		stopListener()
	}

	connection, client, err := grpcutil.DialDaemon(
		context.Background(),
		offlineConfig.SocketPath,
	)
	if err != nil {
		stopServer()
		manager.CloseGraphEngines()
		harness.t.Fatalf("dial isolated daemon: %v", err)
	}

	harness.config = offlineConfig
	harness.manager = manager
	harness.connection = connection
	harness.client = client
	harness.stopServer = stopServer
	slog.Debug(
		"offline live harness setup completed",
		"state_root",
		harness.stateRoot,
		"socket_path",
		offlineConfig.SocketPath,
	)
}

// restart shuts the daemon down the way the daemon binary does on exit, which
// cancels its running jobs, and starts a new one with options over the same
// state root.
func (harness *harness) restart(options harnessOptions) {
	harness.t.Helper()

	if err := harness.connection.Close(); err != nil {
		harness.t.Fatalf("close isolated daemon connection: %v", err)
	}
	harness.stopServer()
	closeContext, cancel := context.WithTimeout(context.Background(), harnessShutdownTimeout)
	defer cancel()
	if err := harness.manager.Close(closeContext); err != nil {
		harness.t.Fatalf("close offline daemon manager: %v", err)
	}
	harness.start(options, false)
}

func resolveOfflineConfig(
	t *testing.T,
	stateRoot string,
	socketPath string,
	options harnessOptions,
) config.Config {
	t.Helper()

	// These go first, because the sandbox leaves a name alone once it is set.
	// The socket is among them: it needs a path short enough for the platform's
	// socket limit, which the caller already picked.
	suiteSettings := []struct {
		name  string
		value string
	}{
		{name: "CLAUDE_CONTEXTD_SOCKET_PATH", value: socketPath},
		{name: "EMBEDDING_BATCH_SIZE", value: "8"},
		{name: "CLAUDE_CONTEXT_BACKGROUND_SYNC", value: strconv.FormatBool(options.backgroundSync)},
		{name: "CLAUDE_CONTEXT_TRIGGER_WATCHER", value: "false"},
		{name: "CLAUDE_CONTEXT_FILE_WATCHER", value: strconv.FormatBool(options.fileWatcher)},
		{name: "CLAUDE_CONTEXT_DEBUG_LISTENER", value: "false"},
		{name: "CLAUDE_CONTEXT_PERF_COUNTERS_INTERVAL_MS", value: "0"},
		{name: "CLAUDE_CONTEXT_MAX_CONCURRENT_INDEX_JOBS", value: strconv.Itoa(max(options.maxConcurrentIndexJobs, 1))},
		{name: "CLAUDE_CONTEXT_RESUME_ON_BOOT", value: strconv.FormatBool(options.resumeOnBoot)},
	}
	if options.syncIntervalMS > 0 {
		suiteSettings = append(suiteSettings, struct {
			name  string
			value string
		}{name: "CLAUDE_CONTEXT_SYNC_INTERVAL_MS", value: strconv.Itoa(options.syncIntervalMS)})
	}
	if options.offlineEmbeddingModel != "" {
		suiteSettings = append(suiteSettings, struct {
			name  string
			value string
		}{name: "OFFLINE_EMBEDDING_MODEL", value: options.offlineEmbeddingModel})
	}
	for _, setting := range suiteSettings {
		t.Setenv(setting.name, setting.value)
	}

	// Isolation comes from the same resolver the sandbox command uses, so this
	// suite cannot drift from what a person running that command gets. t.Setenv
	// rather than the resolver's own writes, so the values unwind per test.
	for _, variable := range sandbox.Env(stateRoot) {
		if _, alreadySet := os.LookupEnv(variable.Name); alreadySet {
			continue
		}
		t.Setenv(variable.Name, variable.Value)
	}

	resolvedConfig, err := config.Default()
	if err != nil {
		t.Fatalf("resolve offline config through config.Default: %v", err)
	}
	requireOfflineConfig(t, resolvedConfig)
	return resolvedConfig
}

func prepareState(t *testing.T, daemonConfig config.Config) {
	t.Helper()
	slog.Debug(
		"offline live state preparation started",
		"state_root",
		daemonConfig.StateRoot,
	)

	directories := []string{
		daemonConfig.StateRoot,
		daemonConfig.LogsDir,
		daemonConfig.MerkleDir,
		daemonConfig.LocksDir,
		daemonConfig.SocketsDir,
		daemonConfig.ChunksDir,
		daemonConfig.GraphDir,
		daemonConfig.ContextRoot,
	}
	for _, directory := range directories {
		if err := store.EnsureDir(directory); err != nil {
			t.Fatalf("create state directory %s: %v", directory, err)
		}
	}
	if err := store.WriteRegistry(
		daemonConfig.RegistryPath,
		model.RegistryFile{},
	); err != nil {
		t.Fatalf("write empty registry: %v", err)
	}
	slog.Debug(
		"offline live state preparation completed",
		"state_root",
		daemonConfig.StateRoot,
	)
}

func fixtureDirectory(t *testing.T) string {
	t.Helper()
	slog.Debug("offline live fixture resolution started")

	_, sourcePath, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("resolve offline harness source path")
	}
	fixturePath := filepath.Join(filepath.Dir(sourcePath), "fixture")
	info, err := os.Stat(fixturePath)
	if err != nil {
		t.Fatalf("stat fixture directory: %v", err)
	}
	if !info.IsDir() {
		t.Fatalf("fixture path %s is not a directory", fixturePath)
	}
	slog.Debug(
		"offline live fixture resolution completed",
		"fixture_path",
		fixturePath,
	)
	return fixturePath
}

func requireOfflineConfig(t *testing.T, daemonConfig config.Config) {
	t.Helper()

	if daemonConfig.Profile != config.ProfileOffline {
		t.Fatalf(
			"Profile = %q, want %q",
			daemonConfig.Profile,
			config.ProfileOffline,
		)
	}
	if daemonConfig.MilvusAddress != "" {
		t.Fatalf(
			"offline MilvusAddress = %q, want empty",
			daemonConfig.MilvusAddress,
		)
	}
	if daemonConfig.EmbeddingProvider != config.EmbeddingProviderONNX {
		t.Fatalf(
			"offline EmbeddingProvider = %q, want %q",
			daemonConfig.EmbeddingProvider,
			config.EmbeddingProviderONNX,
		)
	}
	if daemonConfig.IndexBackend != config.IndexBackendLocal {
		t.Fatalf(
			"offline IndexBackend = %q, want %q",
			daemonConfig.IndexBackend,
			config.IndexBackendLocal,
		)
	}
}

func (harness *harness) teardown() {
	slog.Debug(
		"offline live harness teardown started",
		"state_root",
		harness.config.StateRoot,
	)
	if err := harness.connection.Close(); err != nil {
		harness.t.Errorf("close isolated daemon connection: %v", err)
	}
	harness.stopServer()
	harness.manager.CloseGraphEngines()
	slog.Debug(
		"offline live harness teardown completed",
		"state_root",
		harness.config.StateRoot,
	)
}

func (harness *harness) indexFixture() *pb.Job {
	harness.t.Helper()

	response, err := harness.client.StartIndex(
		correlatedContext(),
		&pb.StartIndexRequest{
			Path: harness.fixturePath,
			Splitter: &pb.SplitterConfig{
				Type: "ast",
			},
			Client: harnessClientInfo(),
		},
	)
	if err != nil {
		harness.t.Fatalf("start offline fixture index: %v", err)
	}
	if response.GetJobId() == "" {
		harness.t.Fatal("start offline fixture index returned an empty job id")
	}
	return harness.waitForJob(response.GetJobId())
}

func (harness *harness) waitForJob(jobID string) *pb.Job {
	harness.t.Helper()

	waitContext, cancel := context.WithTimeout(context.Background(), jobPollTimeout)
	defer cancel()
	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()
	for {
		response, err := harness.client.GetJob(
			correlatedContext(),
			&pb.GetJobRequest{JobId: jobID},
		)
		if err != nil {
			harness.t.Fatalf("get offline index job %s: %v", jobID, err)
		}
		job := response.GetJob()
		if job != nil {
			switch job.GetState() {
			case string(model.JobStateCompleted),
				string(model.JobStateFailed),
				string(model.JobStateCancelled):
				return job
			}
		}
		select {
		case <-waitContext.Done():
			harness.t.Fatalf(
				"offline index job %s did not finish within %s",
				jobID,
				jobPollTimeout,
			)
		case <-ticker.C:
		}
	}
}

func requireCompleted(t *testing.T, job *pb.Job) {
	t.Helper()

	if job.GetState() == string(model.JobStateCompleted) {
		return
	}
	errorMessage := ""
	if job.GetError() != nil {
		errorMessage = job.GetError().GetMessage()
	}
	t.Fatalf(
		"offline index job state = %q, want %q (error: %s)",
		job.GetState(),
		model.JobStateCompleted,
		errorMessage,
	)
}

func (harness *harness) indexStatus() *pb.GetIndexResponse {
	harness.t.Helper()

	response, err := harness.client.GetIndex(
		correlatedContext(),
		&pb.GetIndexRequest{
			Path:   harness.fixturePath,
			Client: harnessClientInfo(),
		},
	)
	if err != nil {
		harness.t.Fatalf("get offline fixture index status: %v", err)
	}
	if !response.GetTracked() {
		harness.t.Fatalf(
			"offline fixture is not tracked:\n%s",
			response.GetDisplayText(),
		)
	}
	return response
}

func (harness *harness) assertOfflineRuntime(
	job *pb.Job,
	status *pb.GetIndexResponse,
) {
	harness.t.Helper()
	requireOfflineConfig(harness.t, harness.config)

	requireRuntimeIndexConfig(harness.t, "completed job", job.GetConfig())
	if job.GetProgress().GetEmbeddingBatchesCompleted() <= 0 {
		harness.t.Fatal(
			"completed offline job reported no embedding batches",
		)
	}

	codebase := status.GetCodebase()
	requireRuntimeIndexConfig(
		harness.t,
		"indexed codebase",
		codebase.GetEffectiveConfig(),
	)
	collectionName := codebase.GetCollectionName()
	if !strings.HasPrefix(collectionName, localCollectionPrefix) {
		harness.t.Fatalf(
			"offline collection name = %q, want prefix %q",
			collectionName,
			localCollectionPrefix,
		)
	}
	collectionPath := filepath.Join(
		harness.config.StateRoot,
		"localvec",
		collectionName,
	)
	collectionInfo, err := os.Stat(collectionPath)
	if err != nil {
		harness.t.Fatalf(
			"stat offline local collection %s: %v",
			collectionPath,
			err,
		)
	}
	if !collectionInfo.IsDir() {
		harness.t.Fatalf(
			"offline local collection %s is not a directory",
			collectionPath,
		)
	}
}

// requireRuntimeIndexConfig asserts the offline profile built the embedded store
// and the embedded model, not merely that it was asked to.
//
// The values it reads name the backend that exists, because the daemon resolves
// them by asking that backend what it is. A backend selected wrongly therefore
// reports the one actually built rather than the one the configuration
// requested, which is what makes this an assertion about construction. The
// environment this harness sets deliberately names a remote store and a remote
// embedder, so a profile that failed to override them is caught here.
func requireRuntimeIndexConfig(
	t *testing.T,
	source string,
	indexConfig *pb.IndexConfig,
) {
	t.Helper()

	if indexConfig == nil {
		t.Fatalf("%s did not report effective index config", source)
	}
	// The wire carries both names as plain strings, so each is compared against
	// the closed-set value spelled out, which is the same comparison the daemon
	// makes internally.
	if indexConfig.GetVectorBackend() != config.IndexBackendLocal.String() {
		t.Fatalf(
			"%s vector backend = %q, want %q",
			source,
			indexConfig.GetVectorBackend(),
			config.IndexBackendLocal,
		)
	}
	if indexConfig.GetEmbeddingProvider() != config.EmbeddingProviderONNX.String() {
		t.Fatalf(
			"%s embedding provider = %q, want %q",
			source,
			indexConfig.GetEmbeddingProvider(),
			config.EmbeddingProviderONNX,
		)
	}
}

func (harness *harness) search(
	query string,
	limit int32,
) *pb.SearchCodeResponse {
	harness.t.Helper()

	response, err := harness.client.SearchCode(
		correlatedContext(),
		&pb.SearchCodeRequest{
			Path:   harness.fixturePath,
			Query:  query,
			Limit:  limit,
			Client: harnessClientInfo(),
		},
	)
	if err != nil {
		harness.t.Fatalf("search offline fixture: %v", err)
	}
	return response
}

func containsTargetResult(
	results []*pb.SearchResult,
	targetPath string,
	targetFunction string,
) bool {
	for _, result := range results {
		if result.GetRelativePath() == targetPath &&
			strings.Contains(result.GetContent(), targetFunction) {
			return true
		}
	}
	return false
}

func (harness *harness) measureQueryP50(
	query string,
	limit int32,
	measurementCount int,
) time.Duration {
	harness.t.Helper()

	if measurementCount <= 0 {
		harness.t.Fatal("query measurement count must be positive")
	}
	durations := make([]time.Duration, 0, measurementCount)
	for measurementIndex := 0; measurementIndex < measurementCount; measurementIndex++ {
		startedAt := clock.Now()
		response := harness.search(query, limit)
		duration := clock.Now().Sub(startedAt)
		if !containsTargetResult(
			response.GetResults(),
			targetRelativePath,
			targetFunctionName,
		) {
			harness.t.Fatalf(
				"measured offline search %d omitted target %q",
				measurementIndex+1,
				targetRelativePath,
			)
		}
		durations = append(durations, duration)
	}
	sort.Slice(durations, func(leftIndex int, rightIndex int) bool {
		return durations[leftIndex] < durations[rightIndex]
	})
	return durations[len(durations)/2]
}

func (harness *harness) waitForGraphTrace(
	functionName string,
) *pb.GraphToolResponse {
	harness.t.Helper()

	arguments, err := json.Marshal(struct {
		FunctionName string `json:"function_name"`
		Direction    string `json:"direction"`
		Depth        int    `json:"depth"`
	}{
		FunctionName: functionName,
		Direction:    "inbound",
		Depth:        1,
	})
	if err != nil {
		harness.t.Fatalf("marshal graph trace arguments: %v", err)
	}

	waitContext, cancel := context.WithTimeout(
		context.Background(),
		graphPollTimeout,
	)
	defer cancel()
	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()
	var lastResponse *pb.GraphToolResponse
	var lastError error
	for {
		lastResponse, lastError = harness.client.GraphTool(
			correlatedContext(),
			&pb.GraphToolRequest{
				Path:     harness.fixturePath,
				Client:   harnessClientInfo(),
				ToolName: "trace_path",
				ArgsJson: string(arguments),
			},
		)
		if lastError == nil &&
			strings.Contains(lastResponse.GetResultJson(), callerFunctionName) {
			return lastResponse
		}
		select {
		case <-waitContext.Done():
			if lastError != nil {
				harness.t.Fatalf(
					"offline graph trace did not become ready within %s: %v",
					graphPollTimeout,
					lastError,
				)
			}
			harness.t.Fatalf(
				"offline graph trace did not include caller %q within %s:\n%s",
				callerFunctionName,
				graphPollTimeout,
				lastResponse.GetResultJson(),
			)
		case <-ticker.C:
		}
	}
}

func startInProcessServer(
	t *testing.T,
	manager *daemon.Manager,
	socketPath string,
) func() {
	t.Helper()

	if err := os.MkdirAll(filepath.Dir(socketPath), 0o755); err != nil {
		t.Fatalf("create socket directory: %v", err)
	}
	if err := os.Remove(socketPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("remove stale socket: %v", err)
	}
	listener, err := (&net.ListenConfig{}).Listen(
		context.Background(),
		"unix",
		socketPath,
	)
	if err != nil {
		t.Fatalf("listen on isolated unix socket: %v", err)
	}

	server := grpc.NewServer(
		grpc.MaxRecvMsgSize(grpcutil.MaxMessageBytes),
		grpc.MaxSendMsgSize(grpcutil.MaxMessageBytes),
	)
	pb.RegisterSemanticSearchDaemonServiceServer(
		server,
		daemon.NewGRPCServer(manager, nil),
	)
	serverContext := context.Background()
	slog.InfoContext(
		serverContext,
		"offline live gRPC server started",
		"socket_path",
		socketPath,
	)
	goSafe(serverContext, "offline live gRPC server panicked", func() {
		if serveErr := server.Serve(listener); serveErr != nil &&
			!errors.Is(serveErr, grpc.ErrServerStopped) {
			slog.ErrorContext(
				serverContext,
				"offline live gRPC server failed",
				"socket_path",
				socketPath,
				"err",
				serveErr,
			)
		}
	})
	return func() {
		server.GracefulStop()
		if closeErr := listener.Close(); closeErr != nil &&
			!errors.Is(closeErr, net.ErrClosed) {
			t.Errorf("close isolated unix listener: %v", closeErr)
		}
		if removeErr := os.Remove(socketPath); removeErr != nil &&
			!errors.Is(removeErr, os.ErrNotExist) {
			t.Errorf("remove isolated unix socket: %v", removeErr)
		}
		slog.InfoContext(
			serverContext,
			"offline live gRPC server stopped",
			"socket_path",
			socketPath,
		)
	}
}

func goSafe(ctx context.Context, panicMessage string, run func()) {
	go func() {
		defer func() {
			if recovered := recover(); recovered != nil {
				slog.ErrorContext(
					ctx,
					panicMessage,
					"err",
					fmt.Errorf("panic: %v", recovered),
				)
			}
		}()
		run()
	}()
}

// Only fixture Git commands use this environment. Host hooks and repository
// settings must not affect temporary repositories.
func fixtureGit(t *testing.T, directory string, arguments ...string) *exec.Cmd {
	t.Helper()

	command := exec.CommandContext(
		t.Context(),
		"git",
		append([]string{"-C", directory}, arguments...)...,
	)
	command.Env = []string{
		"PATH=" + os.Getenv("PATH"),
		"GIT_CONFIG_GLOBAL=" + os.DevNull,
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_ATTR_NOSYSTEM=1",
		"GIT_AUTHOR_NAME=offline-live",
		"GIT_AUTHOR_EMAIL=offline-live@example.invalid",
		"GIT_COMMITTER_NAME=offline-live",
		"GIT_COMMITTER_EMAIL=offline-live@example.invalid",
	}
	return command
}

func gitRun(t *testing.T, directory string, arguments ...string) {
	t.Helper()

	command := fixtureGit(t, directory, arguments...)
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("git %s in %s: %v\n%s", strings.Join(arguments, " "), directory, err, output)
	}
}

// gitCommitAll commits every file in directory without signing, so a host that
// signs its own commits through an agent can still build the fixture.
func gitCommitAll(t *testing.T, directory string, message string) {
	t.Helper()

	gitRun(t, directory, "add", "--all")
	gitRun(t, directory, "-c", "commit.gpgsign=false", "commit", "--quiet", "--message", message)
}

func correlatedContext() context.Context {
	return grpcutil.WithCorrelation(context.Background())
}

func harnessClientInfo() *pb.ClientInfo {
	return &pb.ClientInfo{Name: "offline-live-harness"}
}

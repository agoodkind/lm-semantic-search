# lm-semantic-search

A fork and Go rewrite of [zilliztech/claude-context](https://github.com/zilliztech/claude-context) that keeps backward compatibility with the Milvus data store used by Claude Context while adding local improvements and features on top.

> [!WARNING]
> This daemon does not coordinate with the upstream TypeScript `claude-context` tool. Running both against the same index at the same time is unsafe: they embed into the same shared Milvus collection, they track their progress in separate checkpoints, and neither one excludes the other. The daemon takes a kernel file lock on `mcp-sync.flock` in its context root, `~/.context` by default and wherever `CLAUDE_CONTEXTD_CONTEXT_ROOT` points otherwise. The upstream tool does not take that lock. A `mcp-sync.lock` directory in the same root is the retired lock protocol's leftover, which the daemon ignores and leaves untouched.

## Where Current Truth Lives

CLI behavior lives in the current help output, starting with `lm-semantic-search --help` and the grouped subcommand help. The daemon binary takes no help output, so its two commands are described here: `lm-semantic-search-daemon version` and [`lm-semantic-search-daemon sandbox`](docs/sandbox.md).

`job cancel JOB_ID` cancels that job and pauses automatic indexing for its codebase across daemon restarts. Existing indexed content remains searchable. An explicit `codebase sync PATH` or `codebase index PATH` resumes automatic indexing.

[`docs/metrics.md`](docs/metrics.md) explains the historical `status --since` report.

[`docs/restartacceptance.md`](docs/restartacceptance.md) explains how to run destructive restart recovery tests inside an isolated Linux virtual machine.

## Configuration

The daemon reads `config.json` from `$XDG_CONFIG_HOME/lm-semantic-search/`, or from `~/.config/lm-semantic-search/` when `XDG_CONFIG_HOME` is unset.

Use `OPENAI_API_KEY` and `MILVUS_TOKEN` as environment variables or in `~/.context/.env`. Do not put secret values in checked-in files.

Example `config.json`:

```json
{
  "embeddingProvider": "OpenAI",
  "embeddingModel": "text-embedding-3-small",
  "embeddingBatchSize": 32,
  "embeddingBatchTokenBudget": 6000,
  "openaiBaseUrl": "http://localhost:5400/v1",
  "milvusAddress": "localhost:19530",
  "hybridMode": true
}
```

If both `openaiBaseUrl` and `OPENAI_BASE_URL` are unset, the OpenAI SDK uses its default endpoint. `OPENAI_BASE_URL` overrides `openaiBaseUrl` when both are set.

Set `"ingestionEnabled": false` and restart the daemon to pause indexing, sync, and index repair. Existing indexes remain searchable while `searchEnabled` is true. Set `"searchEnabled": false` to reject searches independently. Both settings default to `true`. Maintenance mode pauses both operations.

### Where the daemon keeps its files

Each root below has a default and an environment variable that moves it. A variable that is set wins over the default.

| Variable | Default | Holds |
| --- | --- | --- |
| `CLAUDE_CONTEXTD_CONFIG_ROOT` | `$XDG_CONFIG_HOME/lm-semantic-search` | `config.json` |
| `CLAUDE_CONTEXTD_STATE_ROOT` | `$XDG_STATE_HOME/lm-semantic-search` | the registry, job ledger, merkle snapshots, chunks, and the code graph |
| `CLAUDE_CONTEXTD_CONTEXT_ROOT` | `~/.context` | `mcp-sync.flock`, the file whose kernel lock serializes this daemon's embeds |
| `CLAUDE_CONTEXTD_MODEL_CACHE_ROOT` | the state root | downloaded offline embedding models |
| `CLAUDE_CONTEXTD_SOCKET_PATH` | `<state root>/sockets/lm-semantic-search-daemon.sock` | the gRPC socket clients dial |
| `CLAUDE_CONTEXTD_LOG_PATH` | `<state root>/logs/lm-semantic-search-daemon.log` | the combined log |

The model cache is separate from the state root because the two have different lifetimes. State belongs to one daemon, while a downloaded model is checksum-verified and reusable by every daemon on the machine, so a short-lived daemon can point its state somewhere temporary and still reuse the model.

Moving these by hand is rarely necessary. To run a second daemon that touches none of the operator's files, use [`lm-semantic-search-daemon sandbox`](docs/sandbox.md), which sets them all.

## Search both indexes

The `dual` profile maintains the standard and offline indexes for each tracked repository. Each index uses its own embedding model and saves its own progress. The daemon shares repository discovery and indexing capacity.

Run this command and restart the daemon to search Milvus first and defer its indexing work until the computer is idle.

```sh
lms profile dual --search milvus-first --idle-only milvus
```

The search option sets `searchMode` for the dual profile. The default, `milvus-first`, keeps the Milvus ranking and fills remaining places with local matches for code that Milvus lacks. If Milvus cannot serve the request, the daemon searches locally. Each result identifies its source. Select `milvus` or `local` to query one index while maintaining both.

The scheduling option sets `idleOnly` independently of search. The daemon keeps the previous setting when a command omits the option.

| Value | Indexes that must wait for idle time |
|---|---|
| `none` (default) | Neither index adds a delay to the repository schedule. |
| `milvus` | Only Milvus waits. |
| `local` | Only the local index waits. |
| `both` | Both indexes wait. |

The idle requirement uses the repository's idle threshold and applies even to high priority jobs. Searches can run while indexing waits.

## Offline profile

The `offline` profile runs indexing and search entirely on the local machine, so it needs no Docker, GPU, or hosted model server. It uses an on-disk approximate-nearest-neighbor vector index and an in-process ONNX embedding model that the daemon downloads and caches on first use. The local model provides lower retrieval precision than the default profile. See [docs/offline.md](docs/offline.md) for how it works, its limits, and switching back.

Enable the profile with the Go CLI:

```bash
lm-semantic-search profile offline
```

Select an offline embedding model with `--model`:

```bash
lm-semantic-search profile offline --model bge-small
```

Valid model names are `embeddinggemma` (the default) and `bge-small`. The daemon fetches and caches the selected model on first use.

The command writes `"profile": "offline"` to the daemon `config.json`. You can set the same value directly:

```json
{
  "profile": "offline"
}
```

`CLAUDE_CONTEXT_PROFILE=offline` overrides the file setting. Restart the daemon after changing the profile.

To try the offline profile without changing the installed daemon, run [`lm-semantic-search-daemon sandbox`](docs/sandbox.md). It defaults to offline, writes no `config.json`, and needs no restart.

Offline search is dense-only. It does not include the default profile's BM25 sparse search and hybrid reranking.

Keep both profiles on one state root so they share the list of tracked repositories. To switch back to Milvus, run the following command and restart the daemon.

```bash
lm-semantic-search profile standard
```

Background sync builds missing indexes and updates existing ones automatically. Switching profiles does not require a forced reindex.

## MCP Installation

Install the release binaries and user service:

```bash
curl -fsSL https://raw.githubusercontent.com/agoodkind/lm-semantic-search/main/install.sh | bash
```

The script installs the `lm-semantic-search` CLI and then runs `lm-semantic-search install`, which needs no Go toolchain. That command installs the daemon, the MCP adapter, and the CLI from one release into `$XDG_BIN_HOME` or `~/.local/bin`. It places ONNX Runtime beside the daemon, links `lms` to `lm-semantic-search`, and installs the daemon as a launchd or systemd user service. Pass `--no-service` to skip the service and `--bin-dir` to choose another directory.

When a file named `lms` that is not a symlink already exists in the install directory, `lm-semantic-search install` stops before it downloads the daemon or the MCP adapter, and it leaves that file unchanged. `install.sh` has already installed the CLI at that point. Remove the `lms` file or choose another `--bin-dir`.

Run `lms update apply` to upgrade an official release. Releases 183 through 185 cannot start automatic updates. For those releases, rerun `./install.sh` to upgrade manually. Without `--version`, `lm-semantic-search install` reinstalls the release that the CLI itself came from.

Make and the release installer check all three executables before replacing any of them. Run `make deploy SWITCH_TO_DEVELOPMENT=1` only to switch to a development build. Run `./install.sh --switch-to-release` to switch back to a release. For local tests, run `make build` and then `./dist/lm-semantic-search-daemon sandbox`.

To build from source, install LLVM and make sure `llvm-objcopy` is on `PATH`. On macOS with Homebrew, `brew install llvm` installs it in the LLVM formula's `bin` directory. Then build and install the daemon, CLI, and MCP adapter:

```bash
make install
```

Install or restart the user service:

```bash
make deploy-service
lm-semantic-search daemon status
```

Add the MCP adapter as a stdio server in the MCP client:

```json
{
  "mcpServers": {
    "lm-semantic-search": {
      "command": "lm-semantic-search-mcp"
    }
  }
}
```

If `lm-semantic-search-mcp` is not on the client process `PATH`, set `command` to the installed binary's absolute path.

## Deliberately not supported

The Go port is local- and self-hosted-only. The following upstream surfaces are intentionally absent:

- Zilliz Cloud auto-provisioning, `ClusterManager`, free-cluster creation.
- `checkCollectionLimit()` and the Zilliz pricing surface.
- `syncIndexedCodebasesFromCloud()` and description-based recovery.
- `MILVUS_TOKEN`-based address auto-resolution.
- The `MilvusRestfulVectorDatabase` REST client.
- VS Code and Chrome extension packages.
- Telemetry and hosted-service hooks.
- Dedicated VoyageAI, Gemini, and Ollama embedding clients. Use an OpenAI-compatible proxy with `OPENAI_BASE_URL` instead.

This fork is independent of and not affiliated with Zilliz.

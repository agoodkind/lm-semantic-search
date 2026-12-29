#!/usr/bin/env bash
set -euo pipefail

REPO="agoodkind/lm-semantic-search"
HOSTED_INSTALLER_URL="https://raw.githubusercontent.com/agoodkind/go-makefile/main/install.sh"
CLI_BINARY="lm-semantic-search"

BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
HOSTED_ARGS=()
INSTALL_ARGS=()
SWITCH_TO_RELEASE=0

# The hosted installer replaces the CLI before the CLI installs its siblings.
# Check all three destinations first, including partial installations.
check_installation() {
    local directory="$1" target="$2" binary output kind
    local tag='([0-9]{12}-[[:alnum:]]+-[[:xdigit:]]{7,40}|v[0-9]+\.[0-9]+\.[0-9]+(-rc\.[0-9]+)?)'
    for binary in "$directory/$CLI_BINARY" "$directory/$CLI_BINARY-daemon" "$directory/$CLI_BINARY-mcp"; do
        if [[ ! -e "$binary" && ! -L "$binary" ]]; then
            continue
        fi
        kind=unknown
        if [[ -f "$binary" && -x "$binary" ]] && output=$("$binary" version </dev/null); then
            if [[ "$output" =~ ^version:[[:space:]]+${tag}[[:space:]] ]]; then
                kind=release
            elif [[ "$output" =~ ^version:[[:space:]]+(dev(-[^[:space:]]+)?|$tag(-[0-9]+-g[[:xdigit:]]+(-dirty)?|-dirty))[[:space:]] ]]; then
                kind=development
            fi
        fi
        if [[ "$kind" == "$target" ]]; then
            continue
        fi
        printf 'Refusing to replace the %s build at %s with a %s build.\n' "$kind" "$binary" "$target" >&2
        if [[ "$target" == development ]]; then
            printf '%s\n' 'Run lms update apply for release updates or ./install.sh to reinstall.' \
                'Test locally with make build and ./dist/lm-semantic-search-daemon sandbox.' \
                'To switch intentionally, run make deploy SWITCH_TO_DEVELOPMENT=1.' >&2
        else
            printf '%s\n' 'Run make deploy to update a development build.' \
                'Add --switch-to-release only to switch intentionally.' >&2
        fi
        exit 2
    done
}

if [[ "${1:-}" == --check-development ]]; then
    if [[ "${3:-}" != "command line" || "${4:-}" != 1 ]]; then
        check_installation "${2:?provide the install directory}" development
    fi
    printf 'allowed\n'
    exit 0
fi

usage() {
    cat <<'USAGE'
install.sh installs lm-semantic-search release binaries from GitHub.

It installs the lm-semantic-search CLI through the go-makefile hosted
installer, then runs its `install` command, which installs the daemon
and MCP adapter from the same release, stages ONNX Runtime beside the daemon,
links lms to the CLI, and installs the daemon user service.

Usage:
  ./install.sh [flags]

Flags:
  --switch-to-release   explicitly replace a development build with a release
  --bin-dir PATH         install dir (default: $XDG_BIN_HOME or $HOME/.local/bin)
  --no-service          skip launchd/systemd user service setup
  --bin-only            compatibility alias for --no-service
  --version TAG         install this release tag instead of the latest release
  --require-attestation require an attestation for the hosted installer's own download
  -h, --help            show this help

Exit codes:
  0 success
  1 usage error
  2 install or service setup failure
USAGE
}

usage_error() {
    printf 'install.sh: %s\n' "$*" >&2
    exit 1
}

install_error() {
    printf 'install.sh: %s\n' "$*" >&2
    exit 2
}

need() {
    command -v "$1" >/dev/null 2>&1 || install_error "missing dependency: $1"
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --switch-to-release)
                SWITCH_TO_RELEASE=1
                ;;
            --bin-dir)
                shift
                if [[ $# -eq 0 ]]; then
                    usage_error "--bin-dir requires a path"
                fi
                BIN_DIR="$1"
                ;;
            --no-service | --bin-only)
                INSTALL_ARGS+=("--no-service")
                ;;
            --version)
                shift
                if [[ $# -eq 0 ]]; then
                    usage_error "--version requires a value"
                fi
                HOSTED_ARGS+=("--version" "$1")
                INSTALL_ARGS+=("--version" "$1")
                ;;
            --require-attestation)
                HOSTED_ARGS+=("--require-attestation")
                ;;
            -h | --help)
                usage
                exit 0
                ;;
            *)
                usage_error "unknown flag: $1 (try --help)"
                ;;
        esac
        shift
    done
}

cli_supports_install() {
    local cli_path="$1"
    local help_output

    # A release without the install command still exits 0 on `install --help`,
    # because cobra prints the root help for an unknown command. Only the
    # install command's own usage line proves the command exists.
    if ! help_output="$("$cli_path" install --help 2>&1)"; then
        return 1
    fi
    if [[ "$help_output" != *"$CLI_BINARY install [flags]"* ]]; then
        return 1
    fi
    if [[ "$SWITCH_TO_RELEASE" == 1 && "$help_output" == *"--switch-to-release"* ]]; then
        INSTALL_ARGS+=("--switch-to-release")
    fi
    return 0
}

main() {
    local cli_path

    parse_args "$@"
    if [[ "$SWITCH_TO_RELEASE" == 0 ]]; then
        check_installation "$BIN_DIR" release
    fi
    need bash
    need curl
    cli_path="$BIN_DIR/$CLI_BINARY"

    printf 'install.sh: installing %s through the go-makefile hosted installer\n' "$CLI_BINARY" >&2
    # The ${name[@]+...} form expands an empty array to nothing; bash 3.2, the
    # macOS /bin/bash, treats a bare empty "${name[@]}" as unbound under set -u.
    if ! curl -fsSL "$HOSTED_INSTALLER_URL" | bash -s -- \
        --repo "$REPO" \
        --binary "$CLI_BINARY" \
        --bin-dir "$BIN_DIR" \
        ${HOSTED_ARGS[@]+"${HOSTED_ARGS[@]}"}; then
        install_error "could not install $CLI_BINARY"
    fi
    if ! cli_supports_install "$cli_path"; then
        install_error "the $CLI_BINARY release installed in $BIN_DIR predates the install command; pass --version with a newer release tag"
    fi
    if ! "$cli_path" install --bin-dir "$BIN_DIR" ${INSTALL_ARGS[@]+"${INSTALL_ARGS[@]}"}; then
        install_error "install failed"
    fi
}

main "$@"

// Package entitlementssigner scopes macOS signing entitlements to the daemon.
package entitlementssigner

import (
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
)

// SignerTool identifies a supported macOS code signing command.
type SignerTool string

const (
	// SignerCodesign identifies the Apple codesign command.
	SignerCodesign SignerTool = "codesign"
	// SignerQuill identifies the quill signing and notarization command.
	SignerQuill SignerTool = "quill"

	// Entitlements is the repository path to the daemon entitlements plist.
	Entitlements = "packaging/macos/lm-semantic-search.entitlements"
	// RealCodesignEnv overrides the resolved codesign executable path.
	RealCodesignEnv = "LMS_REAL_CODESIGN"
	// RealQuillEnv overrides the resolved quill executable path.
	RealQuillEnv = "LMS_REAL_QUILL"

	daemonBinary             = "lm-semantic-search-daemon"
	entitlementsFlag         = "--entitlements"
	entitlementsFlagPrefix   = "--entitlements="
	entitlementsArgPairCount = 2
	errorPrefix              = "daemon-entitlements-signing-wrapper"
)

var (
	errUnsupportedTool          = errors.New("unsupported signing tool")
	errWrapperExecutable        = errors.New("resolved real signer is the wrapper executable")
	errSignerNotFound           = errors.New("signer not found outside wrapper directory")
	errMissingEntitlementsValue = errors.New("--entitlements requires a value")
)

var optionValueFlags = map[SignerTool]map[string]struct{}{
	SignerCodesign: {
		"-i":                  {},
		"-o":                  {},
		"-r":                  {},
		"-s":                  {},
		entitlementsFlag:      {},
		"--file-list":         {},
		"--identifier":        {},
		"--options":           {},
		"--prefix":            {},
		"--preserve-metadata": {},
		"--requirements":      {},
		"--resource-rules":    {},
		"--sign":              {},
		"--timestamp":         {},
	},
	SignerQuill: {
		"--apple-id":         {},
		entitlementsFlag:     {},
		"--notarize-timeout": {},
		"--notary-issuer":    {},
		"--notary-key":       {},
		"--notary-key-id":    {},
		"--output":           {},
		"--p12":              {},
		"--p12-password":     {},
		"--password":         {},
		"--team-id":          {},
	},
}

// Run resolves the real signer, rewrites arguments, and executes the signer.
//
// Run reads the invoked command and arguments from [os.Args], prints any error
// to stderr, and returns a command exit status.
// Build targets invoke it through the generated signing wrapper:
//
//	codesign --force --sign identity dist/lm-semantic-search-daemon
func Run() int {
	executable := ""
	var arguments []string
	if len(os.Args) > 0 {
		executable = os.Args[0]
		arguments = os.Args[1:]
	}

	slog.Debug("daemon entitlements signer starting", "argument_count", len(arguments))
	if err := run(executable, arguments); err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "%s: %v\n", errorPrefix, err)

		return 1
	}

	return 0
}

// ResolveRealSigner locates the underlying signing binary for signer.
//
// ResolveRealSigner skips wrapperExecutable's directory when searching PATH
// and rejects any candidate that resolves back to wrapperExecutable.
//
// Resolution order:
//   - Environment override (LMS_REAL_CODESIGN or LMS_REAL_QUILL) when set.
//   - /usr/bin/codesign for codesign, or PATH lookup for quill.
func ResolveRealSigner(signer SignerTool, wrapperExecutable string) (string, error) {
	var configured string
	var fallback string
	switch signer {
	case SignerCodesign:
		configured = strings.TrimSpace(os.Getenv(RealCodesignEnv))
		fallback = "/usr/bin/codesign"
	case SignerQuill:
		configured = strings.TrimSpace(os.Getenv(RealQuillEnv))
		fallback = string(SignerQuill)
	default:
		return "", wrapErrorDetail("select tool", string(signer), errUnsupportedTool)
	}

	candidate := configured
	if candidate == "" {
		candidate = fallback
	}

	resolved, err := resolveExecutable(candidate, filepath.Dir(wrapperExecutable))
	if err != nil {
		return "", err
	}

	sameExecutable, err := executablePathsMatch(resolved, wrapperExecutable)
	if err != nil {
		return "", err
	}

	if sameExecutable {
		return "", wrapErrorDetail(
			"check real signer",
			fmt.Sprintf("%s %q", signer, resolved),
			errWrapperExecutable,
		)
	}

	return resolved, nil
}

// RewriteArguments scopes daemon entitlements on signing invocations.
//
// Non-signing invocations and non-daemon targets pass through without adding
// the daemon entitlements flag.
//
// Behavior:
//   - Strips any existing --entitlements flag on signing invocations.
//   - Adds --entitlements with [Entitlements] only for the daemon binary.
func RewriteArguments(signer SignerTool, arguments []string) ([]string, error) {
	signingInvocation, err := isSigningInvocation(signer, arguments)
	if err != nil {
		return nil, err
	}

	if !signingInvocation {
		return append([]string(nil), arguments...), nil
	}

	rewritten, err := stripEntitlements(arguments)
	if err != nil {
		return nil, err
	}

	target, targetIndex, err := signingTarget(signer, rewritten)
	if err != nil {
		return nil, err
	}

	if filepath.Base(target) != daemonBinary {
		return rewritten, nil
	}

	switch signer {
	case SignerCodesign:
		withEntitlements := make([]string, 0, len(rewritten)+entitlementsArgPairCount)
		withEntitlements = append(withEntitlements, rewritten[:targetIndex]...)
		withEntitlements = append(withEntitlements, entitlementsFlag, Entitlements)
		withEntitlements = append(withEntitlements, rewritten[targetIndex:]...)

		return withEntitlements, nil
	case SignerQuill:
		return append(rewritten, entitlementsFlag, Entitlements), nil
	default:
		return nil, wrapErrorDetail("rewrite arguments for", string(signer), errUnsupportedTool)
	}
}

func run(executable string, arguments []string) error {
	signer := SignerTool(filepath.Base(executable))
	wrapperExecutable, err := os.Executable()
	if err != nil {
		return wrapError("locate wrapper executable", err)
	}

	realSigner, err := ResolveRealSigner(signer, wrapperExecutable)
	if err != nil {
		return err
	}

	rewritten, err := RewriteArguments(signer, arguments)
	if err != nil {
		return err
	}

	argv := make([]string, 0, len(rewritten)+1)
	argv = append(argv, realSigner)
	argv = append(argv, rewritten...)
	slog.Debug("execute real signer", "signer", signer, "argument_count", len(rewritten))
	// #nosec G702 -- realSigner is an absolute executable path checked against
	// the wrapper before syscall.Exec replaces this process.
	if execErr := syscall.Exec(realSigner, argv, os.Environ()); execErr != nil {
		return wrapError("execute real signer", execErr)
	}

	return nil
}

func resolveExecutable(candidate string, wrapperDirectory string) (string, error) {
	if filepath.IsAbs(candidate) || strings.ContainsRune(candidate, os.PathSeparator) {
		absoluteCandidate, err := filepath.Abs(candidate)
		if err != nil {
			return "", wrapError("make configured signer path absolute", err)
		}

		resolved, err := exec.LookPath(absoluteCandidate)
		if err != nil {
			return "", wrapError("locate configured signer", err)
		}

		return resolved, nil
	}

	return findExecutableOnPath(candidate, os.Getenv("PATH"), wrapperDirectory)
}

func findExecutableOnPath(
	executableName string,
	pathValue string,
	wrapperDirectory string,
) (string, error) {
	for _, pathEntry := range filepath.SplitList(pathValue) {
		if pathEntry == "" {
			pathEntry = "."
		}

		sameDirectory, err := directoryPathsMatch(pathEntry, wrapperDirectory)
		if err != nil {
			return "", err
		}

		if sameDirectory {
			continue
		}

		absoluteEntry, err := filepath.Abs(pathEntry)
		if err != nil {
			return "", wrapError("make signer PATH entry absolute", err)
		}

		resolved, err := exec.LookPath(filepath.Join(absoluteEntry, executableName))
		if err == nil {
			return resolved, nil
		}

		if !errors.Is(err, exec.ErrNotFound) {
			return "", wrapError("locate signer on PATH", err)
		}
	}

	return "", wrapErrorDetail("locate signer", executableName, errSignerNotFound)
}

func directoryPathsMatch(first string, second string) (bool, error) {
	firstAbsolute, err := filepath.Abs(first)
	if err != nil {
		return false, wrapError("make first directory path absolute", err)
	}

	secondAbsolute, err := filepath.Abs(second)
	if err != nil {
		return false, wrapError("make second directory path absolute", err)
	}

	firstInfo, firstOK := statDirectoryPath(firstAbsolute)
	secondInfo, secondOK := statDirectoryPath(secondAbsolute)
	if firstOK && secondOK {
		return os.SameFile(firstInfo, secondInfo), nil
	}

	return filepath.Clean(firstAbsolute) == filepath.Clean(secondAbsolute), nil
}

func statDirectoryPath(path string) (os.FileInfo, bool) {
	cleanPath := filepath.Clean(path)
	parentDirectory := filepath.Dir(cleanPath)
	entryName := filepath.Base(cleanPath)
	if parentDirectory == cleanPath {
		entryName = "."
	}

	root, err := os.OpenRoot(parentDirectory)
	if err != nil {
		return nil, false
	}

	defer func() {
		_ = root.Close()
	}()

	info, err := root.Stat(entryName)
	if err != nil {
		return nil, false
	}

	return info, true
}

func executablePathsMatch(first string, second string) (bool, error) {
	// #nosec G703 -- both paths are resolved executable candidates, and this
	// metadata check prevents the selected signer from recursing into the wrapper.
	firstInfo, err := os.Stat(first)
	if err != nil {
		return false, wrapError("inspect real signer executable", err)
	}

	secondInfo, err := os.Stat(second)
	if err != nil {
		return false, wrapError("inspect signer wrapper executable", err)
	}

	return os.SameFile(firstInfo, secondInfo), nil
}

func isSigningInvocation(signer SignerTool, arguments []string) (bool, error) {
	switch signer {
	case SignerCodesign:
		for _, argument := range arguments {
			if argument == "--sign" || argument == "-s" ||
				strings.HasPrefix(argument, "--sign=") {
				return true, nil
			}
		}

		return false, nil
	case SignerQuill:
		return len(arguments) > 0 && arguments[0] == "sign-and-notarize", nil
	default:
		return false, wrapErrorDetail("inspect invocation for", string(signer), errUnsupportedTool)
	}
}

func signingTarget(signer SignerTool, arguments []string) (string, int, error) {
	valueFlags, found := optionValueFlags[signer]
	if !found {
		return "", -1, wrapErrorDetail("locate target for", string(signer), errUnsupportedTool)
	}

	skipValue := false

	for argumentIndex, argument := range arguments {
		if skipValue {
			skipValue = false

			continue
		}

		if _, takesValue := valueFlags[argument]; takesValue {
			skipValue = true

			continue
		}

		if strings.HasPrefix(argument, "-") {
			continue
		}

		if signer == SignerQuill && argumentIndex == 0 {
			continue
		}

		if signedBinaryName(filepath.Base(argument)) {
			return argument, argumentIndex, nil
		}
	}

	return "", -1, nil
}

func signedBinaryName(baseName string) bool {
	return baseName == daemonBinary ||
		baseName == "lm-semantic-search" ||
		baseName == "lm-semantic-search-mcp"
}

func stripEntitlements(arguments []string) ([]string, error) {
	filtered := make([]string, 0, len(arguments))
	skipValue := false

	for _, argument := range arguments {
		if skipValue {
			skipValue = false

			continue
		}

		if argument == entitlementsFlag {
			skipValue = true

			continue
		}

		if strings.HasPrefix(argument, entitlementsFlagPrefix) {
			continue
		}

		filtered = append(filtered, argument)
	}

	if skipValue {
		return nil, wrapError("parse signing arguments", errMissingEntitlementsValue)
	}

	return filtered, nil
}

func wrapError(operation string, err error) error {
	slog.Error(operation+" failed", "err", err)

	return fmt.Errorf("%s: %w", operation, err)
}

func wrapErrorDetail(operation string, detail string, err error) error {
	slog.Error(operation+" failed", "err", err)

	return fmt.Errorf("%s %s: %w", operation, detail, err)
}

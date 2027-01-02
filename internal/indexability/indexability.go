// Package indexability is the single source of truth for whether a path should
// be indexed. It resolves git-style ignore rules with a git-pkgs matcher and
// then applies the content and size gates that decide a file's eligibility.
package indexability

import (
	"context"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"goodkind.io/lm-semantic-search/internal/fileio"

	"github.com/git-pkgs/gitignore"
	"goodkind.io/lm-semantic-search/internal/gitworktree"
)

// Reason names the gate that decided a path's indexability. The empty value
// Keep means the path passed every gate.
type Reason string

const (
	// Keep marks a path that passes every gate and stays indexable.
	Keep Reason = ""
	// ReasonOutOfScope marks a path that belongs to a nested same-repo worktree.
	ReasonOutOfScope Reason = "out-of-scope"
	// ReasonIgnored marks a path excluded by a git-style ignore rule.
	ReasonIgnored Reason = "ignored"
	// ReasonSubmodule marks a path inside a git submodule excluded from the
	// parent index by default.
	ReasonSubmodule Reason = "submodule"
	// ReasonNotRegular marks directories, symlinks, and other non-regular files.
	ReasonNotRegular Reason = "not-regular"
	// ReasonOversize marks regular files above the configured byte cap.
	ReasonOversize Reason = "oversize"
	// ReasonNonUTF8 marks files whose content is not valid UTF-8, the post-read
	// content gate DecideContent applies.
	ReasonNonUTF8 Reason = "non-utf-8"
)

// Decision is the indexability verdict for one path.
type Decision struct {
	// Indexed is true when the path passes every gate.
	Indexed bool
	// Reason names the gate that declined the path, or Keep when indexed.
	Reason Reason
}

// IgnoreOverrides supplies the per-codebase custom ignore patterns the daemon
// merged from --ignore, the MCP ignorePatterns argument, and the
// CUSTOM_IGNORE_PATTERNS env var. The resolver calls it while building a
// codebase's matcher and appends the returned patterns last, so a custom
// pattern wins over a repository re-include. A nil func means no overrides.
type IgnoreOverrides func(codebaseID string) []string

// SubmoduleAllowlist supplies per-codebase submodule names or paths that should
// be included in the parent index. A nil func means no submodules are included.
type SubmoduleAllowlist func(codebaseID string) []string

// Resolver answers indexability questions for many codebases. It caches one
// built ignore matcher per codebase id and rebuilds it lazily after
// InvalidateRules. Each codebase builds under its own once, so a slow first
// build for one codebase never blocks Decide for another.
type Resolver struct {
	mu         sync.Mutex
	entries    map[string]*ruleEntry
	overrides  IgnoreOverrides
	submodules SubmoduleAllowlist
}

// ruleEntry holds one codebase's lazily built rules. once guards the build so a
// codebase resolves exactly once until it is invalidated, without holding the
// resolver mutex across the filesystem walk.
type ruleEntry struct {
	once  sync.Once
	built *builtRules
}

// NewResolver returns a Resolver with an empty per-codebase rule cache. The
// overrides func supplies each codebase's custom ignore patterns, and submodules
// supplies the submodule names or paths allowed back into the parent index. Pass
// nil for either provider when there are none.
func NewResolver(overrides IgnoreOverrides, submodules SubmoduleAllowlist) *Resolver {
	return &Resolver{
		mu:         sync.Mutex{},
		entries:    map[string]*ruleEntry{},
		overrides:  overrides,
		submodules: submodules,
	}
}

// builtRules is the cached, resolved ignore state for one codebase.
type builtRules struct {
	matcher    *gitignore.Matcher
	commonDir  string
	submodules submoduleRules
	maxBytes   int64
}

// Decide applies the pre-read gates to relPath in this order: a path inside a
// nested same-repo worktree is out of scope, a path matched by a git-style
// ignore rule is ignored, a non-regular file is rejected, and an oversize file
// is rejected. relPath is slash-separated and relative to root, and info is the
// path's [os.FileInfo].
func (r *Resolver) Decide(
	ctx context.Context,
	codebaseID string,
	root string,
	relPath string,
	info os.FileInfo,
) Decision {
	rules := r.rulesFor(ctx, codebaseID, root)

	if reason := rules.scopeOrIgnore(root, relPath, info.IsDir()); reason != Keep {
		return Decision{Indexed: false, Reason: reason}
	}

	if keep, skip := eligibleByStat(info, rules.maxBytes); !keep {
		return Decision{Indexed: false, Reason: reasonForSkip(skip)}
	}

	return Decision{Indexed: true, Reason: Keep}
}

// DecideContent applies the post-read content gate to data: a file whose bytes
// are not valid UTF-8 is rejected, because Milvus requires every VarChar field
// to be valid UTF-8 on the gRPC wire. Decide already covers the pre-read
// size, scope, and not-regular gates; DecideContent is the second half of the
// file-set choke for the bytes only the caller can read, so merkle.Capture and
// the indexer route their content decision here instead of running the gate
// themselves.
func (r *Resolver) DecideContent(data []byte) Decision {
	if keep, skip := eligibleContent(data); !keep {
		return Decision{Indexed: false, Reason: reasonForSkip(skip)}
	}

	return Decision{Indexed: true, Reason: Keep}
}

// Ignored reports whether relPath is out of scope or git-ignored for the
// codebase, without needing the path's [os.FileInfo]. The watcher uses it on
// every event, including deletes and renames where the file is already gone, so
// structurally out-of-scope paths such as .git metadata never enqueue. Pass
// isDir when known; deleted paths can pass false, because the ancestor-directory
// check still catches a path under an ignored directory.
func (r *Resolver) Ignored(
	ctx context.Context,
	codebaseID string,
	root string,
	relPath string,
	isDir bool,
) bool {
	return r.rulesFor(ctx, codebaseID, root).scopeOrIgnore(root, relPath, isDir) != Keep
}

// scopeOrIgnore returns the scope or ignore reason for relPath, or Keep. It
// needs no file info: a path in a nested same-repo worktree is out of scope, the
// git directory is out of scope, and a path matched by a git-style rule is
// ignored.
//
// The git directory is metadata, never worktree content. This is structural
// scope, not an ignore rule: ".git" is never listed in .gitignore because git
// excludes its own directory implicitly, so the matcher alone would let .git/*
// churn through on every git operation. A linked worktree's ".git" is a file and
// is excluded the same way. ".gitignore" and ".gitattributes" stay indexable
// because the component is compared exactly to ".git".
func (rules *builtRules) scopeOrIgnore(root string, relPath string, isDir bool) Reason {
	if rules.commonDir != "" {
		absPath := filepath.Join(root, filepath.FromSlash(relPath))
		if gitworktree.PathInsideNestedWorktree(root, rules.commonDir, absPath) {
			return ReasonOutOfScope
		}

		if submoduleRoot, ok := rules.submodules.containing(
			root,
			rules.commonDir,
			relPath,
			absPath,
		); ok &&
			!rules.submodules.allowed(submoduleRoot) {
			return ReasonSubmodule
		}
	}

	if hasGitComponent(relPath) {
		return ReasonOutOfScope
	}

	if pathIgnored(rules.matcher, relPath, isDir) {
		return ReasonIgnored
	}

	return Keep
}

// IgnoreDetail reports whether relPath is excluded for the codebase and names
// the git-style rule that excluded it. It mirrors Ignored's verdict and adds
// the matched-pattern detail the status surface shows, so no caller runs its
// own matcher. The returned [gitignore.MatchResult] carries the matched pattern
// text and its source file. An out-of-scope path (a nested same-repo worktree
// or the .git directory) reports excluded with an empty pattern, because no
// .gitignore line names it. relPath is slash-separated and relative to root;
// pass isDir for a directory so a directory-only pattern matches.
func (r *Resolver) IgnoreDetail(
	ctx context.Context,
	codebaseID string,
	root string,
	relPath string,
	isDir bool,
) (gitignore.MatchResult, bool) {
	rules := r.rulesFor(ctx, codebaseID, root)
	reason := rules.scopeOrIgnore(root, relPath, isDir)
	if reason == Keep {
		return gitignore.MatchResult{}, false
	}

	if reason != ReasonIgnored {
		return gitignore.MatchResult{Ignored: true}, true
	}

	return ignoreDetail(rules.matcher, relPath, isDir), true
}

// ignoreDetail returns the matched-pattern detail for relPath, honoring git's
// directory-exclusion rule by reporting the first excluded ancestor directory's
// pattern before the leaf's own. It mirrors pathIgnored's ancestor walk so the
// detail names the same rule that decided the verdict. The matcher uses the
// trailing-slash convention to recognize directories, so each ancestor and an
// isDir leaf carry a trailing slash.
func ignoreDetail(matcher *gitignore.Matcher, relPath string, isDir bool) gitignore.MatchResult {
	normalized := strings.Trim(strings.ReplaceAll(relPath, "\\", "/"), "/")
	if normalized == "" {
		return gitignore.MatchResult{}
	}

	parts := strings.Split(normalized, "/")
	for index := 1; index < len(parts); index++ {
		ancestor := strings.Join(parts[:index], "/") + "/"
		if detail := matcher.MatchDetail(ancestor); detail.Ignored {
			return detail
		}
	}

	leaf := normalized
	if isDir {
		leaf += "/"
	}

	return matcher.MatchDetail(leaf)
}

// InvalidateRules drops the cached matcher for codebaseID so the next Decide
// rebuilds it. Callers invalidate after a .gitignore or other ignore source
// changes on disk.
func (r *Resolver) InvalidateRules(codebaseID string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.entries, codebaseID)
}

// rulesFor returns the cached rules for codebaseID, building them on first use.
// The resolver mutex guards only the entry map; the filesystem walk runs under
// the entry's own once, so building one codebase never blocks Decide for
// another.
func (r *Resolver) rulesFor(ctx context.Context, codebaseID string, root string) *builtRules {
	r.mu.Lock()
	entry, found := r.entries[codebaseID]
	if !found {
		entry = &ruleEntry{once: sync.Once{}, built: nil}
		r.entries[codebaseID] = entry
	}

	r.mu.Unlock()

	entry.once.Do(func() {
		entry.built = r.buildRules(ctx, codebaseID, root)
	})

	return entry.built
}

// pathIgnored reports whether relPath is excluded by matcher. It honors git's
// rule that a file under an excluded directory stays excluded even when a later
// pattern tries to re-include it, by checking every ancestor directory first.
// git-pkgs leaves that rule to the caller: its MatchPath re-includes a file
// under an excluded directory, so the ancestor walk here enforces it.
func pathIgnored(matcher *gitignore.Matcher, relPath string, isDir bool) bool {
	normalized := strings.Trim(strings.ReplaceAll(relPath, "\\", "/"), "/")
	if normalized == "" {
		return false
	}

	parts := strings.Split(normalized, "/")
	for index := 1; index < len(parts); index++ {
		if matcher.MatchPath(strings.Join(parts[:index], "/"), true) {
			return true
		}
	}

	return matcher.MatchPath(normalized, isDir)
}

// hasGitComponent reports whether relPath has a path component exactly equal to
// ".git", meaning it is the git directory, a linked worktree's ".git" pointer
// file, or content beneath either. git tracks nothing there, so the resolver
// treats it as out of scope rather than relying on a .gitignore pattern that
// never exists.
func hasGitComponent(relPath string) bool {
	normalized := strings.Trim(strings.ReplaceAll(relPath, "\\", "/"), "/")
	if normalized == "" {
		return false
	}

	return slices.Contains(strings.Split(normalized, "/"), ".git")
}

// buildRules resolves the ignore matcher and size cap for the codebase rooted at
// root. Sources are added in order of increasing priority, which is the order
// git-pkgs matches in (last match wins): global excludes, the project ignore,
// the built-in content denylist, the repo info/exclude, each .gitignore from the
// root down the tree, then the per-codebase custom override patterns. The
// content denylist stays below .gitignore so a repository's own re-include rule
// can still index a denylisted name; the custom overrides stay above .gitignore
// so a user-supplied pattern wins over a repository re-include.
func (r *Resolver) buildRules(ctx context.Context, codebaseID string, root string) *builtRules {
	// The registry's WorktreeCommonDir is the source of truth, but the resolver
	// derives commonDir from the path here because CommonDirAt is a deterministic
	// function of root's on-disk .git topology and so cannot drift from it.
	commonDir, _ := gitworktree.CommonDirAt(root)

	allowlist := []string(nil)
	if r.submodules != nil {
		allowlist = r.submodules(codebaseID)
	}

	submodules := buildSubmoduleRules(ctx, root, allowlist)

	matcher := seedMatcher(ctx, commonDir)
	addGitignoreFiles(ctx, matcher, root, commonDir, submodules)
	if r.overrides != nil {
		if extra := r.overrides(codebaseID); len(extra) > 0 {
			matcher.AddPatterns([]byte(strings.Join(extra, "\n")), "")
		}
	}

	return &builtRules{
		matcher:    matcher,
		commonDir:  commonDir,
		submodules: submodules,
		maxBytes:   maxFileBytes(),
	}
}

// seedMatcher builds the matcher with every ignore source that precedes the
// nested .gitignore walk and the per-codebase overrides, in the increasing
// priority order git-pkgs matches in: global excludes, the project ignore, the
// built-in content denylist, then the repo info/exclude. Both buildRules and
// IgnoreSources seed from here so the walk's pruning is identical in both.
func addIgnoreFile(ctx context.Context, matcher *gitignore.Matcher, path, base string) {
	_, err := fileio.Run(
		ctx,
		"indexability.ignore",
		path,
		func(source string) (bool, error) {
			matcher.AddFromFile(source, base)
			return true, nil
		},
	)
	if err != nil {
		slog.DebugContext(ctx, "ignore read canceled", "err", err)
	}
}

func seedMatcher(ctx context.Context, commonDir string) *gitignore.Matcher {
	matcher := gitignore.New("")
	addGlobalExcludes(ctx, matcher)
	addIgnoreFile(ctx, matcher, contextIgnorePath(ctx), "")
	matcher.AddPatterns([]byte(strings.Join(contentBuiltinPatterns, "\n")), "")
	if commonDir != "" {
		addIgnoreFile(ctx, matcher, filepath.Join(commonDir, "info", "exclude"), "")
	}

	return matcher
}

// IgnoreSources returns the ordered set of ignore-source file paths the
// resolver reads when it builds rules for a codebase rooted at root: the global
// excludes files, the ~/.context/.contextignore path, the repo
// .git/info/exclude resolved through the common dir, then a candidate
// .gitignore path for each directory the same pruned walk buildRules uses
// visits. The paths are candidates: like globalExcludePaths, a per-directory
// .gitignore path is listed whether or not the file exists on disk, so a
// missing file is a source the observer still watches for creation. It is the
// one definition of which on-disk files decide indexability, so a freshness
// observer learns the set to watch from here rather than keeping its own. The
// walk is read-only and mutates no cache; per-codebase override patterns are
// not files and are excluded. Empty candidate paths are dropped, and duplicate
// paths are removed preserving first-occurrence order, since git's
// core.excludesFile can resolve to the same path as the default XDG location.
func (r *Resolver) IgnoreSources(ctx context.Context, codebaseID string, root string) []string {
	commonDir, _ := gitworktree.CommonDirAt(root)

	sources := make([]string, 0)

	for _, path := range globalExcludePaths(ctx) {
		if path != "" {
			sources = append(sources, path)
		}
	}

	if contextIgnore := contextIgnorePath(ctx); contextIgnore != "" {
		sources = append(sources, contextIgnore)
	}

	if commonDir != "" {
		sources = append(sources, filepath.Join(commonDir, "info", "exclude"))
	}

	// Resolve the submodule allowlist from the same provider buildRules uses, so
	// the walk visits an allowlisted (indexed) submodule and lists its .gitignore
	// files. Otherwise the periodic CheckSources backstop would never watch those
	// files and a change inside an allowlisted submodule could leave the cache
	// stale when the watcher is off or misses the event.
	allowlist := []string(nil)
	if r.submodules != nil {
		allowlist = r.submodules(codebaseID)
	}

	submodules := buildSubmoduleRules(ctx, root, allowlist)
	matcher := seedMatcher(ctx, commonDir)
	sources = append(sources, addGitignoreFiles(ctx, matcher, root, commonDir, submodules)...)

	return dedupeStringsPreservingOrder(sources)
}

// dedupeStringsPreservingOrder returns values with later duplicates removed,
// keeping first-occurrence order. IgnoreSources uses it to honor its ordered-set
// contract when two ignore-source candidates resolve to the same path.
func dedupeStringsPreservingOrder(values []string) []string {
	seen := make(map[string]bool, len(values))

	deduped := make([]string, 0, len(values))
	for _, value := range values {
		if seen[value] {
			continue
		}

		seen[value] = true
		deduped = append(deduped, value)
	}

	return deduped
}

// IsIgnoreSourcePath reports, without a tree walk, whether an in-tree path is one
// of a codebase's ignore sources: any .gitignore file, or the repo
// <commonDir>/info/exclude. The common dir is <root>/.git for a normal repo and
// the shared dir for a linked worktree, so this matches IgnoreSources, which
// also lists info/exclude only when the common dir resolves. It is the
// per-event variant of IgnoreSources for the watcher hot path; out-of-tree
// sources (global excludes, ~/.context/.contextignore) are caught by the
// periodic CheckSources backstop. Conservative: any .gitignore edit
// invalidates, since a parent rule change can make a nested .gitignore relevant.
func (r *Resolver) IsIgnoreSourcePath(path string, commonDir string) bool {
	base := filepath.Base(path)
	if base == ".gitignore" || base == ".gitmodules" {
		return true
	}

	return commonDir != "" && path == filepath.Join(commonDir, "info", "exclude")
}

// addGitignoreFiles walks root top-down, adding each directory's .gitignore to
// matcher scoped to that directory. It prunes a child directory when the rules
// gathered so far already exclude it, mirroring git's refusal to descend into an
// ignored directory, and it stops at a nested same-repo worktree boundary. The
// codebase root's own .git entry is skipped because it is never content. It
// returns the .gitignore path it visited for each walked directory, so
// IgnoreSources can report the same set this walk reads without a second walk
// definition.
func addGitignoreFiles(
	ctx context.Context,
	matcher *gitignore.Matcher,
	root string,
	commonDir string,
	submodules submoduleRules,
) []string {
	sources := make([]string, 0)
	var walk func(relDir string)
	walk = func(relDir string) {
		if ctx.Err() != nil {
			return
		}

		currentDir := filepath.Join(root, filepath.FromSlash(relDir))
		entries, err := fileio.Run(ctx, "indexability.addGitignoreFiles", currentDir, os.ReadDir)
		if err != nil {
			slog.WarnContext(
				ctx,
				"indexability: read directory failed",
				"path",
				currentDir,
				"err",
				err,
			)

			return
		}

		gitignorePath := filepath.Join(currentDir, ".gitignore")
		addIgnoreFile(ctx, matcher, gitignorePath, relDir)
		sources = append(sources, gitignorePath)
		// Git only reads .gitmodules at a repo root: the codebase root, or an
		// allowlisted submodule's own root whose nested submodules it declares.
		// Parsing it in every directory does a wasted os.ReadFile per dir and
		// doubles the IgnoreSources list, so limit it to those roots and only when
		// the file is actually present in this directory's already-read entries.
		atAllowedSubmoduleRoot := relDir != "" && submodules.isRoot(relDir) &&
			submodules.allowed(relDir)
		if (relDir == "" || atAllowedSubmoduleRoot) && dirEntriesContain(entries, ".gitmodules") {
			submodules.addGitmodules(ctx, currentDir, relDir)
			sources = append(sources, filepath.Join(currentDir, ".gitmodules"))
		}

		for _, entry := range entries {
			if !entry.IsDir() || entry.Name() == ".git" {
				continue
			}

			childRel := entry.Name()
			if relDir != "" {
				childRel = relDir + "/" + entry.Name()
			}

			childAbs := filepath.Join(currentDir, entry.Name())
			if childWalkBlocked(matcher, root, commonDir, submodules, childRel, childAbs) {
				continue
			}

			walk(childRel)
		}
	}
	walk("")

	return sources
}

// childWalkBlocked reports whether the top-down walk must not descend into a
// child directory: a nested same-repo worktree boundary, a submodule root that
// is not allowlisted, or a directory the gathered .gitignore rules already
// exclude. It registers a filesystem-detected submodule root as a side effect so
// a later isRoot check sees it.
func childWalkBlocked(
	matcher *gitignore.Matcher,
	root string,
	commonDir string,
	submodules submoduleRules,
	childRel string,
	childAbs string,
) bool {
	if gitworktree.WorktreeOfRepo(childAbs, commonDir) {
		return true
	}

	if relRoot, ok := submodules.containing(root, commonDir, childRel, childAbs); ok {
		submodules.add(relRoot, "")
		if !submodules.allowed(relRoot) {
			return true
		}
	}

	if submodules.isRoot(childRel) && !submodules.allowed(childRel) {
		return true
	}

	return matcher.MatchPath(childRel, true)
}

// dirEntriesContain reports whether name is present as a non-directory entry in
// an already-read directory listing, letting a caller test for a file like
// .gitmodules without a separate stat.
func dirEntriesContain(entries []os.DirEntry, name string) bool {
	for _, entry := range entries {
		if entry.Name() == name && !entry.IsDir() {
			return true
		}
	}

	return false
}

// contextIgnorePath returns the project-global ignore file at
// ~/.context/.contextignore, matching the discovery package's loader. It returns
// an empty path when the home directory cannot be resolved; AddFromFile treats
// an empty or missing path as a no-op.
func contextIgnorePath(ctx context.Context) string {
	home, err := os.UserHomeDir()
	if err != nil {
		slog.WarnContext(ctx, "indexability: resolve home directory failed", "err", err)
		return ""
	}

	return filepath.Join(home, ".context", ".contextignore")
}

// addGlobalExcludes adds git's global excludes to matcher. It honors a
// core.excludesFile configured in $GIT_CONFIG_GLOBAL or ~/.gitconfig and also
// reads the default ~/.config/git/ignore location, lowest priority first.
func addGlobalExcludes(ctx context.Context, matcher *gitignore.Matcher) {
	for _, path := range globalExcludePaths(ctx) {
		addIgnoreFile(ctx, matcher, path, "")
	}
}

// globalExcludePaths returns the candidate global excludes files in increasing
// priority: the default XDG location first, then any configured excludesFile.
// The default honors git's order: $XDG_CONFIG_HOME/git/ignore when XDG_CONFIG_HOME
// is set, otherwise ~/.config/git/ignore.
func globalExcludePaths(ctx context.Context) []string {
	paths := make([]string, 0, 2)
	if xdg := os.Getenv("XDG_CONFIG_HOME"); xdg != "" {
		paths = append(paths, filepath.Join(xdg, "git", "ignore"))
	} else if home, err := os.UserHomeDir(); err == nil {
		paths = append(paths, filepath.Join(home, ".config", "git", "ignore"))
	}

	if configured := excludesFileFromConfig(ctx); configured != "" {
		paths = append(paths, configured)
	}

	return paths
}

// excludesFileFromConfig returns the resolved core.excludesFile path from the
// first git config file that declares it, or empty when none does.
func excludesFileFromConfig(ctx context.Context) string {
	for _, configPath := range gitConfigPaths(ctx) {
		if value := readExcludesFileKey(ctx, configPath); value != "" {
			return expandHome(value)
		}
	}

	return ""
}

// gitConfigPaths returns the global git config files to inspect, in priority
// order: $GIT_CONFIG_GLOBAL first, then ~/.gitconfig.
func gitConfigPaths(ctx context.Context) []string {
	paths := make([]string, 0, 2)
	if env := os.Getenv("GIT_CONFIG_GLOBAL"); env != "" {
		paths = append(paths, env)
	}

	home, err := os.UserHomeDir()
	if err != nil {
		slog.WarnContext(ctx, "indexability: resolve home directory failed", "err", err)
		return paths
	}

	return append(paths, filepath.Join(home, ".gitconfig"))
}

// readExcludesFileKey returns the core.excludesFile value from a git config
// file, or empty when the file or key is absent.
func readExcludesFileKey(ctx context.Context, configPath string) string {
	data, err := fileio.Run(ctx, "indexability.readExcludesFileKey", configPath, os.ReadFile)
	if err != nil {
		return ""
	}

	inCore := false

	for raw := range strings.SplitSeq(string(data), "\n") {
		line := strings.TrimSpace(raw)
		if strings.HasPrefix(line, "[") {
			inCore = strings.EqualFold(sectionName(line), "core")
			continue
		}

		if !inCore {
			continue
		}

		key, value, found := strings.Cut(line, "=")
		if !found {
			continue
		}

		if strings.EqualFold(strings.TrimSpace(key), "excludesfile") {
			return unquoteConfigValue(strings.TrimSpace(value))
		}
	}

	return ""
}

// sectionName extracts the section name from a git config "[section ...]"
// header line.
func sectionName(line string) string {
	trimmed := strings.TrimSpace(strings.Trim(line, "[]"))
	if name, _, found := strings.Cut(trimmed, " "); found {
		return name
	}

	return trimmed
}

// unquoteConfigValue strips one matching pair of surrounding double or single
// quotes from a git config value, so excludesfile = "~/path" resolves to ~/path.
func unquoteConfigValue(value string) string {
	if len(value) >= 2 {
		first := value[0]
		last := value[len(value)-1]
		if (first == '"' || first == '\'') && last == first {
			return value[1 : len(value)-1]
		}
	}

	return value
}

// tildeMarker is the leading byte git config uses to abbreviate the user's home
// directory in a path value.
const tildeMarker = '~'

// expandHome expands a leading tilde in path to the user's home directory, since
// Go's file APIs do not expand it. A bare "~user" form is left untouched.
func expandHome(path string) string {
	if len(path) == 0 || path[0] != tildeMarker {
		return path
	}

	if len(path) > 1 && path[1] != '/' {
		return path
	}

	home, err := os.UserHomeDir()
	if err != nil {
		return path
	}

	return filepath.Join(home, path[1:])
}

// contentBuiltinPatterns is the built-in content denylist: file-extension,
// lockfile, and minified-bundle globs that are never useful to index. It
// deliberately omits directory ignores such as node_modules/ or dist/, which
// git's own ignore files now own.
var contentBuiltinPatterns = []string{
	".DS_Store",
	".env",
	".env.*",
	"*.swp",
	"*.swo",
	"*.log",
	"*.local",
	"*.min.js",
	"*.min.css",
	"*.min.map",
	"*.bundle.js",
	"*.bundle.css",
	"*.chunk.js",
	"*.vendor.js",
	"*.polyfills.js",
	"*.runtime.js",
	"*.map",
	// Image formats.
	"*.png",
	"*.jpg",
	"*.jpeg",
	"*.gif",
	"*.ico",
	"*.webp",
	"*.bmp",
	"*.tiff",
	"*.tif",
	"*.heic",
	"*.avif",
	// Document and archive binaries.
	"*.pdf",
	"*.doc",
	"*.docx",
	"*.xls",
	"*.xlsx",
	"*.ppt",
	"*.pptx",
	"*.zip",
	"*.tar",
	"*.tgz",
	"*.gz",
	"*.bz2",
	"*.xz",
	"*.7z",
	"*.rar",
	"*.dmg",
	"*.iso",
	// Native, compiled, and packaged binaries.
	"*.exe",
	"*.dll",
	"*.so",
	"*.dylib",
	"*.o",
	"*.obj",
	"*.a",
	"*.lib",
	"*.class",
	"*.jar",
	"*.war",
	"*.ear",
	"*.wasm",
	"*.pyc",
	"*.pyo",
	"*.pyd",
	// Fonts.
	"*.ttf",
	"*.otf",
	"*.woff",
	"*.woff2",
	"*.eot",
	// Audio and video.
	"*.mp3",
	"*.mp4",
	"*.mov",
	"*.avi",
	"*.mkv",
	"*.webm",
	"*.wav",
	"*.flac",
	"*.ogg",
	// Databases and embedded blobs.
	"*.sqlite",
	"*.sqlite3",
	"*.db",
	"*.bin",
	// Package lockfiles.
	"package-lock.json",
	"yarn.lock",
	"pnpm-lock.yaml",
	"Cargo.lock",
	"Gemfile.lock",
	"composer.lock",
	"poetry.lock",
	"uv.lock",
	"MODULE.bazel.lock",
	"go.sum",
}

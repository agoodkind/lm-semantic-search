// Package merkle captures per-file hashes for daemon-owned sync checks.
package merkle

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"goodkind.io/lm-semantic-search/internal/fileio"

	"goodkind.io/lm-semantic-search/internal/discovery"
	"goodkind.io/lm-semantic-search/internal/indexability"
	"goodkind.io/lm-semantic-search/internal/model"
	"goodkind.io/lm-semantic-search/internal/store"
)

// InodeRef captures the host filesystem identifiers for one snapshot file.
// Device is the operating system's device id rendered as a base-10 string
// for the same comparable-token reason the daemon's inodeIdentity uses;
// Inode is the inode number from Stat_t.Ino. When both fields are zero the
// snapshot entry predates inode capture and the caller must fall back to
// path-only identity for that file.
type InodeRef struct {
	Device string `json:"d,omitempty"`
	Inode  uint64 `json:"i,omitempty"`
}

// IsZero reports whether the ref carries no usable identifier. An entry
// without a device or inode value is treated as path-only by callers.
func (ref InodeRef) IsZero() bool {
	return ref.Device == "" && ref.Inode == 0
}

// Snapshot stores one content hash per relative file path. ConfigDigest
// records the IgnoreDigest of the request that produced these hashes so a
// resuming run can detect when a config change has invalidated the
// checkpoint and trigger a fresh embed pass.
//
// Inodes is the optional per-path (device, inode) sidecar that lets the
// converge decision table detect renames and hardlinks without
// re-embedding. A path missing from Inodes is treated as path-only by
// LookupByInode; that branch falls through to the normal embed path.
type Snapshot struct {
	ConfigDigest string              `json:"config_digest,omitempty"`
	Files        map[string]string   `json:"files"`
	Inodes       map[string]InodeRef `json:"inodes,omitempty"`
}

// Hash returns a deterministic digest for the snapshot content that drives both
// the semantic index and the graph index. It intentionally includes the config
// digest and tracked file hashes, which are the inputs that make one indexed
// corpus differ from another.
func (snapshot *Snapshot) Hash() string {
	hash := sha256.New()
	hash.Write([]byte("config:"))
	hash.Write([]byte(snapshot.ConfigDigest))
	hash.Write([]byte{0})

	paths := make([]string, 0, len(snapshot.Files))
	for path := range snapshot.Files {
		paths = append(paths, path)
	}

	slices.Sort(paths)

	for _, path := range paths {
		hash.Write([]byte(path))
		hash.Write([]byte{0})
		hash.Write([]byte(snapshot.Files[path]))
		hash.Write([]byte{0})
	}

	return hex.EncodeToString(hash.Sum(nil))
}

// LookupByInode returns every recorded path whose (device, inode) matches
// the supplied reference. An empty result means the inode has not been
// observed under another path in this codebase.
func (snapshot *Snapshot) LookupByInode(ref InodeRef) []string {
	if ref.IsZero() || len(snapshot.Inodes) == 0 {
		return nil
	}

	matches := make([]string, 0)

	for path, recorded := range snapshot.Inodes {
		if recorded == ref {
			matches = append(matches, path)
		}
	}

	return matches
}

// RecordInode stamps the (device, inode) sidecar entry for relativePath,
// allocating the sidecar map on first use. A zero ref clears the entry.
func (snapshot *Snapshot) RecordInode(relativePath string, ref InodeRef) {
	if ref.IsZero() {
		if snapshot.Inodes != nil {
			delete(snapshot.Inodes, relativePath)
		}

		return
	}

	if snapshot.Inodes == nil {
		snapshot.Inodes = map[string]InodeRef{}
	}

	snapshot.Inodes[relativePath] = ref
}

// ForgetInode drops the (device, inode) sidecar entry for relativePath.
// Safe to call when the entry does not exist.
func (snapshot *Snapshot) ForgetInode(relativePath string) {
	if snapshot.Inodes == nil {
		return
	}

	delete(snapshot.Inodes, relativePath)
}

// HasFile reports whether relativePath is recorded as an indexed file. The path
// must be repo-relative and slash-separated, matching how Capture stores keys.
// This is the exact-file membership check; use CoversPath to also match a
// directory that contains indexed files.
func (snapshot *Snapshot) HasFile(relativePath string) bool {
	_, ok := snapshot.Files[relativePath]
	return ok
}

// CoversPath reports whether the snapshot records relativePath as an indexed
// file or, when relativePath names a directory, records any indexed file
// beneath it. It is the per-file membership source of truth: a path covered
// here is searchable through the index. The path must be repo-relative and
// slash-separated; the empty string or "." matches when any file is indexed.
func (snapshot *Snapshot) CoversPath(relativePath string) bool {
	if relativePath == "" || relativePath == "." {
		return len(snapshot.Files) > 0
	}

	if snapshot.HasFile(relativePath) {
		return true
	}

	prefix := relativePath + "/"

	for indexedPath := range snapshot.Files {
		if strings.HasPrefix(indexedPath, prefix) {
			return true
		}
	}

	return false
}

// Capture walks a codebase once and records content hashes for the tracked
// files. The walk lists files through discovery, which defers every scope and
// ignore decision to internal/indexability; Capture then routes the size and
// content gates back through the same resolver so the snapshot's file set
// matches the indexer's. The resolver and codebaseID are threaded into
// discovery and the gate choke so the walk uses the daemon's one shared
// indexability resolver.
//
// Capture also records the (device, inode) entry of each recorded regular file
// from the stat result that the size gate reads. Capture does not record an
// entry for a symbolic link or on a platform without inode identity.
func Capture(
	ctx context.Context,
	resolver *indexability.Resolver,
	codebaseID string,
	root string,
	_ model.IndexConfig,
) (Snapshot, error) {
	discoveryResult, err := discovery.Discover(ctx, resolver, codebaseID, root)
	if err != nil {
		return Snapshot{}, fmt.Errorf("discover sync files under %s: %w", root, err)
	}

	snapshot := Snapshot{
		ConfigDigest: "",
		Files:        make(map[string]string, len(discoveryResult.Files)),
		Inodes:       nil,
	}
	for _, path := range discoveryResult.Files {
		if err := ctx.Err(); err != nil {
			return Snapshot{}, fmt.Errorf("capture snapshot cancelled: %w", err)
		}

		// Capture calls os.Lstat to identify symbolic links and read regular-file
		// metadata for resolver.Decide and inodeFromFileInfo. For a symbolic link,
		// Capture calls os.Stat to read the target metadata for resolver.Decide.
		// Capture does not record an inode entry for a symbolic link.
		info, err := fileio.Stat(ctx, "merkle.Capture", path, os.Lstat)
		symlink := err == nil && info.Mode()&os.ModeSymlink != 0
		if symlink {
			info, err = fileio.Stat(ctx, "merkle.Capture", path, os.Stat)
		}

		if err != nil {
			// A file the walk listed can vanish before the stat (a delete or a
			// dangling symlink between discovery and capture). Skip it like the
			// indexer does for an absent file rather than failing the whole
			// snapshot, so the sync still converges on the files that remain.
			if errors.Is(err, os.ErrNotExist) {
				continue
			}

			slog.ErrorContext(ctx, "stat file for snapshot failed", "path", path, "err", err)

			return Snapshot{}, fmt.Errorf("stat file for snapshot %s: %w", path, err)
		}

		relativePath, err := filepath.Rel(root, path)
		if err != nil {
			slog.ErrorContext(
				ctx,
				"compute snapshot relative path failed",
				"root",
				root,
				"path",
				path,
				"err",
				err,
			)

			return Snapshot{}, fmt.Errorf("compute snapshot relative path for %s: %w", path, err)
		}

		// Route the stat-stage gate through the resolver so the snapshot's file
		// set matches the indexer's; discovery already applied scope and ignore,
		// so this re-check only adds the size and not-regular verdicts.
		if !resolver.Decide(ctx, codebaseID, root, filepath.ToSlash(relativePath), info).Indexed {
			continue
		}

		data, err := fileio.Run(ctx, "merkle.Capture", path, os.ReadFile)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) || skipReadFailureForSnapshot(path) {
				continue
			}

			slog.ErrorContext(ctx, "read file for snapshot failed", "path", path, "err", err)

			return Snapshot{}, fmt.Errorf("read file for snapshot %s: %w", path, err)
		}

		// Route the content gate through the same resolver so the indexer and
		// merkle agree on the file set. Otherwise every sync treats the same
		// skipped file as "modified" forever and the delta loop never converges.
		if !resolver.DecideContent(data).Indexed {
			continue
		}

		snapshot.Files[relativePath] = digestBytes(data)
		if !symlink {
			snapshot.RecordInode(relativePath, inodeFromFileInfo(info))
		}
	}

	return snapshot, nil
}

func skipReadFailureForSnapshot(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		// The file can vanish between the failed read and this stat. A gone file
		// is skipped so the snapshot still converges; any other stat error is a
		// real read failure that should surface.
		return errors.Is(err, os.ErrNotExist)
	}

	return !info.Mode().IsRegular()
}

// WriteSnapshot persists a snapshot atomically.
func WriteSnapshot(path string, snapshot Snapshot) error {
	slog.Debug("write Merkle snapshot", "path", path, "files", len(snapshot.Files))

	data, err := json.MarshalIndent(snapshot, "", "  ")
	if err != nil {
		slog.Error("marshal Merkle snapshot failed", "path", path, "err", err)
		return fmt.Errorf("marshal snapshot %s: %w", path, err)
	}

	if err := store.EnsureDir(filepath.Dir(path)); err != nil {
		slog.Error("ensure Merkle directory failed", "path", path, "err", err)
		return fmt.Errorf("ensure Merkle directory for %s: %w", path, err)
	}

	tempFile, err := os.CreateTemp(filepath.Dir(path), ".tmp-*")
	if err != nil {
		slog.Error("create temp Merkle snapshot failed", "path", path, "err", err)
		return fmt.Errorf("create temp snapshot %s: %w", path, err)
	}

	tempPath := tempFile.Name()

	if _, err := tempFile.Write(data); err != nil {
		tempFile.Close()
		_ = os.Remove(tempPath)
		slog.Error("write temp Merkle snapshot failed", "path", tempPath, "err", err)

		return fmt.Errorf("write temp snapshot %s: %w", tempPath, err)
	}

	if err := tempFile.Close(); err != nil {
		_ = os.Remove(tempPath)
		slog.Error("close temp Merkle snapshot failed", "path", tempPath, "err", err)

		return fmt.Errorf("close temp snapshot %s: %w", tempPath, err)
	}

	if err := os.Rename(tempPath, path); err != nil {
		slog.Error("rename temp Merkle snapshot failed", "from", tempPath, "to", path, "err", err)

		return fmt.Errorf("rename temp snapshot %s to %s: %w", tempPath, path, err)
	}

	return nil
}

// ErrConfigDigestMismatch reports that a snapshot on disk was written under a
// different index config than the one the caller is reading it for, so its
// per-file hashes cannot seed the current build.
var ErrConfigDigestMismatch = errors.New("merkle snapshot was written for a different index config")

// LoadSnapshotForConfig returns the snapshot at path when its ConfigDigest
// matches the requested digest. A missing, unreadable, or mismatched snapshot
// returns an empty snapshot stamped with the requested digest so the caller can
// begin writing per-file checkpoints under the new config, along with the error
// that says which of those three it was: an [os.ErrNotExist] for no file,
// [ErrConfigDigestMismatch] for another config's file, and the read or parse
// failure otherwise.
//
// An absent snapshot is never reported here as a fault. Whether a codebase
// should own a checkpoint depends on its recorded indexing history, which this
// package does not hold, so the caller that does holds that decision and this
// package only says what it found. A caller that only needs a seed can ignore
// the error and use the empty snapshot.
//
// legacyAcceptDigest salvages snapshots that predate the ConfigDigest
// field. When a snapshot's stored digest is empty and the supplied
// legacy digest matches the request, the snapshot is treated as valid
// and returned with the request digest stamped in memory.
func LoadSnapshotForConfig(
	ctx context.Context,
	path string,
	configDigest string,
	legacyAcceptDigest string,
) (Snapshot, error) {
	empty := Snapshot{ConfigDigest: configDigest, Files: map[string]string{}, Inodes: nil}
	snapshot, err := ReadSnapshot(ctx, path)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			slog.Warn("load merkle snapshot failed; treating as empty", "path", path, "err", err)
		}

		return empty, err
	}

	storedDigest := snapshot.ConfigDigest
	if storedDigest == "" {
		storedDigest = legacyAcceptDigest
	}

	if storedDigest != configDigest {
		slog.Info(
			"merkle snapshot config digest mismatch; starting fresh checkpoint",
			"path",
			path,
			"snapshot_digest",
			snapshot.ConfigDigest,
			"request_digest",
			configDigest,
		)

		return empty, fmt.Errorf("load snapshot %s: %w", path, ErrConfigDigestMismatch)
	}

	snapshot.ConfigDigest = configDigest

	return snapshot, nil
}

// LoadOptionalSnapshotForConfig is [LoadSnapshotForConfig] for a checkpoint
// whose absence carries no information, so the caller has nothing to do with
// the error. That is the staging bootstrap checkpoint, which a build that was
// interrupted before its first per-file write legitimately never created.
func LoadOptionalSnapshotForConfig(
	ctx context.Context,
	path string,
	configDigest string,
	legacyAcceptDigest string,
) Snapshot {
	snapshot, _ := LoadSnapshotForConfig(ctx, path, configDigest, legacyAcceptDigest)
	return snapshot
}

// ReadSnapshot loads one persisted snapshot. A missing file returns an error
// wrapping [os.ErrNotExist] and is logged at debug: this package cannot tell a
// lost checkpoint from one that was never written, so it never reports an
// absent file as a fault. A file that exists but cannot be read or parsed is a
// real failure and is logged as one.
func ReadSnapshot(ctx context.Context, path string) (Snapshot, error) {
	slog.Debug("read Merkle snapshot", "path", path)

	data, err := fileio.Run(ctx, "merkle.ReadSnapshot", path, os.ReadFile)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			slog.Debug("read Merkle snapshot not found; starting fresh", "path", path)
		} else {
			slog.Error("read Merkle snapshot failed", "path", path, "err", err)
		}

		return Snapshot{}, fmt.Errorf("read snapshot %s: %w", path, err)
	}

	var snapshot Snapshot
	if err := json.Unmarshal(data, &snapshot); err != nil {
		slog.Error("unmarshal Merkle snapshot failed", "path", path, "err", err)
		return Snapshot{}, fmt.Errorf("unmarshal snapshot %s: %w", path, err)
	}

	if snapshot.Files == nil {
		snapshot.Files = map[string]string{}
	}

	return snapshot, nil
}

// Diff describes the per-file changes between two snapshots.
type Diff struct {
	Added    []string // relative paths present in current, absent in prev
	Modified []string // present in both, hash differs
	Removed  []string // present in prev, absent in current
}

// Empty reports whether the diff contains zero changes.
func (diff Diff) Empty() bool {
	return len(diff.Added) == 0 && len(diff.Modified) == 0 && len(diff.Removed) == 0
}

// DiffSnapshots reports the per-file added, modified, and removed paths
// between two snapshots. The returned slices are sorted for deterministic
// downstream processing.
func DiffSnapshots(prev Snapshot, current Snapshot) Diff {
	added := []string{}
	modified := []string{}
	removed := []string{}

	for path, currentHash := range current.Files {
		previousHash, found := prev.Files[path]
		if !found {
			added = append(added, path)
			continue
		}

		if previousHash != currentHash {
			modified = append(modified, path)
		}
	}

	for path := range prev.Files {
		if _, found := current.Files[path]; !found {
			removed = append(removed, path)
		}
	}

	slices.Sort(added)
	slices.Sort(modified)
	slices.Sort(removed)

	return Diff{Added: added, Modified: modified, Removed: removed}
}

// Equal reports whether two snapshots describe the same file set and hashes.
func Equal(left Snapshot, right Snapshot) bool {
	if len(left.Files) != len(right.Files) {
		return false
	}

	keys := make([]string, 0, len(left.Files))
	for path := range left.Files {
		keys = append(keys, path)
	}

	slices.Sort(keys)

	for _, path := range keys {
		if left.Files[path] != right.Files[path] {
			return false
		}
	}

	return true
}

// ContentHash returns the hexadecimal SHA-256 hash that Capture stores for file
// bytes.
func ContentHash(data []byte) string {
	return digestBytes(data)
}

func digestBytes(data []byte) string {
	hashBytes := sha256.Sum256(data)
	return hex.EncodeToString(hashBytes[:])
}

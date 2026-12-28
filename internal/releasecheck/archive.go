package releasecheck

import (
	"archive/tar"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
)

// Match the updater's executable size limit and bound the entire tar stream,
// including documentation and padding.
const (
	maxDaemonBytes  = 512 << 20
	maxArchiveBytes = 1 << 30
)

var (
	errMember = errors.New("expected one regular LMS daemon in the archive")
	errSize   = errors.New("release archive exceeds the extraction limit")
)

func verifyArchive(directory, name, platform string) error {
	archive, err := os.OpenInRoot(directory, name)
	if err != nil {
		slog.Error("open release archive", "err", err)

		return fmt.Errorf("open release archive: %w", err)
	}

	defer func() { _ = archive.Close() }()

	stream, err := gzip.NewReader(archive)
	if err != nil {
		slog.Error("open gzip stream", "err", err)

		return fmt.Errorf("open gzip stream: %w", err)
	}

	defer func() { _ = stream.Close() }()

	limited := &io.LimitedReader{R: stream, N: maxArchiveBytes + 1}
	reader := tar.NewReader(limited)
	found := false

	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			break
		}

		if err != nil {
			slog.Error("read release archive header", "err", err)

			return fmt.Errorf("read release archive header: %w", err)
		}

		if header.Name != daemonName {
			continue
		}

		if found || header.Typeflag != tar.TypeReg {
			return errMember
		}

		if header.Size > maxDaemonBytes {
			return errSize
		}

		if err := verifyMember(reader, header.Size, platform); err != nil {
			return err
		}

		found = true
	}

	if !found {
		return errMember
	}

	// Read through the gzip trailer to verify its checksum.
	if _, err := io.Copy(io.Discard, limited); err != nil {
		slog.Error("read gzip trailer", "err", err)

		return fmt.Errorf("read gzip trailer: %w", err)
	}

	if limited.N == 0 {
		return errSize
	}

	return nil
}

// Go reads build metadata at arbitrary offsets. Use a private temporary
// file and never extract a path supplied by the archive.
func verifyMember(reader io.Reader, size int64, platform string) error {
	tmp, err := os.CreateTemp("", "lms-verify-*")
	if err != nil {
		slog.Error("create temporary daemon file", "err", err)

		return fmt.Errorf("create temporary daemon file: %w", err)
	}

	defer func() { _ = os.Remove(tmp.Name()) }()

	_, copyErr := io.CopyN(tmp, reader, size)
	if err := errors.Join(copyErr, tmp.Close()); err != nil {
		slog.Error("read archived daemon", "err", err)

		return fmt.Errorf("read archived daemon: %w", err)
	}

	return VerifyDaemon(tmp.Name(), platform)
}

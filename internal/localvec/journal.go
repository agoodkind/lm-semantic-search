package localvec

import (
	"cmp"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"goodkind.io/lm-semantic-search/indexmetrics"
	"goodkind.io/lm-semantic-search/internal/vectorindex"
)

const (
	snapshotName  = "snapshot.jsonl"
	journalLimit  = 32
	journalBytes  = 16 << 20
	minimumRows   = 128
	segmentSuffix = ".delta"
	checksumSize  = 4
)

var errJournal = errors.New("invalid local vector journal")

type journal struct {
	count int
	bytes int
}

type mutation = journalEntry[row]

type journalEntry[T row | rowLabel] struct {
	Sequence int      `json:"sequence"`
	Remove   []uint64 `json:"remove"`
	Put      []T      `json:"put"`
}

func (stored *collection) journals() bool {
	return !stored.staging && stored.exists &&
		(stored.journal.count > 0 || len(stored.rows) >= minimumRows)
}

// Older readers must fail instead of serving a snapshot without its changes.
func metadataPathFor(dir string) (string, error) {
	path := filepath.Join(dir, snapshotName)
	_, err := os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		return filepath.Join(dir, metadataFileName), nil
	}

	if err != nil {
		return "", journalError("stat snapshot", err)
	}

	return path, nil
}

func sameRow(left, right row) bool {
	if !slices.Equal(left.Vector, right.Vector) {
		return false
	}

	left.Vector = nil
	right.Vector = nil

	return reflect.DeepEqual(left, right)
}

func changes(before, after []row, sequence int) mutation {
	previous := make(map[uint64]int, len(before))

	for i := range before {
		previous[before[i].Label] = i
	}

	delta := mutation{Sequence: sequence, Remove: nil, Put: nil}

	for _, next := range after {
		i, found := previous[next.Label]
		if !found || !sameRow(before[i], next) {
			delta.Put = append(delta.Put, next)
		}

		delete(previous, next.Label)
	}

	for label := range previous {
		delta.Remove = append(delta.Remove, label)
	}

	return delta
}

func (stored *collection) saveChanges(rows []row, graph *vectorindex.Index) error {
	if stored.journals() && stored.journal.count+1 < journalLimit && len(rows) >= minimumRows &&
		graph == stored.index {
		delta := changes(stored.rows, rows, stored.journal.count+1)
		if len(delta.Put)+len(delta.Remove) == 0 {
			return nil
		}

		payload, err := json.Marshal(delta)
		if err != nil {
			slog.Error("encode vector changes failed", "err", err)

			return fmt.Errorf("encode vector changes: %w", err)
		}

		if stored.journal.bytes+len(payload)+checksumSize < journalBytes {
			return stored.publish(delta.Sequence, payload)
		}
	}

	return stored.compact(rows, graph)
}

func segmentName(sequence int) string {
	return fmt.Sprintf("%06d%s", sequence, segmentSuffix)
}

func (stored *collection) publish(sequence int, payload []byte) error {
	defer indexmetrics.Start("local.journal", "bytes", len(payload)+checksumSize)()
	if sequence == 1 {
		path, err := metadataPathFor(stored.path)
		if err != nil {
			return err
		}

		if err := os.Rename(path, filepath.Join(stored.path, snapshotName)); err != nil {
			return journalError("rename snapshot", err)
		}

		if err := syncDirectory(stored.path); err != nil {
			return err
		}
	}

	path := filepath.Join(stored.path, segmentName(sequence))
	tmp := path + ".tmp"
	defer os.Remove(tmp)
	file, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return journalError("open pending segment", err)
	}

	data := binary.LittleEndian.AppendUint32(payload, crc32.ChecksumIEEE(payload))
	if _, err := file.Write(data); err != nil {
		file.Close()

		return journalError("write pending segment", err)
	}

	if err := file.Sync(); err != nil {
		file.Close()

		return journalError("sync pending segment", err)
	}

	if err := file.Close(); err != nil {
		return journalError("close pending segment", err)
	}

	if err := os.Rename(tmp, path); err != nil {
		return journalError("publish journal segment", err)
	}

	if err := syncDirectory(stored.path); err != nil {
		return err
	}

	slog.Debug("published local vector changes", "sequence", sequence, "bytes", len(data))
	stored.journal.count = sequence
	stored.journal.bytes += len(data)

	return nil
}

func syncDirectory(path string) error {
	dir, err := os.Open(path)
	if err != nil {
		return journalError("open directory", err)
	}
	defer dir.Close()

	if err := dir.Sync(); err != nil {
		return journalError("sync directory", err)
	}

	return nil
}

func (stored *collection) replay() error {
	entries, err := os.ReadDir(stored.path)
	if err != nil {
		return journalError("list journal segments", err)
	}

	stored.journal = journal{count: 0, bytes: 0}
	var live map[uint64]row

	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), segmentSuffix) {
			continue
		}

		if live == nil {
			live = make(map[uint64]row, len(stored.rows))

			for _, r := range stored.rows {
				live[r.Label] = r
			}
		}

		if err := stored.applySegment(entry.Name(), live); err != nil {
			return err
		}
	}

	if live == nil {
		return nil
	}

	rows := make([]row, 0, len(live))

	for _, r := range live {
		rows = append(rows, r)
	}

	slices.SortFunc(rows, func(a, b row) int { return cmp.Compare(a.Label, b.Label) })
	graph, err := stored.updateGraph(rows, stored.dimensions)
	if err != nil {
		return err
	}

	if graph != stored.index {
		stored.index.Close()
	}

	stored.index = graph
	stored.rows = rows

	return nil
}

func readSegment[T row | rowLabel](dir, name string, next int) (journalEntry[T], int, error) {
	var delta journalEntry[T]
	if name != segmentName(next) {
		return delta, 0, errJournal
	}

	data, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		return delta, 0, journalError("read journal segment", err)
	}

	size := len(data) - checksumSize
	if size <= 0 || crc32.ChecksumIEEE(data[:size]) != binary.LittleEndian.Uint32(data[size:]) {
		return delta, 0, errJournal
	}

	if err := json.Unmarshal(data[:size], &delta); err != nil {
		return delta, 0, journalError("decode journal segment", err)
	}

	if delta.Sequence != next {
		return delta, 0, errJournal
	}

	return delta, len(data), nil
}

func (stored *collection) applySegment(name string, live map[uint64]row) error {
	delta, size, err := readSegment[row](stored.path, name, stored.journal.count+1)
	if err != nil {
		return err
	}

	for _, label := range delta.Remove {
		if _, ok := live[label]; !ok {
			return errJournal
		}

		delete(live, label)
	}

	for _, r := range delta.Put {
		if len(r.Vector) != stored.dimensions || r.Label == 0 {
			return errJournal
		}

		live[r.Label] = r
	}

	stored.journal.count = delta.Sequence
	stored.journal.bytes += size

	return nil
}

func journalError(operation string, err error) error {
	slog.Error("local vector journal operation failed", "operation", operation, "err", err)

	return fmt.Errorf("%s: %w", operation, err)
}

package localvec

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"goodkind.io/lm-semantic-search/internal/semantic"
)

// Only an explicit count can require a scan after startup.
func (stored *collection) rowCount() (int32, bool, error) {
	stored.mutex.Lock()
	defer stored.mutex.Unlock()

	observation, err := stored.observeLocked()
	if err != nil || observation.State == semantic.CollectionStateAbsent {
		return 0, false, err
	}

	if observation.RowsKnown {
		return observation.Rows, true, nil
	}

	count, err := countDiskRows(stored.path)
	if err != nil {
		return 0, false, err
	}

	stored.idleRows = &count

	return count, true, nil
}

type rowLabel struct {
	Label uint64 `json:"label"`
}

// Journal updates can replace an existing label. Count labels without
// allocating vectors, text, or a search graph.
func countDiskRows(dir string) (int32, error) {
	path, err := metadataPathFor(dir)
	if err != nil {
		return 0, err
	}

	file, err := os.Open(path)
	if err != nil {
		return 0, journalError("open rows for count", err)
	}
	defer file.Close()

	var labels map[uint64]struct{}
	if filepath.Base(path) == snapshotName {
		labels = make(map[uint64]struct{})
	}

	scanner := bufio.NewScanner(file)
	scanner.Buffer(nil, jsonLineMaxBytes)
	count := 0
	var decodeErr error

	for scanner.Scan() {
		// Only a damaged final line can be an interrupted append.
		if decodeErr != nil {
			return 0, journalError("decode row for count", decodeErr)
		}

		var entry rowLabel
		decodeErr = json.Unmarshal(scanner.Bytes(), &entry)
		if decodeErr == nil {
			count++
			if labels != nil {
				labels[entry.Label] = struct{}{}
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return 0, journalError("scan rows for count", err)
	}

	if labels == nil {
		return safeInt32(count), nil
	}

	if decodeErr != nil {
		return 0, errJournal
	}

	return countJournalRows(dir, labels)
}

func countJournalRows(dir string, labels map[uint64]struct{}) (int32, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, journalError("list segments for count", err)
	}

	next := 1

	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), segmentSuffix) {
			continue
		}

		delta, _, err := readSegment[rowLabel](dir, entry.Name(), next)
		if err != nil {
			return 0, err
		}

		for _, label := range delta.Remove {
			if _, ok := labels[label]; !ok {
				return 0, errJournal
			}

			delete(labels, label)
		}

		for _, put := range delta.Put {
			if put.Label == 0 {
				return 0, errJournal
			}

			labels[put.Label] = struct{}{}
		}

		next++
	}

	return safeInt32(len(labels)), nil
}

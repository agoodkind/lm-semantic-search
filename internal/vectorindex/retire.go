package vectorindex

import "slices"

// Retire removes keys from search results while preserving graph connections.
//
// Empty nodes still guide searches. Retire returns false without changing
// any keys if more than ten percent of nodes would become empty.
// Callers must supply distinct keys and rebuild on false.
//
// Example of two keys sharing a node:
//
//	[12, 45] -> retire 12 -> [45]
func (index *Index) Retire(keys []uint64) bool {
	index.mutex.Lock()
	defer index.mutex.Unlock()
	removed := make(map[uint64]int, len(keys))
	seen := make(map[uint64]bool, len(keys))
	inactive := index.inactive

	for _, key := range keys {
		node, found := index.nodeOfKey[key]
		if !found || seen[key] {
			return false
		}

		seen[key] = true

		removed[node]++
		if removed[node] == len(index.groups[node]) {
			inactive++
		}
	}

	const divisor = 10
	if inactive > len(index.groups)/divisor {
		return false
	}

	for _, key := range keys {
		node := index.nodeOfKey[key]
		delete(index.nodeOfKey, key)
		group := index.groups[node]
		pos := slices.Index(group, key)
		index.groups[node] = slices.Delete(group, pos, pos+1)
	}

	index.inactive = inactive
	index.updated = index.updated || len(keys) > 0

	return true
}

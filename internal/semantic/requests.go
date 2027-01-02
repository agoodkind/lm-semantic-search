package semantic

import "goodkind.io/lm-semantic-search/internal/model"

// A pack needs one provider request if any chunk lacks a reusable vector.
func providerRequests(packs [][]model.StoredChunk, reuse map[string]model.ReuseVector) int {
	if len(reuse) == 0 {
		return len(packs)
	}

	requests := 0

	for _, pack := range packs {
		for _, chunk := range pack {
			if _, found := reuse[contentVectorKey(chunk.Content)]; !found {
				requests++

				break
			}
		}
	}

	return requests
}

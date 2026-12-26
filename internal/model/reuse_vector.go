package model

// ReuseOrigin identifies the lookup that supplied an existing vector.
type ReuseOrigin uint8

const (
	// ReuseOriginOther identifies a destination, sibling, or other lookup.
	ReuseOriginOther ReuseOrigin = iota
	// ReuseOriginCatalog identifies the shared Milvus catalog.
	ReuseOriginCatalog
	// ReuseOriginMainCheckout identifies the main checkout index.
	ReuseOriginMainCheckout
)

// ReuseSources counts chunks served by the shared catalog or main checkout.
type ReuseSources struct {
	Catalog      int32 `json:"catalog"`
	MainCheckout int32 `json:"main_checkout"`
}

// WithChunk counts one reused chunk by its source.
//
// It returns the updated value without changing the receiver. Other sources
// contribute only to the separate total reuse count.
//
// Example result after adding one catalog chunk to empty counts:
//
//	ReuseSources{Catalog: 1, MainCheckout: 0}
func (counts ReuseSources) WithChunk(origin ReuseOrigin) ReuseSources {
	switch origin {
	case ReuseOriginCatalog:
		counts.Catalog++
	case ReuseOriginMainCheckout:
		counts.MainCheckout++
	case ReuseOriginOther:
	}

	return counts
}

// Add sums counts from two separate groups of chunks.
//
// It returns the combined counts without changing either input.
//
// Example:
//
//	total := ReuseSources{Catalog: 2}.Add(ReuseSources{Catalog: 1, MainCheckout: 3})
//	fmt.Println(total.Catalog, total.MainCheckout) // 3 3
func (counts ReuseSources) Add(other ReuseSources) ReuseSources {
	return ReuseSources{
		Catalog:      counts.Catalog + other.Catalog,
		MainCheckout: counts.MainCheckout + other.MainCheckout,
	}
}

// ReuseVector stores a reused vector and whether its source model is known.
type ReuseVector struct {
	Vector []float32
	Origin ReuseOrigin
	// SourceModelKnown is true when the stored source row had a non-empty embedding model.
	// With the zero value, the insert writes no embedding model on the reused row.
	SourceModelKnown bool
}

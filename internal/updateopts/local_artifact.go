//go:build !lmsrelease

package updateopts

// builtAsReleaseArtifact reports whether the release pipeline compiled this
// binary. Local builds omit the lmsrelease tag.
func builtAsReleaseArtifact() bool {
	return false
}

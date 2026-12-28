package autoupdate

import (
	"log/slog"
	"sort"
	"strings"
)

func selectReleases(releases []githubRelease, environment environment) (releaseSelection, error) {
	eligible := make([]githubRelease, 0, len(releases))
	for _, release := range releases {
		if !release.Draft && strings.TrimSpace(release.TagName) != "" {
			eligible = append(eligible, release)
		}
	}

	sort.SliceStable(
		eligible,
		func(i int, j int) bool {
			return eligible[i].PublishedAt.After(eligible[j].PublishedAt)
		},
	)
	if environment.manual {
		if len(eligible) < minManualReleases {
			return releaseSelection{}, errTooFewReleases
		}

		return selectUpdatePair(eligible)
	}

	targetTag := environment.refName
	if environment.refType != "tag" {
		targetTag = ""

		for _, release := range eligible {
			if releaseMatchesCommit(release.TagName, environment.commit) {
				targetTag = release.TagName

				break
			}
		}
	}

	if targetTag == "" {
		return releaseSelection{}, &messageError{
			message: "published release for commit " + environment.commit + " was not found",
		}
	}

	for releaseIndex, release := range eligible {
		if release.TagName != targetTag {
			continue
		}

		if releaseIndex+1 >= len(eligible) {
			return releaseSelection{}, &messageError{
				message: "release " + targetTag + " has no preceding release",
			}
		}

		return selectUpdatePair(eligible[releaseIndex:])
	}

	return releaseSelection{}, &messageError{
		message: "target release " + targetTag + " was not found",
	}
}

// Only the first release after 185 needs an older starting daemon.
// Releases 183 through 185 cannot start their automatic update scheduler.
// Require the exact published sequence and never bypass an unknown failure.
func selectUpdatePair(releases []githubRelease) (releaseSelection, error) {
	target, previous := releases[0], releases[1]
	const broken = "202612280120-185-b5c62ef"
	if previous.TagName != broken {
		return releaseSelection{target: target, previous: previous}, nil
	}

	sequence := [...]string{
		broken,
		"202612260516-184-1e52a84",
		"202612260505-183-7f06c79",
		"202612110625-182-2d8f10f",
	}
	for index, tag := range sequence {
		if index+1 >= len(releases) || releases[index+1].TagName != tag {
			return releaseSelection{}, &messageError{
				message: "expected release " + tag + " in the automatic update recovery sequence",
			}
		}
	}

	source := releases[len(sequence)]
	slog.Info(
		"testing from the last daemon with an update scheduler",
		"source",
		source.TagName,
		"previous",
		previous.TagName,
		"target",
		target.TagName,
	)

	return releaseSelection{target: target, previous: source}, nil
}

func releaseMatchesCommit(tag string, commit string) bool {
	fields := strings.Split(strings.TrimSpace(tag), "-")
	if len(fields) < minTagFields {
		return false
	}

	suffix := fields[len(fields)-1]

	return len(suffix) >= 7 && strings.HasPrefix(commit, suffix)
}

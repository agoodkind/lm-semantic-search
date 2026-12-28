package cli

import (
	"context"
	"strings"

	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/render"
	statusdisplay "goodkind.io/lm-semantic-search/status"
)

func newStatusSource(options cliOptions) statusdisplay.Source {
	return func() (statusdisplay.Snapshot, error) {
		reply, err := fetchStatusResponse(options)
		if err != nil {
			return statusdisplay.Snapshot{}, err
		}

		snapshot := render.StatusSnapshot(reply)
		snapshot.Notices = statusNotices(reply, snapshot)
		if root := reply.GetStateRoot(); root != "" {
			snapshot.History = statusdisplay.History(root, reply.GetReadAt().AsTime(), 0)
		} else {
			snapshot.Details = append(snapshot.Details, historyUnavailable)
			snapshot.Notices = append(snapshot.Notices, historyUnavailable)
		}

		return snapshot, nil
	}
}

// statusNotices returns the lines the daemon printed before the records of its
// display text: the maintenance banner, the dependency-health banner, and the
// correlation header.
func statusNotices(reply *pb.GetStatusResponse, snapshot statusdisplay.Snapshot) []string {
	text := strings.TrimSpace(reply.GetDisplayText())
	records := strings.TrimSpace(statusdisplay.Dump(snapshot))
	prefix := strings.TrimSuffix(strings.TrimSuffix(text, records), "\n")
	if prefix == "" {
		return nil
	}

	return strings.Split(prefix, "\n")
}

// fetchStatusResponse reads one status reply from the daemon.
func fetchStatusResponse(options cliOptions) (*pb.GetStatusResponse, error) {
	reply, err := callDaemon(
		options,
		func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
			*pb.GetStatusResponse,
			error,
		) {
			return client.GetStatus(ctx, &pb.GetStatusRequest{})
		},
	)
	if err != nil {
		return nil, err
	}

	return reply, nil
}

package daemon

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"goodkind.io/gklog/version"
	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/adapterr"
	"goodkind.io/lm-semantic-search/internal/clock"
	"goodkind.io/lm-semantic-search/internal/metrics"
	"goodkind.io/lm-semantic-search/internal/pbconv"
	render "goodkind.io/lm-semantic-search/internal/render"
	statusdisplay "goodkind.io/lm-semantic-search/status"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/timestamppb"
)

// GetStatus reports current work, raw metrics, and the daemon state directory.
//
// Local clients read activity history separately from the state directory.
// Each metric reports the value and unit at the time of the request.
//
// Example metric:
//
//	{"name":"jobs_active","intValue":"2","unit":"jobs"}
func (server *GRPCServer) GetStatus(
	ctx context.Context,
	request *pb.GetStatusRequest,
) (resp *pb.GetStatusResponse, err error) {
	ctx, done := beginRPC(ctx, "GetStatus")
	defer done(&err)
	_ = request

	pid, pidErr := currentProcessID()
	if pidErr != nil {
		return nil, status.Error(
			adapterr.Respond(ctx, adapterr.NewInternal("resolve process id", pidErr)),
		)
	}

	root := server.manager.config.StateRoot
	if root != "" {
		absolute, pathErr := filepath.Abs(root)
		if pathErr != nil {
			return nil, status.Error(
				adapterr.Respond(
					ctx,
					adapterr.NewInternal("resolve daemon state directory", pathErr),
				),
			)
		}

		root = absolute
	}

	now := clock.Now()

	// One snapshot feeds the counters, the activity rows, and the banner, so no
	// two of them can describe different instants. The alternative, reading each
	// through its own accessor, lets a job terminate or a pending slot drain
	// between two reads and go unreported by both.
	daemon := server.manager.StatusSnapshot()
	statusMetrics := buildStatusMetrics(&daemon, metrics.Read(), now)
	activity := buildStatusActivity(&daemon)

	response := &pb.GetStatusResponse{
		ReadAt: timestamppb.New(now),
		Daemon: &pb.DaemonIdentity{
			Version:    version.String(),
			Commit:     version.Commit,
			Pid:        pid,
			SocketPath: server.manager.config.SocketPath,
			StartedAt:  timestamppb.New(daemon.StartedAt),
		},
		Metrics:  statusMetrics,
		Activity: activity,
		ActivitySource: &pb.ActivitySourceStatus{
			InputAvailable:   daemon.Scheduler.Activity.InputAvailable,
			ThermalAvailable: daemon.Scheduler.Activity.ThermalAvailable,
			ThermalUnsafe:    daemon.Scheduler.Activity.ThermalUnsafe,
			InputReason:      pbconv.SchedulingReasonToProto(daemon.Scheduler.Activity.InputReason),
			ThermalReason: pbconv.SchedulingReasonToProto(
				daemon.Scheduler.Activity.ThermalReason,
			),
		},
		Maintenance: toMaintenanceStatus(daemon.Maintenance),
		StateRoot:   &root,
		DisplayText: "",
	}
	response.DisplayText = server.envelopeText(
		daemon.Health,
		statusdisplay.Dump(render.StatusSnapshot(response)),
	)

	return response, nil
}

// currentProcessID narrows the process id to the width the wire carries,
// refusing a value that does not fit rather than truncating it silently.
func currentProcessID() (int32, error) {
	pid := os.Getpid()
	if pid < 0 || pid > math.MaxInt32 {
		return 0, fmt.Errorf("process id %d does not fit in int32", pid)
	}

	return int32(pid), nil
}

package onnx

// #include <mach/mach.h>
import "C"

import (
	"log/slog"
	"time"
	"unsafe"

	"goodkind.io/lm-semantic-search/internal/clock"
)

func hostIdleSampler() idleSampler {
	var last time.Time
	var previous C.host_cpu_load_info_data_t

	return func() (float64, bool) {
		now := clock.Now()
		if now.Sub(last) < time.Second {
			return 0, false
		}

		var load C.host_cpu_load_info_data_t
		count := C.mach_msg_type_number_t(C.HOST_CPU_LOAD_INFO_COUNT)
		host := C.mach_host_self()
		info := C.host_info_t(unsafe.Pointer(&load))
		status := C.host_statistics(host, C.HOST_CPU_LOAD_INFO, info, &count)
		C.mach_port_deallocate(C.mach_task_self_, host)
		first := last.IsZero()
		last = now
		if status != C.KERN_SUCCESS {
			slog.Warn("read CPU load failed", "status", int(status))

			return 0, false
		}

		var total uint64

		for index, ticks := range load.cpu_ticks {
			total += uint64(ticks - previous.cpu_ticks[index])
		}

		idle := load.cpu_ticks[C.CPU_STATE_IDLE] - previous.cpu_ticks[C.CPU_STATE_IDLE]
		previous = load
		if first || total == 0 {
			return 0, false
		}

		return float64(idle) / float64(total), true
	}
}

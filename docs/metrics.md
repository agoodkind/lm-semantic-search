# Read daemon metrics

## Inspect current work and individual records

Run `lm-semantic-search status` to monitor counters and activity. Left and
Right reveal long names and text. Numeric values stay visible. Home restores
the first column. Use Page Up and Page Down to scroll through records.

The daemon retains each job transition and diagnostic for seven days across
restarts. The screen reads older pages as it scrolls. Repeated events
appear individually. For example, `job_progress` can appear several times
before `job_completed`. A counter increment alone cannot identify a job.

Run `lm-semantic-search status --once` to print full metric names and values
followed by individual JSON records. The command `lm-semantic-search --json status`
prints an object with current work in `activity` and retained records in
`events`. Use `--since 1h` to limit the historical report and events to one hour.

## Inspect a time range

`lm-semantic-search status --since 1h` reports the daemon's work during the
last hour. It reads the daemon's status reply, structured logs, and job journal.
It does not read index content or external application data.

Use `lm-semantic-search --json status --since 1h` when another program needs
the report. JSON keeps unavailable values as `null`. Human output renders them
as `n/a`.

## Read values

Counters show the daemon's current value, the window delta, and rate per
second. Gauges show the current, minimum, mean, and maximum sampled value.
Gauges without retained samples keep their historical summaries unavailable.
Durations show total time, calls, mean, p50, p95, and maximum. A percentile is
unavailable when the retained records do not contain individual observations.

Aggregate embedding latency appears separately from the time breakdown.
The time breakdown ranks exclusive stage time. A parent stage excludes direct
child stage durations, so nested spans do not count the same time twice.
Unattributed time is measured completed-job duration minus instrumented stage
time. It identifies work that the retained stages do not explain.

## Check coverage

Coverage is complete only when retained samples bracket the requested window
without a detected restart or malformed record. A daemon restart resets process
counters. Retention can remove the sample before a requested window. A malformed
log or journal record also makes coverage incomplete. Warnings explain each
known gap.

The report uses existing log retention and job-journal compaction. Older work
becomes unavailable when those retained files no longer contain it.

Compressed rotated JSONL files are read with the same record rules as active
JSONL files.

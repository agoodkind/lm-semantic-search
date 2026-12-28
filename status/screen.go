package status

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

const (
	// defaultTermWidth is the width used before the terminal reports its size.
	defaultTermWidth = 120
)

var (
	faintStyle  = lipgloss.NewStyle().Foreground(lipgloss.Color("245"))
	headerStyle = lipgloss.NewStyle().Foreground(lipgloss.Color("250")).Bold(true)
)

// statusModel is the bubbletea state for the live screen. It stores the integer
// values of the previous read for the change column and the time of the last
// successful read.
type statusModel struct {
	source   Source
	interval time.Duration
	now      func() time.Time
	snapshot Snapshot
	previous map[string]int64
	// comparable records that the next read may be subtracted from the current
	// one. It is false after a resume, because the gap the operator chose is not
	// the interval the header names.
	comparable bool
	readAt     time.Time
	refreshErr error
	paused     bool
	refreshing bool
	width      int
	height     int
	offset     int
	horizontal int
	history    eventPages
	quitting   bool
}

type statusRefreshedMsg struct {
	snapshot Snapshot
	err      error
}

type statusTickMsg struct{}

func newStatusModel(
	source Source,
	interval time.Duration,
	now func() time.Time,
	first Snapshot,
) statusModel {
	return statusModel{
		source:     source,
		interval:   interval,
		now:        now,
		snapshot:   first,
		previous:   nil,
		comparable: true,
		readAt:     now(),
		refreshErr: nil,
		paused:     false,
		refreshing: false,
		width:      0,
		height:     0,
		offset:     0,
		horizontal: 0,
		history: eventPages{
			source:  nil,
			cursors: nil,
			rows:    nil,
			next:    "",
			loading: false,
			err:     nil,
		},
		quitting: false,
	}
}

func (m statusModel) Init() tea.Cmd {
	return statusTick(m.interval)
}

func (m statusModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch typed := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = typed.Width
		m.height = typed.Height
		clampScreen(&m)

		cmd := maybeLoad(&m)

		return m, cmd
	case eventsMsg:
		acceptEvents(&m, typed)

		return m, nil
	case tea.KeyPressMsg:
		return m.handleKey(typed)
	case statusRefreshedMsg:
		m = m.applyRefresh(typed)
		cmd := maybeLoad(&m)

		return m, cmd
	case statusTickMsg:
		cmds := []tea.Cmd{statusTick(m.interval)}
		if !m.paused && !m.refreshing {
			m.refreshing = true
			cmds = append(cmds, statusRefreshCmd(m.source))
		}

		return m, tea.Batch(cmds...)
	}

	return m, nil
}

func (m statusModel) View() tea.View {
	view := tea.NewView(m.renderContent())
	view.AltScreen = true

	return view
}

func (m statusModel) handleKey(msg tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	switch {
	case keyMatches(msg, "ctrl+c", "q", "esc"):
		m.quitting = true

		return m, tea.Quit
	case keyMatches(msg, "p"):
		m.paused = !m.paused
		// Resuming drops the baseline, because the next read would otherwise
		// report a change spanning the whole pause while the header still names
		// the poll interval.
		if !m.paused {
			m.comparable = false
		}

		return m, nil
	case keyMatches(msg, "r"):
		if m.refreshing {
			return m, nil
		}

		m.refreshing = true

		return m, statusRefreshCmd(m.source)
	default:
		return m.navigate(msg)
	}
}

func (m statusModel) navigate(msg tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	frame := m.layout()
	switch {
	case keyMatches(msg, "left"):
		m.horizontal = max(0, m.horizontal-1)
	case keyMatches(msg, "right"):
		m.horizontal = min(frame.limit, m.horizontal+1)
	case keyMatches(msg, "home"):
		m.horizontal = 0
	case keyMatches(msg, "end"):
		if m.history.loading {
			return m, nil
		}

		m.offset = min(frame.activityStart, frame.maxOffset())
		if m.snapshot.History != nil {
			m.history.source = m.snapshot.History
			m.history.cursors = nil
			cmd := requestEvents(&m, "", jumpToActivity)

			return m, cmd
		}
	case keyMatches(msg, "pgdown"):
		m.offset += frame.visible
	case keyMatches(msg, "pgup"):
		m.offset -= frame.visible
	case keyMatches(msg, "down", "j"):
		m.offset++
	case keyMatches(msg, "up", "k"):
		m.offset--
	default:
		return m, nil
	}

	cmd := scrollHistory(&m, frame, keyMatches(msg, "up", "k", "pgup"))

	return m, cmd
}

func clampScreen(m *statusModel) {
	frame := m.layout()
	m.offset = min(m.offset, frame.maxOffset())
	m.horizontal = min(m.horizontal, frame.limit)
}

// applyRefresh installs a fresh snapshot and stores the prior integer values
// for the change column. A failed refresh does not replace the previous
// snapshot or the previous read time.
//
// It drops the baseline when the two reads did not observe one continuous run
// of one process. A restarted process starts its counters at zero, and a
// resumed pause spans more than one poll interval.
func (m statusModel) applyRefresh(msg statusRefreshedMsg) statusModel {
	m.refreshing = false
	if msg.err != nil {
		m.refreshErr = msg.err

		return m
	}

	m.refreshErr = nil
	if sameRun(m.snapshot, msg.snapshot) && m.comparable {
		m.previous = integerValuesByName(m.snapshot)
	} else {
		m.previous = nil
	}

	m.comparable = true
	old := m.layout()
	m.snapshot = msg.snapshot
	m.readAt = m.now()
	followRefresh(&m, old)
	clampScreen(&m)

	return m
}

// sameRun reports whether two snapshots came from one continuous run of one
// process. A different or missing RunID means the counters may have restarted
// from zero, and a difference between the two is not a change anyone observed.
func sameRun(previous Snapshot, current Snapshot) bool {
	if previous.RunID == "" || current.RunID == "" {
		return false
	}

	return previous.RunID == current.RunID
}

func (m statusModel) renderContent() string {
	if m.quitting {
		return ""
	}

	frame := m.layout()
	start := min(m.offset, frame.maxOffset())
	end := min(start+frame.visible, len(frame.body))
	lines := frame.header
	lines = append(lines, frame.body[start:end]...)
	if frame.footer != "" {
		if frame.progress {
			lines = append(
				lines,
				faintStyle.Render(fmt.Sprintf("%d-%d / %d", start+1, end, len(frame.body))),
			)
		}

		lines = append(lines, faintStyle.Render(frame.footer))
	}

	return strings.Join(lines, "\n")
}

type screenLayout struct {
	header        []string
	body          []string
	visible       int
	footer        string
	progress      bool
	limit         int
	eventStart    int
	activityStart int
}

func (frame screenLayout) maxOffset() int {
	return max(0, len(frame.body)-frame.visible)
}

func (m statusModel) maxOffset() int {
	return m.layout().maxOffset()
}

// Keep the header visible unless the terminal needs every row for data.
func (m statusModel) layout() screenLayout {
	width := m.width
	if width <= 0 {
		width = defaultTermWidth
	}

	view := columns{offset: m.horizontal, limit: 0}
	header := strings.Split(m.headerBlock(width, &view), "\n")
	body := view.counters(m.snapshot, m.previous, width)
	body = append(body, "")
	activityStart := len(body)
	body = append(body, m.activityBlock(width, &view)...)
	eventStart := len(body)

	for _, record := range m.history.rows {
		body = append(body, view.cell(record, width))
	}

	if m.history.err != nil {
		body = append(
			body,
			view.cell("history.error "+stringValueText(m.history.err.Error()), width),
		)
	}

	footer := m.keyLine(width)
	visible := len(body)
	if m.height > 0 {
		visible = m.height
		if visible == 1 {
			footer = ""
		}

		if footer != "" {
			visible--
		}

		if len(header) >= visible {
			activityStart += len(header)
			eventStart += len(header)
			body = append(header, body...)
			header = nil
		}

		visible -= len(header)
	}

	progress := visible > 1 && len(body) > visible &&
		width >= len(fmt.Sprintf("%[1]d-%[1]d / %[1]d", len(body)))
	if progress {
		visible--
	}

	return screenLayout{
		header:        header,
		limit:         view.limit,
		eventStart:    eventStart,
		activityStart: activityStart,
		body:          body,
		visible:       visible,
		footer:        footer,
		progress:      progress,
	}
}

// headerBlock shows the title and details of the snapshot and the time of the
// last successful read. A failed refresh shows that time with the failure
// reason.
func (m statusModel) headerBlock(width int, view *columns) string {
	stamp := inLocalZone(m.readAt).Format("15:04:05")
	last := fmt.Sprintf("read_at=%s  interval=%s", stamp, m.interval)
	if m.paused {
		last = fmt.Sprintf("paused_at=%s  interval=%s", stamp, m.interval)
	}

	if m.refreshErr != nil {
		last += fmt.Sprintf(`  refresh_error=%q`, m.refreshErr.Error())
	}

	const titleAndTime = 2
	lines := make([]string, 0, len(m.snapshot.Details)+titleAndTime)

	lines = append(lines, headerStyle.Render(view.cell(m.snapshot.Title, width)))
	for _, detail := range m.snapshot.Details {
		lines = append(lines, faintStyle.Render(view.cell(detail, width)))
	}

	lines = append(lines, faintStyle.Render(view.cell(last, width)))

	return strings.Join(lines, "\n")
}

func (m statusModel) keyLine(width int) string {
	pause := "pause"
	if m.paused {
		pause = "resume"
	}

	keys := "arrows scroll  Home left  PgUp/PgDn  End activity  p " + pause + "  r refresh  q quit"
	if len(keys) > width {
		keys = "arrows scroll  p " + pause + "  r refresh  q quit"
	}

	if m.refreshing || m.history.loading {
		keys = "reading  " + keys
	}

	return ansi.Truncate(keys, width, "")
}

// statusValueText renders a value for the screen: digits grouped, and a
// timestamp in the zone of the host. The dump prints UTC.
func statusValueText(value Value) string {
	text := valueText(value)
	if value.kind == kindInteger {
		return groupDigits(text)
	}

	return displayTimeText(text)
}

// displayTimeText converts an RFC3339 timestamp into the host's zone with its
// offset, and returns anything else unchanged. A counter, a phase name, and a
// path never parse as RFC3339, and the function returns each of them as given.
func displayTimeText(text string) string {
	parsed, err := time.Parse(time.RFC3339Nano, text)
	if err != nil {
		return text
	}

	return inLocalZone(parsed).Format("2006-01-02T15:04:05-07:00")
}

// inLocalZone returns value in the zone of the host, or unchanged when that
// zone cannot be loaded. It loads the zone by name, because the gosmopolitan
// analyzer rejects the process-wide local zone.
func inLocalZone(value time.Time) time.Time {
	location, err := time.LoadLocation("Local")
	if err != nil {
		return value
	}

	return value.In(location)
}

// statusDeltaText reports the change since the previous read for an integer
// value. A value with no previous read, a field marked NoDelta, and any
// non-integer value report an empty string rather than a change of zero.
func statusDeltaText(field Field, previous map[string]int64) string {
	if field.NoDelta {
		return ""
	}

	if field.Value.kind != kindInteger || previous == nil {
		return ""
	}

	prior, seen := previous[field.Name]
	if !seen {
		return ""
	}

	return deltaText(field.Value.integer-prior, true)
}

func (m statusModel) activityBlock(width int, view *columns) []string {
	rows := m.snapshot.Activity
	lines := []string{
		headerStyle.Render(view.cell(fmt.Sprintf("activity  rows=%d", len(rows)), width)),
	}
	if len(rows) == 0 && m.snapshot.History == nil {
		lines = append(lines, faintStyle.Render(view.cell("  none running, none queued", width)))
	}

	for index, row := range rows {
		lines = append(lines, view.activityRow(index, row, width)...)
	}

	return lines
}

func (view *columns) activityRow(index int, row []Field, width int) []string {
	current := fmt.Sprintf("  [%d]", index)
	if len(row) == 0 {
		current += " (no fields reported)"
	}

	var lines []string

	for i, field := range row {
		pair := field.Name + "=" + statusValueText(field.Value)
		switch {
		case i == 0:
			current += " " + pair
		case ansi.StringWidth(current)+ansi.StringWidth(pair)+columnGap <= width:
			current += "  " + pair
		default:
			lines = append(lines, view.cell(current, width))
			current = "     " + pair
		}
	}

	lines = append(lines, view.cell(current, width))
	for i := 1; i < len(lines); i++ {
		lines[i] = faintStyle.Render(lines[i])
	}

	return lines
}

// integerValuesByName indexes a snapshot's integer values for the next render
// to subtract. Only integers have a delta; a rate, a timestamp, and a string
// have no meaningful difference between two reads.
func integerValuesByName(snapshot Snapshot) map[string]int64 {
	values := make(map[string]int64, len(snapshot.Counters))
	for _, counter := range snapshot.Counters {
		if counter.Value.kind == kindInteger {
			values[counter.Name] = counter.Value.integer
		}
	}

	return values
}

// groupDigits inserts a comma every three digits from the right and preserves a
// leading sign. The dump prints raw digits.
func groupDigits(digits string) string {
	sign := ""
	if strings.HasPrefix(digits, "-") {
		sign = "-"
		digits = digits[1:]
	}

	if len(digits) <= 3 {
		return sign + digits
	}

	parts := make([]string, 0, (len(digits)+2)/3)
	for len(digits) > 3 {
		parts = append([]string{digits[len(digits)-3:]}, parts...)
		digits = digits[:len(digits)-3]
	}

	parts = append([]string{digits}, parts...)

	return sign + strings.Join(parts, ",")
}

// deltaText renders the change since the previous read. It always has a sign,
// and direction never has to be inferred. It is empty when there is no previous
// read to compare against.
func deltaText(delta int64, hasPrevious bool) string {
	if !hasPrevious {
		return ""
	}

	if delta < 0 {
		return groupDigits(strconv.FormatInt(delta, 10))
	}

	return "+" + groupDigits(strconv.FormatInt(delta, 10))
}

func statusTick(interval time.Duration) tea.Cmd {
	return tea.Tick(
		interval,
		func(time.Time) tea.Msg {
			return statusTickMsg{}
		},
	)
}

func statusRefreshCmd(source Source) tea.Cmd {
	return func() tea.Msg {
		snapshot, err := source()
		return statusRefreshedMsg{snapshot: snapshot, err: err}
	}
}

// keyMatches reports whether the pressed key equals any of the given names.
func keyMatches(msg tea.KeyPressMsg, keys ...string) bool {
	return slices.Contains(keys, msg.String())
}

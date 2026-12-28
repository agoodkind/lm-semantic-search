package status

import (
	"strings"

	"github.com/charmbracelet/x/ansi"
)

const (
	columnGap  = 2
	scrollStep = 8
	minLabel   = 8
	halves     = 2
	clipped    = "..."
)

// Each overflowing cell scrolls independently to its own last column.
// Short cells stay put even if another row needs more horizontal space.
type columns struct {
	offset int
	limit  int
}

func (view *columns) cell(value string, width int) string {
	size := ansi.StringWidth(value)
	if size <= width {
		return value
	}

	if width <= 0 {
		return ""
	}

	stride := min(scrollStep, max(1, width-len(clipped)-1))
	view.limit = max(view.limit, (size-width+stride-1)/stride)
	start := min(size-width, view.offset*stride)
	if start == 0 && width > len(clipped) {
		return ansi.Truncate(value, width, clipped)
	}

	if start == size-width {
		return ansi.TruncateLeft(value, start, "")
	}

	return ansi.Truncate(ansi.Cut(value, start, start+width), width, "")
}

func spaces(n int) string {
	return strings.Repeat(" ", max(0, n))
}

type counterColumns struct {
	valueEnd   int
	deltaWidth int
	width      int
}

// The unit and delta columns start after the right edge of numeric values.
// Long text never contributes to column widths.
func measureCounters(fields []Field, previous map[string]int64, width int) counterColumns {
	var unitWidth, deltaWidth int

	for _, field := range fields {
		unitWidth = max(unitWidth, ansi.StringWidth(field.Unit))
		deltaWidth = max(deltaWidth, ansi.StringWidth(statusDeltaText(field, previous)))
	}

	spare := width
	if unitWidth > 0 {
		spare -= unitWidth + columnGap
	}

	if deltaWidth > 0 {
		spare -= deltaWidth + columnGap
	}

	return counterColumns{valueEnd: max(spare, width/halves), deltaWidth: deltaWidth, width: width}
}

func (view *columns) counterLine(
	field Field,
	previous map[string]int64,
	layout counterColumns,
) string {
	delta := statusDeltaText(field, previous)
	value := statusValueText(field.Value)
	if field.Value.kind == kindText {
		return faintStyle.Render(view.textLine(field.Name, value, layout.width))
	}

	unit := field.Unit
	if unit != "" {
		unit = "  " + unit
	}

	end := layout.valueEnd
	if delta != "" {
		end = min(end, layout.width-ansi.StringWidth(unit)-columnGap-layout.deltaWidth)
	}

	nameWidth := end - ansi.StringWidth(value) - columnGap
	var line string
	if nameWidth < minLabel || end+ansi.StringWidth(unit) > layout.width {
		line = view.textLine(
			field.Name,
			strings.TrimRight(value+unit+"  "+delta, " "),
			layout.width,
		)
	} else {
		name := view.cell(field.Name, nameWidth)
		line = name + spaces(nameWidth-ansi.StringWidth(name)+columnGap) + value + unit
		if delta != "" {
			line += spaces(layout.width-ansi.StringWidth(line)-len(delta)) + delta
		}
	}

	if delta == "" || delta == "+0" {
		return faintStyle.Render(line)
	}

	return line
}

func (view *columns) textLine(name, value string, width int) string {
	if width < 2*minLabel+columnGap {
		return view.cell(name+"  "+value, width)
	}

	valueWidth := min(
		ansi.StringWidth(value),
		max(width/halves, width-ansi.StringWidth(name)-columnGap),
	)
	visibleName := view.cell(name, width-valueWidth-columnGap)
	visibleValue := view.cell(value, valueWidth)

	return visibleName + spaces(width-valueWidth-ansi.StringWidth(visibleName)) + visibleValue
}

func (view *columns) counters(snapshot Snapshot, previous map[string]int64, width int) []string {
	lines := make([]string, 0, len(snapshot.Counters))

	fields := snapshot.Counters
	for len(fields) > 0 {
		end := 1
		for end < len(fields) && fields[end].Group == fields[0].Group {
			end++
		}

		if len(lines) > 0 {
			lines = append(lines, "")
		}

		layout := measureCounters(fields[:end], previous, width)
		for _, counter := range fields[:end] {
			lines = append(lines, view.counterLine(counter, previous, layout))
		}

		fields = fields[end:]
	}

	return lines
}

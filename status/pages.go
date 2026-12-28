package status

import tea "charm.land/bubbletea/v2"

const jumpToActivity = 2

// Keep one page of records and a cursor for each visited page.
// A refresh updates counters without replacing the page under the reader.
type eventPages struct {
	source  PageSource
	cursors []string
	rows    []string
	next    string
	loading bool
	err     error
}

type eventsMsg struct {
	rows      []string
	next      string
	err       error
	direction int
	cursor    string
}

func requestEvents(model *statusModel, cursor string, direction int) tea.Cmd {
	if model.history.loading || model.history.source == nil {
		return nil
	}

	model.history.loading = true
	source := model.history.source

	return func() tea.Msg {
		rows, next, err := source(cursor)

		return eventsMsg{rows: rows, next: next, err: err, direction: direction, cursor: cursor}
	}
}

func maybeLoad(model *statusModel) tea.Cmd {
	if model.snapshot.History == nil || model.history.loading || len(model.history.cursors) > 0 {
		return nil
	}

	frame := model.layout()
	if model.offset+frame.visible < frame.eventStart {
		return nil
	}

	model.history.source = model.snapshot.History

	return requestEvents(model, "", 0)
}

func scrollHistory(model *statusModel, frame screenLayout, up bool) tea.Cmd {
	pastEnd := model.offset > frame.maxOffset()
	beforePage := model.offset < frame.eventStart
	model.offset = max(0, min(model.offset, frame.maxOffset()))
	pages := len(model.history.cursors)
	if up && pages > 1 && beforePage {
		model.offset = min(frame.eventStart, frame.maxOffset())

		return requestEvents(model, model.history.cursors[pages-2], -1)
	}

	if pastEnd && model.history.next != "" {
		return requestEvents(model, model.history.next, 1)
	}

	return maybeLoad(model)
}

func acceptEvents(model *statusModel, msg eventsMsg) {
	model.history.loading = false
	model.history.err = msg.err
	if msg.err != nil {
		clampScreen(model)

		return
	}

	if msg.direction < 0 {
		model.history.cursors = model.history.cursors[:len(model.history.cursors)-1]
	} else {
		model.history.cursors = append(model.history.cursors, msg.cursor)
	}

	model.history.rows = msg.rows
	model.history.next = msg.next
	frame := model.layout()
	switch {
	case msg.direction == jumpToActivity:
		model.offset = frame.activityStart
	case msg.direction < 0:
		model.offset = frame.maxOffset()
	case msg.direction > 0:
		model.offset = frame.eventStart
	}

	clampScreen(model)
}

func followRefresh(model *statusModel, old screenLayout) {
	if model.history.loading {
		return
	}

	readingAcross := model.offset+old.visible > old.eventStart && model.horizontal > 0
	if len(model.history.cursors) > 1 || readingAcross || model.offset >= old.eventStart {
		model.offset = max(0, model.offset+model.layout().eventStart-old.eventStart)

		return
	}

	model.history.cursors = nil
	model.history.next = ""
	if model.offset+old.visible < old.eventStart {
		model.history.rows = nil
	}

	model.history.err = nil
}

package cbm

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
)

var (
	errMissingDecisions = errors.New("missing architecture decisions in graph response")
	errDecisions        = errors.New("access graph decisions")
)

// PreserveDecisions copies architecture decisions that changed during a build.
//
// Callers must exclude readers and writers until publication completes.
//
//	{"project":"repo","mode":"update","content":"Use SQLite for graphs."}
func PreserveDecisions(project, live, staged string) error {
	source, err := Open(project, live)
	if err != nil {
		return err
	}

	defer source.Close()
	content, err := source.decisions()
	if err != nil {
		return err
	}

	candidate, err := Open(project, staged)
	if err != nil {
		return err
	}

	defer candidate.Close()
	current, err := candidate.decisions()
	if err != nil {
		return err
	}

	if current == content {
		return nil
	}

	_, err = candidate.callDecisions(map[string]string{"mode": "update", "content": content})

	return err
}

func (engine *Engine) decisions() (string, error) {
	response, err := engine.callDecisions(map[string]string{"mode": "get"})
	if err != nil {
		return "", err
	}

	var body struct {
		Content *string `json:"content"`
	}

	if err = json.Unmarshal([]byte(response), &body); err != nil {
		slog.Error("decode graph decisions", "err", err)

		return "", fmt.Errorf("decode graph decisions: %w", err)
	}

	if body.Content == nil {
		return "", errMissingDecisions
	}

	return *body.Content, nil
}

func (engine *Engine) callDecisions(arguments map[string]string) (string, error) {
	arguments["project"] = engine.project
	args, err := json.Marshal(arguments)
	if err != nil {
		slog.Error("encode architecture decision request", "err", err)

		return "", fmt.Errorf("encode architecture decision request: %w", err)
	}

	raw, err := engine.Tool("manage_adr", string(args))
	if err != nil {
		return "", err
	}

	var result mcpEnvelope
	if err = json.Unmarshal([]byte(raw), &result); err != nil {
		return "", fmt.Errorf("decode architecture decisions: %w", err)
	}

	if result.IsError {
		return "", fmt.Errorf("%w: %s", errDecisions, envelopeText(result))
	}

	return envelopeText(result), nil
}

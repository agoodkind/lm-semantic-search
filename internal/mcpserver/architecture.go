package mcpserver

import (
	"context"

	"github.com/mark3labs/mcp-go/v2/mcp"
	"github.com/mark3labs/mcp-go/v2/server"
	pb "goodkind.io/lm-semantic-search/gen/go/lmsemanticsearch/v1"
	"goodkind.io/lm-semantic-search/internal/response"
	"google.golang.org/protobuf/proto"
)

func registerGetArchitectureTool(
	mcpServer *server.MCPServer,
	socketPath string,
	outputMode response.Mode,
) {
	mcpServer.AddTool(
		mcp.NewTool(
			"get_architecture",
			mcp.WithDescription(
				"Return a structural overview of the indexed codebase (languages, entry points, hotspots, clusters)",
			),
			mcp.WithString(
				"absolutePath",
				mcp.Required(),
				mcp.Description("absolute path to the codebase directory"),
			),
			mcp.WithString("path", mcp.Description("directory prefix to scope the summary")),
		),
		wrapTool(
			"get_architecture",
			func(ctx context.Context, req mcp.CallToolRequest) (*mcp.CallToolResult, error) {
				absolutePath, errResult, ok := requireNonEmptyArg(req, "absolutePath")
				if !ok {
					return errResult, nil
				}

				argsJSON, err := MarshalGetArchitectureArguments(req.GetString("path", ""))
				if err != nil {
					return nil, err
				}

				return callDaemonTool(
					ctx,
					socketPath,
					outputMode,
					func(ctx context.Context, client pb.SemanticSearchDaemonServiceClient) (
						proto.Message,
						error,
					) {
						return client.GraphTool(
							ctx,
							&pb.GraphToolRequest{
								Path:     absolutePath,
								Client:   mcpClientInfo(),
								ToolName: "get_architecture",
								ArgsJson: argsJSON,
							},
						)
					},
				)
			},
		),
	)
}

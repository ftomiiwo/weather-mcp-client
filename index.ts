import { Anthropic } from "@anthropic-ai/sdk";
import {
    ContentBlockParam,
    MessageParam,
    Tool,
    ToolResultBlockParam,
    ToolUseBlock,
} from "@anthropic-ai/sdk/resources/messages/messages.mjs";
import { Client } from "@modelcontextprotocol/client";
import { StdioClientTransport } from "@modelcontextprotocol/client/stdio";
import * as readline from "readline/promises";
import dotenv from "dotenv";
import { Server } from "http";
import { Models } from "@anthropic-ai/sdk/resources";

dotenv.config();

const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
if (!ANTHROPIC_API_KEY) {
    throw new Error("ANTHROPIC_API_KEY is not set");
}

const MODEL = "claude-haiku-5-5"
const MAX_TOKENS = 10000;
const MAX_TOOL_TURNS = 10;

class MCPClient {
    private mcp: Client;
    private anthropic: Anthropic;
    private transport: StdioClientTransport | null = null;
    private tools: Tool[] = [];

    constructor() {
        this.anthropic = new Anthropic({
            apiKey: ANTHROPIC_API_KEY,
        });
        // 'auto' probes server/discover, falling back to the 2025-11-25 handshake.
        // The SDK's default is 'legacy'.
        this.mcp = new Client(
            { name: "mcp-client-cli", version: "1.0.0" },
            { versionNegotiation: { mode: "auto" } },
        );
    }
    // methods will go here
    async connectToServer(serverScriptPath: string) {
        try {
            const isJs = serverScriptPath.endsWith(".js");
            const isPy = serverScriptPath.endsWith(".py");
            if (!isJs && !isPy) {
                throw new Error("Server script must be a .js or .py file");
            }
            const command = isPy
                ? process.platform === "win32"
                    ? "python"
                    : "python3"
                : process.execPath;

            this.transport = new StdioClientTransport({
                command,
                args: [serverScriptPath],
            });
            await this.mcp.connect(this.transport);
            console.log("Transport connected");
            const toolsResult = await this.mcp.listTools();
            console.log("Tools result: ", toolsResult);
            this.tools = toolsResult.tools.map((tool) => {
                return {
                    name: tool.name,
                    description: tool.description,
                    input_schema: tool.inputSchema,
                };
            });
            console.log(
                "Connected to server with tools:",
                this.tools.map(({ name }) => name)
            );
        } catch (e) {
            console.log("Failed to connect to MCP server: ", e);
            throw e;
        }
    }

    async processQuery(query: string) {
        const messages: MessageParam[] = [
            {
                role: "user",
                content: query,
            },
        ];

        let response = await this.anthropic.messages.create({
            model: MODEL,
            max_tokens: MAX_TOKENS,
            messages,
            tools: this.tools,
        });

        const finalText: string[] = [];

        for (let turn = 0; turn < MAX_TOOL_TURNS; turn++) {
            const toolUses: ToolUseBlock[] = [];

            for (const block of response.content) {
                if (block.type === "text") {
                    finalText.push(block.text);
                } else if (block.type === "tool_use") {
                    toolUses.push(block);
                }
            }

            if (toolUses.length === 0) {
                return finalText.join("\n");
            }

            const toolResults: ToolResultBlockParam[] = [];
            for (const toolUse of toolUses) {
                const toolArgs = toolUse.input as { [x: string]: unknown } | undefined;
                finalText.push(
                    `[Calling tool ${toolUse.name} with args ${JSON.stringify(toolArgs)}]`
                );

                const result = await this.mcp.callTool({
                    name: toolUse.name,
                    arguments: toolArgs,
                });

                toolResults.push({
                    type: "tool_result",
                    tool_use_id: toolUse.id,
                    content: result.content
                        .filter((block) => block.type === "text")
                        .map((block) => block.text)
                        .join("\n"),
                    is_error: result.isError === true,
                });
            }

            messages.push({
                role: "assistant",
                content: response.content as unknown as ContentBlockParam[],
            });
            messages.push({ role: "user", content: toolResults });

            response = await this.anthropic.messages.create({
                model: MODEL,
                max_tokens: MAX_TOKENS,
                messages,
                tools: this.tools,
            });
        }

        // The turn cap was hit. Keep the last response's text. If it asked for 
        // more tools, say they were not run

        let wantsTools = false;
        for (const block of response.content) {
            if (block.type === "text") {
                finalText.push(block.text)
            } else if (block.type === "tool_use") {
                wantsTools = true;
            }
        }
        if (wantsTools) {
            finalText.push(`[Stopped after ${MAX_TOOL_TURNS} tool-use turns]`);
        }
        return finalText.join("\n");
    }

    async chatLoop() {
        const rl = readline.createInterface({
            input: process.stdin,
            output: process.stdout,
        });

        // rl.question() doesn't reject on stdin EOF on its own. Wire its close
        // event to an AbortSignal so EOF (Ctrl-D) and SIGINT both unblock it. 

        const ac = new AbortController();
        const onClose = () => ac.abort();
        rl.on("close", onClose);
        const onSigint = () => rl.close();
        process.once("SIGINT", onSigint);

        try {
            console.log("\nMCP Client Started!");
            console.log("Type your queries or 'quit' to exit.");

            while (true) {
                let message: string;
                try {
                    message = await rl.question("\nQuery: ", { signal: ac.signal });
                } catch (error) {
                    break;
                }

                if (message.toLocaleLowerCase() === "quit") {
                    break;
                }
                const response = await this.processQuery(message);
                console.log("\n" + response);
            }
        } finally {
            process.off("SIGINT", onSigint);
            rl.off("close", onClose);
            rl.close();
        }
    }

    async cleanup() {
        await this.mcp.close();
    }
}
async function main() {
    if (process.argv.length < 3) {
        console.log("Usage: node build/index.js <path_to_server_script>");
        return;
    }

    const mcpClient = new MCPClient();

    try {
        await mcpClient.connectToServer(process.argv[2]);
        await mcpClient.chatLoop();
    } catch (e) {
        console.error("Error: ", e);
        await mcpClient.cleanup();
        process.exit(0);
    } finally {
        await mcpClient.cleanup();
        process.exit(0);
    }
}

main();


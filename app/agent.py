import json
import subprocess
from collections.abc import Callable

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall

from app.lsp_client import LSPClient
from app.skills import load_skill

# Agent -----------------------------------------------------------------------


class Agent:
    openai: OpenAI
    lsp: LSPClient

    def __init__(self, openai: OpenAI):
        self.openai = openai
        self.lsp = LSPClient.from_environment()

    def loop(self, messages: list[dict]) -> str:
        messages = messages[:]

        advertise_tools = [READ_TOOL, WRITE_TOOL, BASH_TOOL, SKILL_TOOL]
        if self.lsp:
            advertise_tools.append(LSP_TOOL)

        while True:
            chat = self.openai.chat.completions.create(
                model="anthropic/claude-haiku-4.5",
                messages=messages,
                tools=advertise_tools,
            )

            if not chat.choices:
                raise RuntimeError("no choices in response")

            # In this challenge, there is alwyays only one choice.
            cc_message: ChatCompletionMessage = chat.choices[0].message

            # Add the response message to messages.
            messages.append(cc_message.model_dump())

            # Extract and execute tools. Terminate the agent loop when there are no more tool calls.
            if not (tools := self.extract_tool_calls(cc_message)):
                break

            for tool in tools:
                result = tool()
                messages.append(
                    {"role": "tool", "tool_call_id": tool.id, "content": result}
                )

            # This will be the last response the model wants to send us. Stop.
            if chat.choices[0].finish_reason == "stop":
                break

        # Return the final message content
        return messages[-1]["content"]

    # Parse the response message and extract any tool calls found or None if none found.
    def extract_tool_calls(self, message: ChatCompletionMessage) -> list[Tool] | None:
        if tool_calls := message.tool_calls:

            def make_tool(tool_call: ChatCompletionMessageToolCall):
                if tool_call.type == "function":
                    tool_name = tool_call.function.name
                    tool_kwargs = json.loads(tool_call.function.arguments)

                    match tool_name.lower():
                        case "read":
                            return ReadTool(tool_call.id, tool_name, **tool_kwargs)
                        case "write":
                            return WriteTool(tool_call.id, tool_name, **tool_kwargs)
                        case "bash":
                            return BashTool(tool_call.id, tool_name, **tool_kwargs)
                        case "skill":
                            return SkillTool(
                                self, tool_call.id, tool_name, **tool_kwargs
                            )
                        case "lsp":
                            return LspTool(self, tool_call.id, tool_name, **tool_kwargs)
                        case _:
                            raise RuntimeError(
                                "function tool '{tool_name}' not implemented"
                            )
                else:
                    raise RuntimeError("custom tools not supported")

            return list(map(make_tool, tool_calls))

        return None


# Tools -----------------------------------------------------------------------

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "Read",
        "description": "Read and return the contents of a file",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path to the file to read",
                }
            },
            "required": ["file_path"],
        },
    },
}

WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "Write",
        "description": "Write content to a file",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file",
                },
            },
            "required": ["file_path", "content"],
        },
    },
}

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "Bash",
        "description": "Execute a shell command",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": "The command to execute"}
            },
        },
    },
}

SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "Skill",
        "description": "Load a skill's instructions into the conversation",
        "parameters": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the skill to use",
                },
                "args": {
                    "type": "string",
                    "description": "Optional arguments for the skill",
                },
            },
        },
    },
}

LSP_TOOL = {
    "type": "function",
    "function": {
        "name": "LSP",
        "description": "Returns the file, line, and character where a symbol is defined.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["goToDefinition"]},
                "filePath": {
                    "type": "string",
                    "description": "Absolute path, or a path relative to the agent's current working directory.",
                },
                "line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based line number of the symbol.",
                },
                "character": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based character offset in UTF-16 code units (same as character count for ASCII).",
                },
            },
            "required": ["operation", "filePath", "line", "character"],
        },
    },
}

# TODO: Use pydantic for loading tool kwargs


class Tool(Callable):
    id: str
    name: str

    def __init__(self, tool_id: str, tool_name: str):
        self.id = tool_id
        self.name = tool_name

    def raise_error(self, msg: str):
        raise ValueError(f"Tool {self.name} : " + msg)


class ReadTool(Tool):
    file_path: str

    def __init__(self, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        if not (file_path := kwargs.get("file_path")):
            self.raise_error(f"expected 'file_path' argument, got {kwargs}")
        self.file_path = file_path

    def __call__(self) -> str:
        with open(self.file_path) as f:
            return f.read()


class WriteTool(Tool):
    file_path: str
    content: str

    def __init__(self, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        if not (file_path := kwargs.get("file_path")):
            self.raise_error(f"expected 'file_path' argument, got {kwargs}")
        if not (content := kwargs.get("content")):
            self.raise_error(f"expected 'content' argument, got {kwargs}")
        self.file_path = file_path
        self.content = content

    def __call__(self) -> str:
        with open(self.file_path, "w") as f:
            f.write(self.content)
            return self.content


class BashTool(Tool):
    command: str

    def __init__(self, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        if not (command := kwargs.get("command")):
            self.raise_error(f"expected 'command' argument, got {kwargs}")
        self.command = command

    def __call__(self) -> str:
        cp = subprocess.run(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            shell=True,
            check=False,
        )
        return (
            cp.stdout
            if cp.returncode == 0
            else f"bash command {self.command} failed: {cp.returncode}"
        )


class SkillTool(Tool):
    agent: Agent
    skill_name: str
    skill_args: list[str]

    def __init__(self, agent: Agent, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        self.agent = agent
        if not (name := kwargs.get("name")):
            self.raise_error(f"expected 'name' argument, got {kwargs}")
        self.skill_name = name
        self.skill_args = (kwargs.get("args") or "").split()

    def __call__(self) -> str:
        if skill := load_skill(self.skill_name, self.skill_args):
            if skill.context == "fork":
                return self.agent.loop(
                    [
                        {
                            "role": "user",
                            "content": skill.body,
                        }
                    ]
                )
            else:
                return skill.as_prompt()
        return ""


class LspTool(Tool):
    agent: Agent
    operation: str
    file_path: str
    line: int
    character: int

    def __init__(self, agent: Agent, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        self.agent = agent
        if not (operation := kwargs.get("operation")):
            self.raise_error(f"expected 'operation' argument, got {kwargs}")
        self.operation = operation
        if not (file_path := kwargs.get("filePath")):
            self.raise_error(f"expected 'filePath' argument, got {kwargs}")
        self.file_path = file_path
        if not (line := kwargs.get("line")):
            self.raise_error(f"expected 'line' argument, got {kwargs}")
        self.line = line
        if not (character := kwargs.get("character")):
            self.raise_error(f"expected 'character' argument, got {kwargs}")
        self.character = character

    def __call__(self) -> str:
        return "LSP is not implemented yet"

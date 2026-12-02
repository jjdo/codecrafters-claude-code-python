import json
import subprocess
from collections.abc import Callable

from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall

from app.skills import skill_prompt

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
    skill_name: str
    skill_args: list[str]

    def __init__(self, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        if not (name := kwargs.get("name")):
            self.raise_error(f"expected 'name' argument, got {kwargs}")
        self.skill_name = name
        self.skill_args = (kwargs.get("args") or "").split()

    def __call__(self) -> str:
        return skill_prompt(self.skill_name, self.skill_args)


# Parse the reponse message and extract any tool calls found or None if none found.
def extract_tool_calls(message: ChatCompletionMessage) -> list[Tool] | None:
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
                        return SkillTool(tool_call.id, tool_name, **tool_kwargs)
                    case _:
                        raise RuntimeError(
                            "function tool '{tool_name}' not implemented"
                        )
            else:
                raise RuntimeError("custom tools not supported")

        return list(map(make_tool, tool_calls))

    return None

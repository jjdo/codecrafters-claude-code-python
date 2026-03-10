import argparse
import json
import os
import sys
import subprocess
from collections.abc import Callable

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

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


class Tool(Callable):
    id: str
    name: str

    def __init__(self, id: str, name: str):
        self.id = id
        self.name = name


class ReadTool(Tool):
    file_path: str

    def __init__(self, id: str, name: str, **kwargs):
        super().__init__(id, name)
        if not (file_path := kwargs.get("file_path")):
            raise ValueError(f"Expected 'file_path' argument, got {kwargs}")
        self.file_path = file_path

    def __call__(self) -> str:
        with open(self.file_path) as f:
            return f.read()


class WriteTool(Tool):
    file_path: str
    content: str

    def __init__(self, id: str, name: str, **kwargs):
        super().__init__(id, name)
        if not (file_path := kwargs.get("file_path")):
            raise ValueError(f"Expected 'file_path' argument, got {kwargs}")
        if not (content := kwargs.get("content")):
            raise ValueError(f"Expected 'content' argument, got {kwargs}")
        self.file_path = file_path
        self.content = content

    def __call__(self) -> str:
        with open(self.file_path, "w") as f:
            f.write(self.content)
            return self.content


class BashTool(Tool):
    command: str

    def __init__(self, id: str, name: str, **kwargs):
        super().__init__(id, name)
        if not (command := kwargs.get("command")):
            raise ValueError(f"Expected 'command' argument, got {kwargs}")
        self.command = command.split(" ")

    def __call__(self) -> str:
        debug("bash tool", self.command)
        cp = subprocess.run(
            self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        debug("result", cp)
        return (
            cp.stdout
            if cp.returncode == 0
            else f"bash command {self.command} failed: {cp.returncode}"
        )


# main ------------------------------------------------------------------------


def debug(*args):
    print("===", *args, file=sys.stderr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=[READ_TOOL, WRITE_TOOL, BASH_TOOL],
        )

        if not chat.choices:
            raise RuntimeError("no choices in response")

        # In this challenge, there is alwyays only one choice.
        cc_message: ChatCompletionMessage = chat.choices[0].message

        # Add the response message to messages.
        messages.append(cc_message.model_dump())

        # Extract and execute tools. Terminate the agent loop when there are no more tool calls.
        if not (tools := extract_tool_calls(cc_message)):
            break

        for tool in tools:
            result = tool()
            messages.append(
                {"role": "tool", "tool_call_id": tool.id, "content": result}
            )

        # This will be the last response the model wants to send us. Stop.
        if chat.choices[0].finish_reason == "stop":
            break

    # Print the final message content
    print(messages[-1]["content"])
    sys.exit(0)


# Parse the reponse message and extract any tool calls found or None if none found.
def extract_tool_calls(message: ChatCompletionMessage) -> list[Tool] | None:
    if tool_calls := message.tool_calls:

        def make_tool(tool_call: ChatCompletionMessageToolCall):
            if tool_call.type == "function":
                name = tool_call.function.name
                kwargs = json.loads(tool_call.function.arguments)

                match name.lower():
                    case "read":
                        return ReadTool(tool_call.id, name, **kwargs)
                    case "write":
                        return WriteTool(tool_call.id, name, **kwargs)
                    case "bash":
                        return BashTool(tool_call.id, name, **kwargs)
                    case _:
                        raise RuntimeError("function tool '{name}' not implemented")
            else:
                raise RuntimeError("custom tools not supported")

        return list(map(make_tool, tool_calls))

    return None


if __name__ == "__main__":
    main()

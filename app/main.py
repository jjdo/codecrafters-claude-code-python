import argparse
import json
import os
import sys
from collections.abc import Callable

from openai import OpenAI
# REFACTOR: Use types from openai.types.chat import ChatCompletion, ChatCompletionMessageToolCall

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [{"role": "user", "content": args.p}]

    for i in range(0, 50):  # To stop conversation.
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=[
                {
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
            ],
        )

        if not chat.choices:
            raise RuntimeError("no choices in response")

        # You can use print statements as follows for debugging, they'll be visible when running tests.
        # print("Logs from your program will appear here!", file=sys.stderr)

        if chat.choices[0].finish_reason == "stop":
            break

        # In this challenge, there is alwyays only one choice.
        message = chat.choices[0].message

        # Add the response message to messages.
        messages.append(message.model_dump())

        # Execute any tools and store results. Terminate the agent loop when there are no more tool calls.
        if tools := extract_tool_calls(message):
            for tool in tools:
                result = tool()
                print(
                    "+++ Tool ",
                    (tool.id, tool.name),
                    "result is",
                    result,
                    file=sys.stderr,
                )
                messages.append(
                    {"role": "tool", "tool_call_id": tool.id, "content": result}
                )
        else:
            break

    # Print the final message content
    print(messages[-1]["content"])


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
        # TODO: Use pydantic model ?
        if not (file_path := kwargs.get("file_path")):
            raise ValueError(f"Expected 'file_path' argument, got {kwargs}")
        self.file_path = file_path

    def __call__(self):
        with open(self.file_path) as f:
            print("+++ ReadTool reading ", self.file_path, file=sys.stderr)
            return f.read()


# Parse the reponse message and extract any tool calls found or None if none found.
# NOTE: message is a opai.types.ChatCompletionMessage (pydantic model)
def extract_tool_calls(message) -> list[Tool] | None:
    if tool_calls := message.tool_calls:
        # tool_call is a openapi.ChatCompletionMessageToolCall model
        def make_tool(tool_call):
            print("+++ make_tool() ", tool_call, file=sys.stderr)
            if tool_call.type == "function":
                name = tool_call.function.name
                match name.lower():
                    case "read":
                        return ReadTool(
                            tool_call.id,
                            name,
                            **json.loads(tool_call.function.arguments),
                        )
                    case _:
                        raise RuntimeError("function tool '{name}' not implemented")
            else:
                raise RuntimeError("custom tools not supported")

        return list(map(make_tool, tool_calls))

    return None


if __name__ == "__main__":
    main()

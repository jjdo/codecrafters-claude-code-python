import argparse
import json
import os
import sys
from collections.abc import Callable
from typing import Self

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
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

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    # print("Logs from your program will appear here!", file=sys.stderr)

    print(
        "chat.choices[0].message ->",
        type(chat.choices[0].message),
        chat.choices[0].message,
        file=sys.stderr,
    )
    # In this challenge, there is alwyays only one choice.
    if tool := extract_tool_calls(chat.choices[0].message):
        # Call it
        print(tool())
    else:
        print(chat.choices[0].message.content)


class Tool(Callable):
    id: str
    name: str

    def __init__(self, id: str, name: str):
        self.id = id
        self.name = name


class ReadTool(Tool):
    file_path: str

    def __init__(self, id: str, name: str, file_path: str):
        super().__init__(id, name)
        self.file_path = file_path

    def __call__(self):
        with open(self.file_path) as f:
            return f.read(-1)


# Parse the reponse message and extract any tool calls found or None if none found.
def extract_tool_calls(message: dict) -> list[Tool] | None:
    if tools_calls := message.get("tool_calls"):
        # At present we only extract the first tool call.
        tool_call = tools_calls[0]
        # Duck into the struct instead of using the "type" field,
        if function_info := tool_call.get("function"):
            if (name := function_info["name"]).lower() == "read":
                return [
                    ReadTool(
                        tool_call["id"], name, **json.loads(function_info["arguments"])
                    )
                ]

    return None


if __name__ == "__main__":
    main()

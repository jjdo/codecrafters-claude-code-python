import argparse
import json
import os
import re
import sys
import subprocess
import yaml
from collections.abc import Callable, Iterator, Iterable
from glob import iglob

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
        self.command = command

    def __call__(self) -> str:
        debug("bash tool command", self.command)
        cp = subprocess.run(
            self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, shell=True
        )
        return (
            cp.stdout
            if cp.returncode == 0
            else f"bash command {self.command} failed: {cp.returncode}"
        )


# Skills ----------------------------------------------------------------------


def find_skills(pat: str = "*") -> Iterator[str]:
    return iglob(f".claude/skills/{pat}/SKILL.md")


# Loads the front matter of each YAML file given in 'skils'.
#
# Returns a string
#
# """
# - <skill name>: <skill description>
# - ...
# """
#
# Raises exception if skill path is invalid or YAML cannot be parsed.
def skills_frontmatter() -> str:
    def skill_line(skill: str) -> str:
        with open(skill, "r") as f:
            d = yaml.SafeLoader(f).get_data()
        return "- {}: {}".format(d["name"], d["description"])

    return "\n".join(skill_line(skill) for skill in find_skills())


# Loads a skill body as a prompt. If the skill references a script
# returns a prompt containing the skill body and able to load and execute
# the script. 
def skill_prompt(name: str, args: Iterable[str]) -> str:
    if skill := skill_body(name, args):
        path, body = skill
        if "scripts/" in body:
            body = f"Skill: {name} (located at {path})\nPaths in the instructions below are relative to that folder.\n\n{body}"
            debug("body", body)
            return body

    return ""

# Returns a pair (path, body) of a SKILL.md file.
# 
# - path is the path (realtve to the project root) of the SKILL.md file.
# - body is the skill body text, skipping the YAML frontmatter.
# 
# None if the SKILL.md file is not found.
def skill_body(name: str, args: Iterable[str]) -> tuple[str, str] | None:
    if skill_path := next(find_skills(name), None):
        with open(skill_path, "r") as f:
            lines = f.readlines()
            if lines and lines[0] == "---\n":
                end = lines.index("---\n", 1)  # closing frontmatter delimiter
                body = "".join(lines[end + 1 :]).strip()
                # Replace placeholders if any
                n_args, body = replace_placeholders(body)
                # Make sure args contains enough replacement values.
                if len(args) < n_args:
                    args = tuple(args) + ("",) * (n_args - len(args))
                return (
                    os.path.dirname(skill_path),
                    body.format(*args, args=" ".join(args))
                )

    return None


PLACEHOLDER_RE = re.compile(r"\$ARGUMENTS\[(\d+)\]|\$ARGUMENTS|\$(\d+)")


def replace_placeholders(s: str) -> tuple[int, str]:
    pos_args = set()

    def repl(m: re.Match) -> str:
        nonlocal pos_args
        if m.group(1) is not None:  # $ARGUMENTS[N]
            n = m.group(1)
            pos_args.add(n)
            return f"{{{n}}}"
        if m.group(2) is not None:  # $N
            n = m.group(2)
            pos_args.add(n)
            return f"{{{n}}}"
        return "{args}"  # $ARGUMENTS

    sr = PLACEHOLDER_RE.sub(repl, s)
    return (len(pos_args), sr)


# main ------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    prompt = parse_prompt(args.p)

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = []
    if skills := skills_frontmatter():
        messages.append(
            {
                "role": "system",
                "content": f"You have access to the following skills:\n\n{skills}",
            }
        )

    if isinstance(prompt, dict):
        for skill in prompt["skills"]:
            messages.append(
                {
                    "role": "user",
                    "content": skill_prompt(skill, prompt["args"]),
                }
            )
    else:
        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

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


def parse_prompt(prompt: str) -> dict | str:
    skills = []
    p_args = -1
    parts = prompt.strip().split()
    for i, token in enumerate(parts):
        if token.startswith("/"):
            skill = token[1:]
            if next(find_skills(skill), None):
                skills.append(skill)
                continue
        # 1st token tat is not a skill ends the run. Current and following tokens are
        # arguments for all collected skills.
        p_args = i
        break

    if skills:
        return {"skills": skills, "args": parts[p_args:] if p_args >= 0 else []}

    # If no skills were found, return the prompt unchanged
    return prompt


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

def debug(*args):
    print("===", *args, file=sys.stderr)


def test_script_prompt():
    p = parse_prompt("/apple")
    assert p == {
        "skills": ["apple"],
        "args": []
    }
    sp = skill_prompt("apple", [])
    print(sp)


def test_bashtool():
    tool = BashTool("bash-id", "bash", command="cd .claude/skills/apple && bash scripts/checksum.sh")
    o = tool()
    debug(o)

if __name__ == "__main__":
    main()
    # test_bashtool()
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import groupby
from typing import Annotated, Literal
from urllib.parse import quote, unquote, urlsplit

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, NonNegativeInt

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
                messages.append({"role": "tool", "tool_call_id": tool.id, "content": result})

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
                            return WriteTool(self, tool_call.id, tool_name, **tool_kwargs)
                        case "bash":
                            return BashTool(tool_call.id, tool_name, **tool_kwargs)
                        case "skill":
                            return SkillTool(self, tool_call.id, tool_name, **tool_kwargs)
                        case "lsp":
                            return LspTool(self.lsp, tool_call.id, tool_name, **tool_kwargs)
                        case _:
                            raise RuntimeError("function tool '{tool_name}' not implemented")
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
            "properties": {"command": {"type": "string", "description": "The command to execute"}},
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
        "description": "Returns the file, line, and character where a symbol is defined (goToDefinition) or used (findReferences).",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["goToDefinition", "findReferences"]},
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


class Tool(Callable):
    id: str
    name: str

    def __init__(self, tool_id: str, tool_name: str):
        self.id = tool_id
        self.name = tool_name

    def raise_error(self, msg: str):
        raise ValueError(f"Tool {self.name} : " + msg)


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReadTool(Tool):
    class Args(ToolArgs):
        file_path: str

    def __init__(self, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        self.args = ReadTool.Args(**kwargs)

    def __call__(self) -> str:
        with open(self.args.file_path) as f:
            return f.read()


class WriteTool(Tool):
    class Args(ToolArgs):
        file_path: str
        content: str

    def __init__(self, agent: Agent, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        self.agent = agent
        self.args = WriteTool.Args(**kwargs)

    def __call__(self) -> str:
        with open(self.args.file_path, "w") as f:
            f.write(self.args.content)
        self.sync_lsp()
        return self.args.content

    def sync_lsp(self):
        if lsp := self.agent.lsp:
            uri = uri_from_path(self.args.file_path)
            if uri not in OPEN_FILES:
                did_open(lsp, uri, self.args.content)
            else:
                did_change(lsp, uri, self.args.content)


class BashTool(Tool):
    class Args(ToolArgs):
        command: str

    def __init__(self, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        self.args = BashTool.Args(**kwargs)

    def __call__(self) -> str:
        cp = subprocess.run(
            self.args.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            shell=True,
            check=False,
        )
        return (
            cp.stdout
            if cp.returncode == 0
            else f"bash command {self.args.command} failed: {cp.returncode}"
        )


class SkillTool(Tool):
    class Args(ToolArgs):
        name: str
        args: Annotated[list[str], Field(default=[]), BeforeValidator(lambda s: s.split())]

    def __init__(self, agent: Agent, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        self.args = SkillTool.Args(**kwargs)
        self.agent = agent

    def __call__(self) -> str:
        if skill := load_skill(self.args.name, self.args.args):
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
    class Args(ToolArgs):
        operation: Literal["goToDefinition", "findReferences"]
        file_path: str = Field(alias="filePath")
        line: int = Field(ge=1)
        character: int = Field(ge=1)

    def __init__(self, lsp: LSPClient, tool_id: str, tool_name: str, **kwargs):
        super().__init__(tool_id, tool_name)
        self.args = LspTool.Args(**kwargs)
        self.lsp = lsp

    def __call__(self) -> str:
        prompt = ""
        match self.args.operation:
            case "goToDefinition":
                prompt = self.go_to_definition()
            case "findReferences":
                prompt = self.find_references()
            case _:
                self.raise_error(f"LSP operation '{self.args.operation}' not supported")

        if diagnostics := notifications(self.lsp):
            prompt += diagnostics
        return prompt

    def go_to_definition(self) -> str:
        uri = uri_from_path(self.args.file_path)
        did_open(self.lsp, uri, load_text(self.args.file_path))
        try:
            location = self.lsp.request(
                "textDocument/definition",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": self.args.line - 1, "character": self.args.character - 1},
                },
            )
            if not location:
                return "No definition found"

            # TODO: Use ctor instead
            loc = Location.model_validate(location)
            return f"Defined in {loc.file_name}:{loc.start.line + 1}:{loc.start.character + 1}"
        finally:
            did_close(self.lsp, uri)

    def find_references(self) -> str:
        uri = uri_from_path(self.args.file_path)
        did_open(self.lsp, uri, load_text(self.args.file_path))
        try:
            locations = self.lsp.request(
                "textDocument/references",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": self.args.line - 1, "character": self.args.character - 1},
                    "context": {"includeDeclaration": True},
                },
            )
            if not locations:
                return "No references found"

            # A list of Locations. Collect them per file. Assumed to be already ordered
            # per file.
            groups = [
                list(g)
                for _, g in groupby(
                    # TODO: Use ctor instead
                    (Location.model_validate(l) for l in locations),
                    key=lambda l: l.uri,
                )
            ]

            references = "Found {} references across {} files:\n"
            for locs in groups:
                references += f"\n{locs[0].file_name}:\n" + "\n".join(
                    f"  Line {loc.start.line + 1}:{loc.start.character + 1}" for loc in locs
                )

            return references.format(len(locations), len(groups))
        finally:
            did_close(self.lsp, uri)


# LSP notifications -----------------------------------------------------------


# Python files appear here after a didOpen operation and are removed after a didClose
# key: file URI, value: version
OPEN_FILES: dict[str, int] = {}


def did_open(lsp: LSPClient, uri: str, content: str):
    if uri not in OPEN_FILES:
        lsp.notify(
            "textDocument/didOpen",
            {"textDocument": {"uri": uri, "languageId": "python", "version": 1, "text": content}},
        )

        OPEN_FILES[uri] = 1


def did_change(lsp: LSPClient, uri: str, content: str):
    version = OPEN_FILES[uri] + 1
    lsp.notify(
        "textDocument/didChange",
        {"textDocument": {"uri": uri, "version": version}, "contentChanges": [{"text": content}]},
    )
    OPEN_FILES[uri] = version


def did_close(lsp: LSPClient, uri: str | None):
    if uri and uri in OPEN_FILES:
        lsp.notify(
            "textDocument/didClose",
            {
                "textDocument": {
                    "uri": uri,
                }
            },
        )
        del OPEN_FILES[uri]


@dataclass
class Diagnostics:
    cursor: int = 0
    # key: file URI, value: set of Diagnostic hashes already seen
    diagnostics: dict[str, set[int]] = field(default_factory=dict)  # ignore: UP037

    # Updates the current diagnostics with the new ones and returns the
    # list of new issues to report.
    def update(self, uri: str, new_diagnostics: list["Diagnostic"]) -> list["Diagnostic"]:
        if uri not in self.diagnostics or not new_diagnostics:
            self.diagnostics[uri] = set()

        diagnostics = []
        last_diagnostics = self.diagnostics[uri]
        for nd in new_diagnostics:
            if (hd := hash(nd)) not in last_diagnostics:
                last_diagnostics.add(hd)
                diagnostics.append(nd)

        return diagnostics


# Notifications cursor
DIAGNOSTICS: Diagnostics = Diagnostics()


def notifications(lsp: LSPClient) -> str:
    def publish_diagnostics(d: dict) -> bool:
        return d["method"] == "textDocument/publishDiagnostics"

    result = lsp.notifications(after=DIAGNOSTICS.cursor)
    next_cursor = result["cursor"]
    try:
        # Extract diagnostics
        if not (nl := list(filter(publish_diagnostics, result["notifications"]))):
            return ""

        # list of tuples (file name, list[Diagnostic])
        diagnostics = []
        for n in nl:
            params = PublishDiagnosticsParams(**n["params"])
            # If the file is not yet opende, assume version 1 ?
            if params.version and params.version != OPEN_FILES.get(params.uri, 1):
                continue
            # No version or version matches
            diagnostics.append(
                (params.file_name, DIAGNOSTICS.update(params.uri, params.diagnostics))
            )

        if not diagnostics:
            return ""

        new_diagnostics = "The following new diagnostic issues were detected:\n"
        for file_name, issues in diagnostics:
            new_diagnostics += f"\n{file_name}:\n" + "\n".join(
                f"  Line[{iss.start.line + 1}:{iss.start.character + 1}] {iss.message}"
                for iss in issues
            )

        return f"<new-diagnostics>{new_diagnostics}</new-diagnostics>"
    finally:
        DIAGNOSTICS.cursor = next_cursor


# LSP structs


class Position(BaseModel):
    # Line position in a document (zero-based).
    line: NonNegativeInt
    # Character offset on a line in a document (zero-based). The meaning of
    # this offset is determined by the negotiated `PositionEncodingKind`.
    # If the character value is greater than the line length it defaults back
    # to the line length.
    character: NonNegativeInt


class Range(BaseModel):
    # The range's start position.
    start: Position
    # The range's end position.
    end: Position


class Location(BaseModel):
    uri: str
    range: Range

    @property
    def file_name(self) -> str:
        return path_from_uri(self.uri)

    @property
    def start(self) -> Position:
        return self.range.start


class Diagnostic(BaseModel):
    # A diagnostic message.
    range: Range
    # The diagnostic's severity.
    # # Normally optional but the "notifications" action always returns it.
    severity: int
    # The diagnostic's message.
    message: str
    # Ignored optional fields:
    # code, codeDescription, source, tags, relatedInformation, data.

    def __hash__(self) -> int:
        return hash((self.start.line, self.start.character, self.message))

    @property
    def start(self) -> Position:
        return self.range.start


class PublishDiagnosticsParams(BaseModel):
    # The URI for which diagnostic information is reported.
    uri: str
    # The version number of the document the diagnostics are published for.
    version: int | None = None
    # An array of diagnostic information items.
    diagnostics: list[Diagnostic]

    @property
    def file_name(self) -> str:
        return path_from_uri(self.uri)


# Utilities -------------------------------------------------------------------


def uri_from_path(file_path: str) -> str:
    if not os.path.isabs(file_path):
        file_path = os.path.abspath(file_path)

    return f"file://{quote(file_path)}"


def path_from_uri(uri: str) -> str:
    uri = urlsplit(uri)
    _, file_path = os.path.split(unquote(uri.path))
    return file_path


def load_text(file_path: str) -> str:
    with open(file_path, "r") as f:
        return f.read()

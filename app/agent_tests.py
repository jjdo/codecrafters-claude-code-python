import pytest
from pydantic import ValidationError
from unittest.mock import Mock

from app.agent import (
    BashTool,
    Diagnostics,
    Diagnostic,
    Location,
    LspTool,
    PublishDiagnosticsParams,
    ReadTool,
    SkillTool,
    WriteTool,
    notifications,
)


def test_read_tool_args():
    tool_args = ReadTool.Args(file_path="/some/path")
    assert tool_args.file_path == "/some/path"


def test_write_tool_args():
    tool_args = WriteTool.Args(file_path="/some/path", content="some text")
    assert tool_args.file_path == "/some/path"
    assert tool_args.content == "some text"


def test_bash_tool_args():
    tool_args = BashTool.Args(command="echo Hello!")
    assert tool_args.command == "echo Hello!"


def test_skilltool_no_args():
    tool_args = SkillTool.Args(name="mytool")
    assert tool_args.name == "mytool"
    assert not tool_args.args


def test_skilltool_args():
    tool_args = SkillTool.Args(name="mytool", args="a b c")
    assert tool_args.args == ["a", "b", "c"]


def test_lsptool_args():
    tool_args = LspTool.Args(operation="goToDefinition", filePath="/some/path", line=1, character=1)
    assert tool_args.operation == "goToDefinition"
    assert tool_args.file_path == "/some/path"
    assert tool_args.line == 1
    assert tool_args.character == 1


def test_lsptool_bad_operation():
    with pytest.raises(ValidationError):
        LspTool.Args(operation="notGood", filePath="/some/path", line=1, character=1)


def test_lsptool_bad_line():
    with pytest.raises(ValidationError):
        LspTool.Args(operation="goToDefinition", filePath="/some/path", line=0, character=1)


def test_lsptool_bad_character():
    with pytest.raises(ValidationError):
        LspTool.Args(operation="goToDefinition", filePath="/some/path", line=1, character=0)


def test_lsp_references():
    locations = [
        {
            "uri": "file:///project/reports.py",
            "range": {"start": {"line": 4, "character": 11}, "end": {"line": 4, "character": 16}},
        },
        {
            "uri": "file:///project/reports.py",
            "range": {"start": {"line": 4, "character": 27}, "end": {"line": 4, "character": 32}},
        },
        {
            "uri": "file:///project/pricing.py",
            "range": {"start": {"line": 1, "character": 11}, "end": {"line": 1, "character": 32}},
        },
    ]

    import itertools

    groups = [
        list(g)
        for k, g in itertools.groupby(
            (Location.model_validate(l) for l in locations), key=lambda l: l.uri
        )
    ]
    assert len(groups) == 2


def test_lsp_diagnostics_update():
    # Empty diagnostics
    diagnostics = Diagnostics()
    assert diagnostics.update("file:///project/reports.py", []) == []

    notifications = [
        {
            "method": "textDocument/publishDiagnostics",
            "params": {
                "uri": "file:///project/checkout.py",
                "version": 1,
                "diagnostics": [
                    {
                        "range": {
                            "start": {"line": 4, "character": 11},
                            "end": {"line": 4, "character": 32},
                        },
                        "severity": 1,
                        "message": "Type Price is not assignable to return type int",
                    }
                ],
            },
        }
    ]

    params = PublishDiagnosticsParams(**notifications[0]["params"])
    assert diagnostics.update("file:///project/reports.py", params.diagnostics) == [
        Diagnostic(**notifications[0]["params"]["diagnostics"][0])
    ]

    # Report only new diagnostic at diagnostics[1]
    notifications = [
        {
            "method": "textDocument/publishDiagnostics",
            "params": {
                "uri": "file:///project/checkout.py",
                "version": 1,
                "diagnostics": [
                    {
                        "range": {
                            "start": {"line": 4, "character": 11},
                            "end": {"line": 4, "character": 32},
                        },
                        "severity": 1,
                        "message": "Type Price is not assignable to return type int",
                    },
                    {
                        "range": {
                            "start": {"line": 10, "character": 0},
                            "end": {"line": 4, "character": 32},
                        },
                        "severity": 1,
                        "message": "This is another diagnostic",
                    },
                ],
            },
        }
    ]
    params = PublishDiagnosticsParams(**notifications[0]["params"])
    assert diagnostics.update("file:///project/reports.py", params.diagnostics) == [
        Diagnostic(**notifications[0]["params"]["diagnostics"][1])
    ]

    # Empty new diagnostics
    assert diagnostics.update("file:///project/reports.py", []) == []


def test_lsp_notifications(monkeypatch):
    mock_lsp = Mock()
    mock_lsp.notifications = Mock(
        return_value={
            "cursor": 1,
            "notifications": [
                {
                    "method": "textDocument/publishDiagnostics",
                    "params": {
                        "uri": "file:///project/checkout.py",
                        "version": 1,
                        "diagnostics": [
                            {
                                "range": {
                                    "start": {"line": 4, "character": 11},
                                    "end": {"line": 4, "character": 32},
                                },
                                "severity": 1,
                                "message": "Type Price is not assignable to return type int",
                            },
                            {
                                "range": {
                                    "start": {"line": 10, "character": 0},
                                    "end": {"line": 4, "character": 32},
                                },
                                "severity": 1,
                                "message": "This is another diagnostic",
                            },
                        ],
                    },
                }
            ],
        }
    )

    # Open file version must match
    monkeypatch.setattr("app.agent.OPEN_FILES", {"file:///project/checkout.py": 1})

    assert (
        notifications(mock_lsp)
        == """<new-diagnostics>The following new diagnostic issues were detected:

checkout.py:
  Line[5:12] Type Price is not assignable to return type int
  Line[11:1] This is another diagnostic</new-diagnostics>"""
    )

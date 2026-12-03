# Copyright 2026 Darwin-Agent
# SPDX-License-Identifier: MIT
import sys
from types import SimpleNamespace

import pytest

from examples.specstream_search import search as example
from harnessx.tools.base import ToolResult


def _fake_registry(calls, error_on=None):
    class Registry:
        def __init__(self, **kwargs):
            assert kwargs == {
                "transport": "http",
                "url": "https://api.specstream.ai/mcp?tools=search",
                "name": "specstream-search",
                "headers": {
                    "Authorization": "Bearer ss_test_key",
                    "User-Agent": "HarnessX/0.1.0 (SpecStream Search example)",
                },
            }

        async def connect(self):
            calls.append("connect")
            if error_on == "connect":
                raise RuntimeError("unavailable")

        async def execute(self, name, arguments):
            calls.append((name, arguments))
            if error_on == name:
                return SimpleNamespace(error="unavailable", output="")
            return ToolResult(output=f"{name} results")

        async def disconnect(self):
            calls.append("disconnect")

    return Registry


@pytest.mark.parametrize("urls", [[], ["https://example.com"]])
async def test_example_dispatches_and_closes(monkeypatch, capsys, urls):
    calls = []
    monkeypatch.setattr(example, "MCPToolRegistry", _fake_registry(calls))
    await example.search("ss_test_key", "related query", urls, num=5)
    expected = ["connect", ("search_web", {"q": "related query", "num": 5, "speed": "fast"})]
    if urls:
        expected.append(("read_pages", {"urls": urls}))
    assert calls == expected + ["disconnect"]
    out = capsys.readouterr().out
    assert "search_web results" in out
    assert ("read_pages results" in out) == bool(urls)
    assert "ss_test_key" not in out


@pytest.mark.parametrize("failure", ["connect", "search_web", "read_pages"])
async def test_example_reports_errors_and_closes(monkeypatch, failure):
    calls = []
    monkeypatch.setattr(example, "MCPToolRegistry", _fake_registry(calls, error_on=failure))
    with pytest.raises(RuntimeError, match="unavailable"):
        await example.search("ss_test_key", "related query", ["https://example.com"])
    assert calls[-1] == "disconnect"


def test_cli_reads_key_from_environment(monkeypatch):
    calls = []
    monkeypatch.setenv("SPECSTREAM_API_KEY", "ss_test_key")
    monkeypatch.setattr(example, "MCPToolRegistry", _fake_registry(calls))
    monkeypatch.setattr(sys, "argv", ["search.py", "related query", "--read-url", "https://example.com"])
    example.main()
    assert calls[1] == ("search_web", {"q": "related query", "num": 10, "speed": "fast"})
    assert calls[2] == ("read_pages", {"urls": ["https://example.com"]})


@pytest.mark.parametrize(
    "argv",
    [
        ["search.py", "related query"],
        ["search.py", "related query", "--num", "0"],
        ["search.py", "related query", *sum((["--read-url", f"https://e.com/{i}"] for i in range(21)), [])],
    ],
)
def test_cli_rejects_bad_input_without_connecting(monkeypatch, argv):
    calls = []
    if len(argv) == 2:
        monkeypatch.delenv("SPECSTREAM_API_KEY", raising=False)
    else:
        monkeypatch.setenv("SPECSTREAM_API_KEY", "ss_test_key")
    monkeypatch.setattr(example, "MCPToolRegistry", _fake_registry(calls))
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        example.main()
    assert calls == []

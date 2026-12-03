# SpecStream Search MCP

Search the web and read pages through HarnessX's `MCPToolRegistry` with the
[SpecStream MCP server](https://specstream.ai/docs/mcp). The example connects to
`https://api.specstream.ai/mcp?tools=search`, which lists `search_web`,
`read_pages`, `list_web_searches` and `get_web_search`. Each search result
carries its source URL.

The server needs a SpecStream API key, sent as `Authorization: Bearer <key>`
through the registry's `headers` option. New accounts get $2 of credit at
https://specstream.ai with no card. The example asks for fast searches, which
cost $1 per 1,000; reading a page is billed per page.

From the repository root, install in a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
export SPECSTREAM_API_KEY=...
python examples/specstream_search/search.py \
  "HarnessX MCP server configuration" \
  --read-url https://github.com/Darwin-Agent/HarnessX
```

The script discovers the remote tools, executes `search_web`, optionally
executes `read_pages` for the supplied URLs, prints their results, and closes
the connection. Use `--num` for 1 to 20 results (default 10) and repeat
`--read-url` for up to 20 pages. The key is read from `SPECSTREAM_API_KEY` only
and is never printed.

This example calls tools directly, so it needs no model credentials. It does not
change built-in search tools, model settings, or saved MCP server configuration.
To use the discovered tools in your own agent, register `registry.tools()` in its
tool registry and keep the MCP connection open for the run, as shown in
`MCPToolRegistry`'s lifecycle example.

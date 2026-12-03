# Copyright 2026 Darwin-Agent
# SPDX-License-Identifier: MIT
"""Search the web and read pages with SpecStream through HarnessX's MCP tool registry."""

import argparse
import asyncio
import os

from harnessx.tools.mcp import MCPToolRegistry


def _registry(api_key):
    return MCPToolRegistry(
        transport="http",
        url="https://api.specstream.ai/mcp?tools=search",
        name="specstream-search",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "HarnessX/0.1.0 (SpecStream Search example)",
        },
    )


async def search(api_key, query, urls, num=10):
    registry = _registry(api_key)
    try:
        await registry.connect()
        result = await registry.execute("search_web", {"q": query, "num": num, "speed": "fast"})
        if result.error:
            raise RuntimeError(result.error)
        print(result.output)
        if urls:
            result = await registry.execute("read_pages", {"urls": urls})
            if result.error:
                raise RuntimeError(result.error)
            print(result.output)
    finally:
        await registry.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="What to search for, in everyday words")
    parser.add_argument("--num", type=int, default=10, help="Number of results, 1 to 20")
    parser.add_argument("--read-url", action="append", default=[], help="Also read this URL; repeat for multiple pages")
    args = parser.parse_args()
    if not 1 <= args.num <= 20:
        parser.error("--num must be between 1 and 20")
    if len(args.read_url) > 20:
        parser.error("--read-url supports at most 20 URLs per request")
    api_key = os.environ.get("SPECSTREAM_API_KEY")
    if not api_key:
        parser.error("set SPECSTREAM_API_KEY to your SpecStream API key")
    asyncio.run(search(api_key, args.query, args.read_url, args.num))


if __name__ == "__main__":
    main()

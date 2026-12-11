"""Mediation layer between the interpretation layer and the tool environment.

- InProcessMediator : calls the catalog directly (tests, notebooks)
- MCPMediator       : talks to the MCP server over stdio, exactly as an external client would
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from typing import Any

from .catalog import Catalog


class InProcessMediator:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        return self.catalog.get(tool).fn(**args)

    def list_tools(self) -> list[str]:
        return list(self.catalog.tools)


class MCPMediator:
    """Keeps one MCP client session open in a background event loop."""

    def __init__(self, workdir: str = ".", command: list[str] | None = None) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._params = StdioServerParameters(command=(command or [sys.executable])[0],
                                             args=(command or [sys.executable])[1:] + ["-m", "nlpilot.mcp_server", "--workdir", workdir])
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._session = None
        self._ClientSession, self._stdio_client = ClientSession, stdio_client
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._open(), self._loop)
        if not self._ready.wait(30):
            raise RuntimeError("MCP server did not start")

    async def _open(self) -> None:
        self._stop = asyncio.Event()
        async with self._stdio_client(self._params) as (r, w):
            async with self._ClientSession(r, w) as s:
                await s.initialize()
                self._session = s
                self._ready.set()
                await self._stop.wait()

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(60)

    def list_tools(self) -> list[str]:
        return [t.name for t in self._run(self._session.list_tools()).tools]

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        r = self._run(self._session.call_tool(tool, {"arguments": json.dumps(args, ensure_ascii=False)}))
        text = r.content[0].text if r.content else "null"
        if r.isError:
            raise RuntimeError(text)
        return json.loads(text)

    def close(self) -> None:
        if self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)

"""MCP server exposing the tool catalog (Model Context Protocol, stdio transport).

Adding a capability = registering a ToolSpec; the dialogue logic does not change.
Run:  python -m nlpilot.mcp_server --workdir ./data
"""
from __future__ import annotations

import argparse
import json

from mcp.server.fastmcp import FastMCP

from .catalog import Catalog, build_default_catalog


def make_server(catalog: Catalog) -> FastMCP:
    mcp = FastMCP("nl-pilot-tools")
    def make_handler(fn):
        def handler(arguments: str = "{}") -> str:
            """Arguments are passed as a JSON object string."""
            return json.dumps(fn(**json.loads(arguments or "{}")), ensure_ascii=False, default=str)
        return handler

    for spec in catalog:
        mcp.add_tool(make_handler(spec.fn), name=spec.name,
                     description=f"{spec.description}. Paramètres (JSON): {json.dumps(spec.schema()['parameters'], ensure_ascii=False)}"
                                 + (" [EFFET DE BORD]" if spec.side_effect else ""))
    return mcp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=".")
    a = ap.parse_args()
    make_server(build_default_catalog(a.workdir)).run(transport="stdio")


if __name__ == "__main__":
    main()

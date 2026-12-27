# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP catalog and client management for the single-loop fast runner.

The fast runner calls an OpenAI-compatible chat completions endpoint directly,
so it cannot reuse the Pydantic AI deferred toolset from ``mcp.py``.  This
module keeps the same contract in a small standalone form:

* connect to every configured MCP server once per task;
* index the tools locally and expose them only through ``search_tools``;
* reveal a matched tool by adding its JSON schema to the model's tool list;
* dispatch ``mcp_<server>_<tool>`` calls, with the host-relay approval metadata
  (``noca.relay.call_id``) that relayed calls require.

Relayed servers use a small raw JSON-RPC client over the protected relay
socket so the FastMCP/MCP SDK (~1.5 s import) is only loaded for non-relayed
servers.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import AsyncExitStack
import json
import math
import re
from typing import Any

from .config import Settings

_STOP_WORDS = frozenset("a an and are at for from in is it of on or the to tool tools use with mcp".split())


def terms(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in _STOP_WORDS]


def _field(value: Any, *names: str, default: Any = None) -> Any:
    """Read the first matching key/attribute from a dict or SDK model."""
    if isinstance(value, dict):
        for name in names:
            if name in value:
                return value[name]
        return default
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    return default


def _result_text(result: Any) -> str:
    parts: list[str] = []
    for item in (_field(result, "content") or []):
        text = _field(item, "text")
        if text is not None:
            parts.append(str(text))
        else:
            kind = _field(item, "type", default="content")
            parts.append(f"[{kind} content omitted]")
    if not parts:
        structured = _field(result, "structured_content", "structuredContent")
        if structured is not None:
            parts.append(json.dumps(structured, ensure_ascii=False))
    text = "\n".join(parts).strip() or "(no output)"
    if _field(result, "is_error", "isError", default=False):
        text = "Error: " + text
    return text


class RawRelayClient:
    """Minimal MCP client over the protected relay socket (no MCP SDK import)."""

    def __init__(self, socket_path, server: str, identity):
        self.socket_path, self.server, self.identity = socket_path, server, identity
        self.connection = None
        self._next_id = 0
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        from .mcp_relay_transport import RelayConnection
        connection = RelayConnection(self.socket_path, self.identity, self.server)
        await connection.connect()
        self.connection = connection
        await self._request("initialize", {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "noca-fast", "version": "1.0"},
        })
        await self.connection.send({"op": "rpc", "message": {
            "jsonrpc": "2.0", "method": "notifications/initialized",
        }})

    async def close(self) -> None:
        if self.connection is not None:
            connection, self.connection = self.connection, None
            try:
                await connection.close()
            except Exception:
                pass

    async def _request(self, method: str, params: dict) -> dict:
        async with self._lock:
            if self.connection is None:
                raise RuntimeError("mcp_relay_unavailable")
            self._next_id += 1
            request_id = self._next_id
            await self.connection.send({"op": "rpc", "message": {
                "jsonrpc": "2.0", "id": request_id, "method": method, "params": params,
            }})
            while True:
                payload = await self.connection.receive()
                if payload.get("op") != "rpc":
                    raise RuntimeError("mcp_relay_access_denied")
                message = payload.get("message")
                if not isinstance(message, dict):
                    continue
                if "method" in message and message.get("id") == request_id:
                    # The relay advertises no client capabilities; decline server requests.
                    await self.connection.send({"op": "rpc", "message": {
                        "jsonrpc": "2.0", "id": message["id"],
                        "error": {"code": -32601, "message": "Method not found"},
                    }})
                    continue
                if message.get("id") != request_id:
                    continue
                if "error" in message:
                    error = message.get("error") or {}
                    raise RuntimeError(f"MCP error {error.get('code')}: {error.get('message')}")
                result = message.get("result")
                return result if isinstance(result, dict) else {}

    async def list_tools(self) -> list[dict]:
        tools: list[dict] = []
        cursor = None
        while True:
            result = await self._request("tools/list", {} if cursor is None else {"cursor": cursor})
            tools.extend(item for item in (result.get("tools") or []) if isinstance(item, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    async def call_tool(self, name: str, arguments: dict | None = None, *, meta=None) -> dict:
        params: dict[str, Any] = {"name": name, "arguments": arguments or {}}
        if meta:
            params["_meta"] = meta
        return await self._request("tools/call", params)


class FastMCP:
    """One MCP session per configured server plus a local BM25 tool catalog."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.stack = AsyncExitStack()
        self.clients: dict[str, Any] = {}
        self.entries: dict[str, dict] = {}
        self.documents: dict[str, dict[str, Counter]] = {}
        self.revealed: list[str] = []
        self.failures: dict[str, str] = {}
        self.opened = False

    @property
    def configured(self) -> bool:
        return bool(self.settings.mcp.servers)

    # ------------------------------------------------------------------ connections
    def _transport(self, name, server):
        if server.relay:
            from .mcp_relay_client import RelayTransport
            from .mcp_relay_transport import runtime_identity
            identity = runtime_identity.get()
            if identity is None:
                raise RuntimeError("mcp_relay_unavailable")
            return RelayTransport(server.relay.socket, server.relay.server, identity)
        from fastmcp.client.transports import SSETransport, StdioTransport, StreamableHttpTransport
        if server.url:
            from .credentials import resolve_mcp
            from .mcp import _environment
            reference_headers, _ = resolve_mcp(server)
            headers = {**_environment(server.headers_env), **reference_headers}
            if server.authorization is not None:
                headers.setdefault("Authorization", server.authorization.get_secret_value())
            transport = SSETransport if server.url.endswith("/sse") else StreamableHttpTransport
            return transport(server.url, headers=headers)
        from .credentials import resolve_mcp
        from .mcp import _environment
        return StdioTransport(
            command=server.command, args=list(server.args),
            cwd=str(server.cwd) if server.cwd else None,
            env={**_environment(server.env_vars), **resolve_mcp(server)[1]},
        )

    async def open(self) -> None:
        if self.opened or not self.configured:
            self.opened = True
            return
        self.opened = True
        timeout = max(10.0, float(self.settings.mcp.timeout_seconds))
        for name, server in sorted(self.settings.mcp.servers.items()):
            try:
                if server.relay:
                    from .mcp_relay_transport import runtime_identity
                    identity = runtime_identity.get()
                    if identity is None:
                        raise RuntimeError("mcp_relay_unavailable")
                    client = RawRelayClient(server.relay.socket, server.relay.server, identity)
                    try:
                        await asyncio.wait_for(client.connect(), timeout)
                        definitions = await asyncio.wait_for(client.list_tools(), timeout)
                    except BaseException:
                        await client.close()
                        raise
                else:
                    from fastmcp import Client
                    transport = self._transport(name, server)
                    client = Client(transport)
                    await asyncio.wait_for(self.stack.enter_async_context(client), timeout)
                    definitions = await asyncio.wait_for(client.list_tools(), timeout)
                self.clients[name] = client
            except Exception as error:  # one unavailable server must not break the task
                self.failures[name] = f"{type(error).__name__}: {error}"[:300]
                continue
            for definition in definitions:
                original = str(_field(definition, "name") or "")
                if not original:
                    continue
                prefixed = f"mcp_{name}_{original}"
                usage = server.tool_usage.get(original)
                if usage is None:
                    description = str(_field(definition, "description", default="") or "")
                    usage = description.split("\n\n", 1)[0]
                usage = " ".join(str(usage).split())[: self.settings.mcp.description_limit]
                usage = usage or f"Call {original} on MCP server {name}."
                schema = _field(definition, "input_schema", "inputSchema")
                if not isinstance(schema, dict):
                    schema = {"type": "object", "properties": {}}
                schema = dict(schema)
                schema.setdefault("type", "object")
                schema.setdefault("properties", {})
                description = str(_field(definition, "description", default="") or "")
                annotations = _field(definition, "annotations")
                read_only = bool(_field(annotations, "read_only_hint", "readOnlyHint", default=False)) if annotations is not None else False
                entry = {"server": name, "name": original, "usage": usage,
                         "description": description, "schema": schema, "read_only": read_only}
                self.entries[prefixed] = entry
                # Index the bare tool name, not the mcp_<server>_ prefix: otherwise every
                # tool matches a search for the server name and ranking becomes arbitrary.
                self.documents[prefixed] = {
                    "name": Counter(terms(original)),
                    "description": Counter(terms(usage + " " + description)),
                    "schema": Counter(terms(json.dumps(schema))),
                }

    async def close(self) -> None:
        raw = [client for client in self.clients.values() if isinstance(client, RawRelayClient)]
        self.clients.clear()
        for client in raw:
            await client.close()
        try:
            await self.stack.aclose()
        except Exception:
            pass
        self.stack = AsyncExitStack()

    # ------------------------------------------------------------------ search / schema
    def search(self, query: str) -> tuple[list[str], str]:
        if not self.configured:
            return [], "No MCP servers are configured for this task."
        if not self.entries:
            detail = "; ".join(f"{name}: {reason}" for name, reason in self.failures.items())
            return [], "No MCP tools are available." + (f" Connection failures: {detail}" if detail else "")
        words = set(terms(query))
        if not words:
            return [], "search_tools needs non-empty keywords, for example a server name or capability."
        servers = sorted(self.clients)
        named = any(server in words for server in servers) or any(
            any(term.startswith(server) for term in words) for server in servers
        )
        # The server name alone is not a capability: strip it so "civ6 overview"
        # ranks by "overview" and "civ6" asks for concrete action words instead.
        match_words = {word for word in words if word not in servers and not any(word.startswith(server) for server in servers)}
        scores: Counter = Counter()
        documents = self.documents
        if match_words:
            for field, weight in (("name", 4), ("description", 1.5), ("schema", 0.5)):
                average = sum(sum(doc[field].values()) for doc in documents.values()) / len(documents) or 1
                frequency = Counter(word for doc in documents.values() for word in doc[field])
                for name, document in documents.items():
                    length = sum(document[field].values())
                    for word in match_words:
                        count = document[field][word]
                        if count:
                            idf = math.log(1 + (len(documents) - frequency[word] + 0.5) / (frequency[word] + 0.5))
                            scores[name] += weight * idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * length / average))
        all_ranked = sorted(scores, key=lambda name: (-scores[name], name))
        limit = max(1, int(self.settings.mcp.max_results))
        # Prefer tools that are not loaded yet, so repeating a search with the
        # same keywords makes progress instead of returning the same tool.
        fresh = [name for name in all_ranked if name not in self.revealed]
        ranked = fresh[:limit] if fresh else all_ranked[:limit]
        for name in ranked:
            if name not in self.revealed:
                self.revealed.append(name)
        if not ranked:
            hint = ("Search by what you want to do, not by the server name: use action words like "
                    "overview, units, cities, production, research, tech, civics, map, move, improve, "
                    "diplomacy, trade, or end turn.") if named else (
                    "Try different, concrete action words.")
            return [], (f"No MCP tool matched {query!r}. Connected servers: {', '.join(servers) or 'none'}. {hint} "
                        f"{len(self.entries) - len(self.revealed)} of {len(self.entries)} tools are not loaded yet.")
        lines = ["MCP tool(s) ready; call them directly by name now:"]
        for name in ranked:
            entry = self.entries[name]
            props = (entry["schema"].get("properties") or {})
            required = set(entry["schema"].get("required") or [])
            params = ", ".join(f"{key}{'*' if key in required else ''}" for key in props) or "none"
            lines.append(f"- {name}: {entry['usage']} (parameters: {params}; * = required)")
        remaining = len(self.entries) - len(self.revealed)
        if remaining > 0:
            lines.append(f"({remaining} more tools are not loaded yet; run search_tools again with different action words if you need another capability.)")
        if self.failures:
            lines.append("Unavailable servers: " + "; ".join(f"{k} ({v})" for k, v in self.failures.items()))
        return ranked, "\n".join(lines)

    def spec(self, name: str) -> dict | None:
        entry = self.entries.get(name)
        if entry is None:
            return None
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": entry["usage"],
                "parameters": entry["schema"],
            },
        }

    # ------------------------------------------------------------------ dispatch
    async def call(self, name: str, arguments: dict, call_id: str) -> str:
        entry = self.entries[name]
        client = self.clients.get(entry["server"])
        if client is None:
            raise RuntimeError(f"MCP server {entry['server']!r} is not connected")
        timeout = max(180.0, float(self.settings.mcp.timeout_seconds),
                      float(self.settings.limits.request_timeout_seconds))
        relayed = bool(self.settings.mcp.servers[entry["server"]].relay)
        meta = {"noca.relay": {"call_id": call_id}} if relayed else None
        if isinstance(client, RawRelayClient):
            result = await asyncio.wait_for(
                client.call_tool(entry["name"], arguments, meta=meta), timeout
            )
        else:
            result = await asyncio.wait_for(
                client.call_tool(entry["name"], arguments, meta=meta, raise_on_error=False), timeout
            )
        return _result_text(result)

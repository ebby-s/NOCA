# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDK transport inside the protected runtime; signing keys never reach children."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from uuid import uuid4

# Latency: the MCP/FastMCP SDK imports (~1.5 s) are kept out of this module and
# RelayTransport is loaded lazily so the secure-launch handshake and the fast
# runner's raw relay client do not pay for them at startup.
from .mcp_relay_protocol import MAX_FRAME, VERSION, RelayError, canonical, strict_json, verify

runtime_identity = ContextVar("noca_mcp_runtime_identity", default=None)


def wire_message(message):
    """Keep SDK telemetry out of the authorized server call's metadata."""
    value = message.model_dump(mode="json", by_alias=True, exclude_none=True)
    if value.get("method") == "tools/call":
        metadata = value.get("params", {}).get("_meta", {})
        # Both the MCP dispatcher and FastMCP inject W3C trace context. This
        # belongs to local instrumentation, not the approved server operation.
        metadata.pop("traceparent", None)
        metadata.pop("tracestate", None)
    return value


class RelayConnection:
    def __init__(self, socket_path, identity, server=None):
        self.socket_path, self.identity, self.server = socket_path, identity, server
        self.channel = uuid4().hex
        self.sequence = 0
        self.lock = asyncio.Lock()

    async def connect(self):
        try:
            self.reader, self.writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self.socket_path), limit=MAX_FRAME), 10)
            await self.send({"op": "open", "server": self.server})
            response = await asyncio.wait_for(self.receive(), 15)
            if response != {"op": "opened"}:
                raise RelayError("mcp_relay_access_denied")
            return self
        except BaseException:
            await self.close()
            raise

    async def close(self):
        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.close()
            await writer.wait_closed()

    async def __aenter__(self):
        return await self.connect()

    async def __aexit__(self, *args):
        await self.close()

    async def send(self, payload):
        value = canonical({"auth": self.identity.sign(self.channel, payload)}) + b"\n"
        if len(value) > MAX_FRAME:
            raise RelayError("mcp_relay_frame_too_large")
        async with self.lock:
            self.writer.write(value)
            await self.writer.drain()

    async def receive(self):
        line = await self.reader.readline()
        if not line:
            raise RelayError("mcp_relay_unavailable")
        frame = strict_json(line)
        body = verify(frame.get("auth"), self.identity.broker_key)
        if (set(body) != {"version", "scope", "generation", "channel", "sequence", "payload"}
                or body["version"] != VERSION or body["scope"] != self.identity.scope
                or body["generation"] != self.identity.generation or body["channel"] != self.channel
                or body["sequence"] != self.sequence + 1):
            raise RelayError("mcp_relay_access_denied")
        self.sequence = body["sequence"]
        payload = body["payload"]
        if payload.get("op") == "error":
            if payload.get("code") in {"mcp_environment_missing", "mcp_environment_invalid"}:
                from .mcp import MCPEnvironmentError
                raise MCPEnvironmentError(payload["variable"], payload["code"])
            raise RelayError(payload["code"])
        return payload


def __getattr__(name):
    """Load the SDK-backed transport only when a generic MCP session asks for it."""
    if name == "RelayTransport":
        from .mcp_relay_client import RelayTransport
        globals()[name] = RelayTransport
        return RelayTransport
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


async def control(socket_path, identity, method, *, timeout=20, **arguments):
    async with RelayConnection(socket_path, identity) as connection:
        await connection.send({"op": "control", "method": method, **arguments})
        payload = await asyncio.wait_for(connection.receive(), timeout)
        if payload.get("op") != "control":
            raise RelayError("mcp_relay_access_denied")
        return payload["result"]


def relay_socket(settings):
    return next((server.relay.socket for server in settings.mcp.servers.values() if server.relay), settings.transfer.relay_socket)


async def publish_approvals(settings, request):
    prefixes = tuple(f"mcp_{name}_" for name, server in settings.mcp.servers.items() if server.relay)
    calls = [call for call in request.approvals if call["tool"] == "transfer_artifact" or (prefixes and call["tool"].startswith(prefixes))]
    if not calls:
        return
    identity = runtime_identity.get()
    if identity is None:
        raise RelayError("mcp_relay_access_denied")
    await control(relay_socket(settings), identity, "prepare", request_id=request.request_id, calls=calls)

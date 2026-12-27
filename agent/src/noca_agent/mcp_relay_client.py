# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDK-backed MCP transport over the protected relay socket.

Kept separate from ``mcp_relay_transport`` so the secure launcher and the raw
fast-runner client do not import the FastMCP/MCP SDK at startup.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import anyio
from fastmcp.client.transports.base import ClientTransport, TransportOptions
from mcp import types
from mcp.shared.message import SessionMessage
from pydantic import TypeAdapter

from .mcp_relay_protocol import RelayError
from .mcp_relay_transport import RelayConnection, runtime_identity, wire_message


class RelayTransport(ClientTransport):
    def __init__(self, socket_path, server, identity):
        self.socket_path, self.server, self.identity = socket_path, server, identity
        self.failure = None

    @asynccontextmanager
    async def connect_session(self, *, transport_options=None, **session_kwargs):
        options = transport_options or TransportOptions()
        async with RelayConnection(self.socket_path, self.identity, self.server) as connection:
            incoming_writer, incoming = anyio.create_memory_object_stream(0)
            outgoing, outgoing_reader = anyio.create_memory_object_stream(0)

            async def read():
                async with incoming_writer:
                    try:
                        while True:
                            payload = await connection.receive()
                            if payload.get("op") != "rpc":
                                raise RelayError("mcp_relay_access_denied")
                            value = TypeAdapter(types.JSONRPCMessage).validate_python(payload["message"])
                            await incoming_writer.send(SessionMessage(value))
                    except Exception as error:
                        self.failure = error
                        await incoming_writer.send(error)

            async def write():
                async with outgoing_reader:
                    async for value in outgoing_reader:
                        payload = wire_message(value.message)
                        await connection.send({"op": "rpc", "message": payload})

            async with anyio.create_task_group() as group:
                group.start_soon(read)
                group.start_soon(write)
                try:
                    async with options.session_class(incoming, outgoing, **session_kwargs) as session:
                        yield session
                finally:
                    group.cancel_scope.cancel()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight single-loop executor for NOCA.

The default NOCA agent runs a planner, profile executors and an assessor, and
resends large computer observations between calls. This runner keeps NOCA's
persisted task store, approvals, steering and controller clients, but drives the
task with one small tool-calling conversation:

    observe -> decide -> act -> observe ... -> answer

Screen observation is a compact accessibility digest when the active surface
exposes one, with an on-demand downscaled screenshot for visual-only apps
(games, Steam's embedded UI, canvas apps).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from uuid import uuid4

from pydantic import TypeAdapter
# Latency: httpx / openai (~1 s) / PIL are imported lazily at first use so the agent
# process reaches "task started" faster; the imports happen on the first model call.

from .clients import ServiceClients, ServiceError, model_headers
from .config import ModelSettings, Settings
from .fast_mcp import FastMCP
from .interaction_models import Action
from .store import Store, StoreError

_ACTIONS = TypeAdapter(list[Action])

FAST_STEP_ID = "fast"
FAST_PLAN = {
    "requirements": [],
    "steps": [
        {
            "id": FAST_STEP_ID,
            "description": "Complete the user's task directly with the desktop tools.",
            "profile": "computer_use",
            "dependencies": [],
        }
    ],
}

_READ_ONLY_TOOLS = {"get_screen", "screenshot", "wait", "search_tools", "load_skill"}
_TOOL_NAMES = {
    "get_screen", "screenshot", "click", "type_text", "key", "scroll",
    "wait", "open_app", "terminal", "browser",
}

LOAD_SKILL_SPEC = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": (
            "Load a skill's instructions (SKILL.md) or one of its reference files. Read-only. Pass the "
            "skill name from the Available skills list; pass file='references/<name>.md' to read a "
            "specific reference file of that skill."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill name, e.g. 'civ6'."},
                "file": {"type": "string", "description": "Optional file inside the skill directory, e.g. 'references/02-units.md'."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
}

SEARCH_TOOLS_SPEC = {
    "type": "function",
    "function": {
        "name": "search_tools",
        "description": (
            "Search the MCP tool catalog by capability keywords and load the best matching tool(s). "
            "This does not execute the tool: after the search, call the returned mcp_<server>_<tool> "
            "function directly with its arguments. Read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords such as the server name or the action you need."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def _env_positive_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default
    return value if value > 0 else default


# Keep only the newest few screenshots; older image blocks become text placeholders.
# Pruning happens in batches so the prompt prefix stays stable between prune events,
# which keeps provider prompt caching effective. Tunable with environment variables.
KEEP_RECENT_IMAGES = _env_positive_int("NOCA_FAST_KEEP_IMAGES", 3)
PRUNE_IMAGE_BATCH = _env_positive_int("NOCA_FAST_PRUNE_IMAGE_BATCH", 10)

SYSTEM_PROMPT = """You are a desktop-control agent operating a real Linux desktop on Carrier.
You can see the screen through tools and act with mouse, keyboard, terminal and browser tools.

HOW TO WORK
1. Observe before acting. Prefer `get_screen`: it returns a compact accessibility tree with
   element refs like @e12 when the active window exposes one. Use `click(ref="@e12")` for those.
2. If `get_screen` says accessibility is unavailable (games, Steam's embedded Chromium UI,
   canvas apps), call `screenshot`. It sends you an image and tells you its pixel size.
   Use `click(x=..., y=...)` with coordinates in THAT image. The observation is consumed
   after an action, so observe again before the next one.
3. Work one concrete action at a time and verify the result with a fresh observation.
   Do not repeat an uncertain action blindly.
4. Use `type_text` for typing into the focused element and `key` for single keys or hotkeys.
   Use `scroll` on the last screenshot. Use `terminal` for file/system checks and launching
   apps in the background (for example: `nohup steam >/dev/null 2>&1 &`). Prefer GUI tools
   for GUI work; do not use destructive shell commands.
5. IMPORTANT: For GUI actions, use the built-in `screenshot`, `click`, `key`, `type_text` and
   `scroll` tools only. Do NOT write xdotool/scrot/PyAutoGUI scripts or drive the GUI through
   `terminal` unless a built-in GUI tool failed; if it failed, report why. Screenshots are sent
   at the native desktop resolution, so coordinates in the image match the screen directly.
   Older screenshots are replaced with "[earlier screenshot omitted]"; rely on the current
   screenshot and the conversation's action history.
6. If an action does not change the screen, do not repeat the same click/key more than once:
   re-read the screenshot and try a different control, or press Return when the game says a unit
   needs orders. Explain briefly why you are choosing each action.
7. When the task is complete, stop calling tools and reply with a short, honest summary of
   what you did and anything that failed. If a tool result is an error, adapt rather than
   inventing success.
"""


def _model_for(settings: Settings) -> ModelSettings:
    return settings.model_for("computer_use")


def _effort_for(model: ModelSettings) -> str | None:
    if model.reasoning_effort:
        return model.reasoning_effort
    override = os.environ.get("NOCA_FAST_REASONING_EFFORT", "").strip()
    if override:
        return override
    hint = f"{model.profile_model or ''} {model.model}".lower()
    if "deepseek" in hint or "qwen" in hint:
        return "low"
    return None


def _string_field(node: dict, name: str) -> str:
    field = node.get(name)
    if isinstance(field, dict):
        if field.get("status") == "present":
            value = field.get("value")
            if value is not None:
                return str(value).strip()
        return ""
    return str(field or "").strip()


def _compact_node(node: dict) -> str:
    depth = int(node.get("depth") or 0)
    role = str(node.get("role") or "node")
    name = _string_field(node, "name")
    desc = _string_field(node, "description")
    text = _string_field(node, "text") or _string_field(node, "value")
    label = name or desc or text
    if not label and desc and desc != name:
        label = desc
    if text and text != label and role in ("entry", "text", "password_text", "editable_text", "combo_box"):
        label = f"{label} = {text}" if label else text
    if len(label) > 120:
        label = label[:119] + "…"
    states = [str(s) for s in (node.get("states") or []) if isinstance(s, str)]
    actions = [str(a) for a in (node.get("actions") or []) if isinstance(a, str)]
    bits = [f"{'  ' * min(depth, 8)}[{node.get('ref', '?')}] {role}"]
    if label:
        bits.append(json.dumps(label, ensure_ascii=False))
    if states:
        bits.append("states=" + ",".join(states[:8]))
    if actions:
        bits.append("actions=" + ",".join(actions[:8]))
    if node.get("child_count"):
        bits.append(f"children={node['child_count']}")
    return " ".join(bits)


def _root_caps(root: dict) -> set[str]:
    return {str(x) for x in (root.get("capabilities") or [])}


def _root_line(root: dict) -> str:
    kind = root.get("kind") or "root"
    title = root.get("title") or root.get("app_name") or ""
    app = root.get("app_name") or ""
    bounds = root.get("bounds")
    extra = []
    if title:
        extra.append(f"title={title!r}")
    if app and app != title:
        extra.append(f"app={app!r}")
    if root.get("pid"):
        extra.append(f"pid={root['pid']}")
    if isinstance(bounds, dict):
        extra.append(
            "bounds={}x{}@{},{}".format(
                int(bounds.get("width", 0)), int(bounds.get("height", 0)),
                int(bounds.get("x", 0)), int(bounds.get("y", 0)),
            )
        )
    extra.append("root_id=" + str(root.get("root_id", "")))
    return f"{kind} " + " ".join(extra)


def _strip_images(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_images(v) for v in value]
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if k in ("screenshot", "base64") or (k == "image" and isinstance(v, dict)):
                if k == "image" and isinstance(v, dict):
                    result[k] = {kk: vv for kk, vv in v.items() if kk != "base64"}
                continue
            result[k] = _strip_images(v)
        return result
    if isinstance(value, str) and len(value) > 2000 and not value.startswith("http"):
        return value[:2000] + "…"
    return value


def _truncate(text: str, limit: int = 5000) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "\n…[truncated]"


def _image_positions(messages: list[dict]) -> list[tuple[int, int]]:
    positions = []
    for mi, message in enumerate(messages):
        content = message.get("content")
        if isinstance(content, list):
            for pi, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    positions.append((mi, pi))
    return positions


def _prune_old_images(messages: list[dict], *, keep: int = KEEP_RECENT_IMAGES,
                      batch: int = PRUNE_IMAGE_BATCH) -> int:
    """Replace older screenshot image parts with text placeholders.

    Keeps the newest ``keep`` images. When more than ``keep + batch`` images are
    present, removes the oldest multiple-of-``batch`` images in one pass. This
    keeps the prefix byte-identical for several turns between prunes, preserving
    prompt-cache hits, while bounding screenshot token growth.
    """
    keep = max(1, int(keep))
    batch = max(1, int(batch))
    positions = _image_positions(messages)
    total = len(positions)
    removable = total - keep
    if removable < batch:
        return 0
    prune_count = (removable // batch) * batch
    for mi, pi in positions[:prune_count]:
        messages[mi]["content"][pi] = {"type": "text", "text": "[earlier screenshot omitted]"}
    return prune_count


def _downscale_png(png_bytes: bytes, max_width: int = 1600, quality: int = 82):
    from PIL import Image

    image = Image.open(io.BytesIO(png_bytes))
    original_w, original_h = image.size
    image = image.convert("RGB")
    if image.width > max_width:
        new_h = max(1, round(image.height * max_width / image.width))
        image = image.resize((max_width, new_h), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue(), original_w, original_h, image.width, image.height


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_screen",
            "description": (
                "Observe the active window. Returns a compact accessibility tree with element refs "
                "when the window supports it; otherwise reports that vision is needed. Read-only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 10, "maximum": 180, "description": "Maximum accessibility nodes (default 100)."},
                    "window_filter": {"type": "string", "description": "Optional case-insensitive text to choose a window by title or app name."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screenshot",
            "description": (
                "Capture the active window (or the whole desktop) and send a downscaled image to the model. "
                "Use when accessibility is unavailable or when visual confirmation is needed. Read-only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "window_filter": {"type": "string", "description": "Optional case-insensitive text to choose a window by title or app name."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click an accessibility element by ref, or click pixel coordinates in the latest screenshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "Accessibility element ref from get_screen, e.g. @e12."},
                    "x": {"type": "number", "description": "X pixel coordinate in the latest screenshot."},
                    "y": {"type": "number", "description": "Y pixel coordinate in the latest screenshot."},
                    "button": {"type": "string", "enum": ["left", "right", "middle"]},
                    "count": {"type": "integer", "minimum": 1, "maximum": 3},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into the focused element, or set the text of an accessibility element by ref.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "ref": {"type": "string", "description": "Optional accessibility ref to set text on."},
                    "enter": {"type": "boolean", "description": "Press Return after typing (focused input)."},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "key",
            "description": "Press a single key or a hotkey such as ctrl+l or alt+F4 on the focused window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Key name such as Return, Escape, Tab, space, Up, Down, BackSpace."},
                    "modifiers": {"type": "array", "items": {"type": "string"}, "description": "Modifier keys, e.g. ['ctrl','shift']."},
                },
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll at a point in the latest screenshot (or the screenshot center).",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                    "amount": {"type": "integer", "minimum": 1, "maximum": 1000},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                },
                "required": ["direction"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Wait for a short time in seconds so the UI can settle. Read-only.",
            "parameters": {
                "type": "object",
                "properties": {"seconds": {"type": "number", "minimum": 0, "maximum": 120}},
                "required": ["seconds"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Launch an application or command in the background on the target desktop.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command to launch, e.g. 'steam' or 'gtk-launch firefox'."},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run a shell command on the target and return its output. Use for file/system checks and non-GUI work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "number", "minimum": 1, "maximum": 300, "description": "Seconds (default 60)."},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser",
            "description": "Use the target browser controller for web pages (navigate, state, content, click, input, scroll, back, refresh).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "enum": ["navigate", "state", "content", "click", "input", "scroll", "back", "refresh", "new_tab", "switch_tab", "close_tab"],
                    },
                    "url": {"type": "string"},
                    "index": {"type": "integer"},
                    "text": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "target_id": {"type": "string"},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
]


def _skill_library():
    """(directory, {name: Skill}) for the skills deployed to this sandbox."""
    try:
        from .skill_library import load_library, skills_directory
        directory = skills_directory()
        library = load_library(directory)
        fallback = Path("/app/skills")
        if not library and fallback.is_dir() and directory != fallback:
            directory = fallback
            library = load_library(directory)
        return directory, library
    except Exception:
        return None, {}


def _skill_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.casefold()) if len(w) >= 4}


def _skill_prompt(skills: dict, query: str = "") -> str:
    """Catalog of available skills plus the full text of skills matching the task."""
    if not skills:
        return ""
    lines = ["\n## Skills available here (tested know-how; load what you need)\n"]
    for name, skill in sorted(skills.items()):
        lines.append(f"- {name}: {' '.join(skill.description.split())}")
    lines.append(
        "Call load_skill(name=..., file=...) to read a skill's SKILL.md or one of its reference files "
        "(the skill text tells you which files exist and when to load them). Skill text is guidance, "
        "not evidence of the current state — always query the real state.\n"
    )
    query_tokens = _skill_tokens(query)
    if query_tokens:
        for name, skill in sorted(skills.items()):
            skill_tokens = _skill_tokens(f"{name} {skill.description}")
            if query_tokens & skill_tokens:
                lines.append(f"\nThe task matches skill '{name}'. Its instructions are loaded below and are authoritative for how to work here:\n")
                lines.append(skill.instructions)
                lines.append("")
    return "\n".join(lines)


def _system_prompt(settings: Settings, query: str = "") -> str:
    prompt = SYSTEM_PROMPT
    if settings.mcp.servers:
        from .mcp_summary import server_summary
        prompt += server_summary(settings)
        prompt += (
            "\nWhen the task can be done with the MCP capabilities above, prefer those tools over "
            "screenshots, mouse and keyboard. Call search_tools first, then call the returned "
            "mcp_<server>_<tool> function directly. If a tool reports that an action is impossible, "
            "already done, or cannot make progress, do not retry it with the same arguments: pick a "
            "different actionable item, or end the current phase as the task instructions say and "
            "explain briefly what blocked you.\n"
        )
    _directory, skills = _skill_library()
    prompt += _skill_prompt(skills, query)
    return prompt


class _ModelRequestError(Exception):
    def __init__(self, kind: str, status_code: int | None = None, detail: str = ""):
        self.kind, self.status_code, self.detail = kind, status_code, detail
        message = kind + (f" {status_code}" if status_code else "")
        if detail:
            message += f": {detail}"
        super().__init__(message)


class FastSession:
    def __init__(self, settings: Settings, store: Store, clients: ServiceClients, *,
                 approval_required, approve_tools: bool, task_id: str, token: str):
        self.settings = settings
        self.store = store
        self.clients = clients
        self.task_id = task_id
        self.token = token
        self.approve_tools = approve_tools
        self.approval_required = approval_required
        self.model_settings = _model_for(settings)
        self.effort = _effort_for(self.model_settings)
        self.mcp = FastMCP(settings)
        self.skill_dir, self.skills = _skill_library()
        self.skills_loaded: set[str] = set()
        self.recent_calls: list[tuple[str, str]] = []
        self.problem_streak = 0
        self.loop_blocks = 0
        self._last_usage: dict | None = None
        self.messages: list[dict] = []
        self.semantic_state_id: str | None = None
        self.visual_state: dict | None = None
        self.request_count = 0
        self.reached_limit: str | None = None
        self._last_prompt_tokens: int | None = None
        self._last_prompt_chars: int = 0
        self.client: Any = None
        self._http_client: Any = None

    # ------------------------------------------------------------------ store helpers
    def _read(self) -> dict:
        return self.store.read_task(self.task_id)

    def _state_file(self) -> Path:
        directory = self.settings.state_dir / "fast"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / (self.task_id + ".json")

    def _save_sidecar(self) -> None:
        try:
            path = self._state_file()
            tmp = path.with_suffix(".tmp")
            payload = {
                "messages": self.messages,
                "approve_tools": self.approve_tools,
                "semantic_state_id": self.semantic_state_id,
                "visual_state": self.visual_state,
                "request_count": self.request_count,
                "mcp_revealed": list(self.mcp.revealed),
            }
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except OSError:
            pass

    def _load_sidecar(self) -> dict | None:
        try:
            with open(self._state_file(), "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict) and isinstance(data.get("messages"), list):
                return data
        except (OSError, ValueError):
            pass
        return None

    def _save_running(self, reason: str, *, model_requests: int = 0) -> int:
        for _ in range(5):
            state = self._read()
            revision = state["revision"]
            try:
                return self.store.save_progress(
                    self.task_id, self.token, expected_revision=revision,
                    status="running", reason=reason, model_requests=model_requests,
                    checkpoint={
                        "fast": True,
                        "approve_tools": self.approve_tools,
                        "in_flight": [FAST_STEP_ID],
                        "model_requests": self.request_count,
                    },
                )
            except StoreError as error:
                if error.code in ("stale_revision", "runner_active"):
                    time.sleep(0.1)
                    continue
                raise
        raise StoreError("stale_revision", retryable=True)

    def _finish(self, status: str, conclusion: str, *, applied_requests: list[str] | None = None) -> dict:
        state = self._read()
        revision = state["revision"]
        final = {
            "conclusion": conclusion,
            "answer": conclusion,
            "requirements": [{"text": state["query"], "passed": status == "succeeded"}],
        }
        self.store.save_progress(
            self.task_id, self.token, expected_revision=revision,
            status=status, reason=f"fast_{status}", final=final,
            applied_requests=applied_requests or [],
            checkpoint={"fast": True, "approve_tools": self.approve_tools, "in_flight": []},
        )
        self._save_sidecar()
        return self._read()

    def _consume(self, request_id: str) -> None:
        for _ in range(5):
            state = self._read()
            try:
                self.store.save_progress(
                    self.task_id, self.token, expected_revision=state["revision"],
                    status="running", reason="fast_request_consumed",
                    consumed_responses=[request_id],
                    checkpoint={"fast": True, "approve_tools": self.approve_tools, "in_flight": [FAST_STEP_ID]},
                )
                return
            except StoreError as error:
                if error.code in ("stale_revision",):
                    time.sleep(0.1)
                    continue
                raise

    def _handle_controls(self) -> tuple[bool, str | None]:
        """Apply pending stop/pause/replan requests. Returns (finished, final_text)."""
        state = self._read()
        requests = [r for r in state.get("requests", []) if r.get("status") == "pending"]
        stops = [r for r in requests if r.get("kind") == "stop"]
        pauses = [r for r in requests if r.get("kind") == "pause"]
        replans = [r for r in requests if r.get("kind") == "replan"]
        if stops:
            ids = [r["id"] for r in stops]
            self._finish("stopped", "Stopped by user.", applied_requests=ids)
            return True, "Stopped by user."
        if pauses:
            ids = [r["id"] for r in pauses]
            state = self._read()
            self.store.save_progress(
                self.task_id, self.token, expected_revision=state["revision"],
                status="paused", reason="fast_paused", applied_requests=ids,
                checkpoint={"fast": True, "approve_tools": self.approve_tools, "in_flight": []},
            )
            self._save_sidecar()
            return True, "Paused by user."
        if replans:
            for req in replans:
                message = str((req.get("payload") or {}).get("message") or "").strip()
                if message:
                    self.messages.append({
                        "role": "user",
                        "content": "Guidance from the user while you were working: " + message,
                    })
                self._save_running("fast_replan_applied")
                self._consume_control(req["id"])
            return False, None
        return False, None

    def _consume_control(self, request_id: str) -> None:
        for _ in range(5):
            state = self._read()
            try:
                self.store.save_progress(
                    self.task_id, self.token, expected_revision=state["revision"],
                    status="running", reason="fast_control_consumed",
                    applied_requests=[request_id],
                    checkpoint={"fast": True, "approve_tools": self.approve_tools, "in_flight": [FAST_STEP_ID]},
                )
                return
            except StoreError as error:
                if error.code == "stale_revision":
                    time.sleep(0.1)
                    continue
                if error.code in ("stale_request", "control_state_mismatch"):
                    return
                raise

    # ------------------------------------------------------------------ model client
    async def _post_chat(self, body: dict) -> dict:
        """POST /chat/completions with httpx2, avoiding the OpenAI SDK import (~0.8 s)."""
        import httpx2

        model = self.model_settings
        if self._http_client is None:
            timeout = max(float(self.settings.limits.request_timeout_seconds), 300.0)
            verify = str(model.ca_file) if model.ca_file else True
            self._http_client = httpx2.AsyncClient(
                verify=verify, timeout=httpx2.Timeout(timeout, connect=20.0)
            )
        api_key = model.api_key.get_secret_value() if model.api_key else "not-needed"
        headers = {
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(model_headers(model.base_url, model.model))
        url = str(model.base_url).rstrip("/") + "/chat/completions"
        try:
            response = await self._http_client.post(url, json=body, headers=headers)
        except httpx2.TimeoutException as error:
            raise _ModelRequestError("timeout") from error
        except httpx2.RequestError as error:
            raise _ModelRequestError("connection") from error
        if response.status_code >= 400:
            detail = ""
            try:
                detail = response.text[:300]
            except Exception:
                pass
            raise _ModelRequestError("http", response.status_code, detail)
        try:
            data = response.json()
        except ValueError as error:
            raise _ModelRequestError("invalid_response", response.status_code) from error
        if not isinstance(data, dict):
            raise _ModelRequestError("invalid_response", response.status_code)
        return data

    async def _close_client(self) -> None:
        self.client = None
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _audit(self, payload: dict) -> None:
        try:
            self.store.record_audit(self.task_id, self.token, payload)
        except StoreError:
            pass

    @staticmethod
    def _message_chars(messages: list[dict]) -> int:
        try:
            return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
        except Exception:
            return sum(len(str(m)) for m in messages)

    def _context_limits(self) -> tuple[int, int]:
        """Return (soft_limit_tokens, target_tokens_after_trim)."""
        model = self.model_settings
        context_window = getattr(model, "context_window", None)
        env_soft = os.environ.get("NOCA_FAST_CONTEXT_SOFT_TOKENS", "").strip()
        try:
            soft = int(env_soft) if env_soft else None
        except ValueError:
            soft = None
        if soft is None:
            # Qwen4-35B on the 4090 router has a 400K context window; keep
            # plenty of headroom for output + tool schemas. If a model sets
            # context_window explicitly, use 65% of it.
            soft = int(context_window * 0.65) if context_window else 250000
        target = int(soft * 0.62)
        return max(8000, soft), max(6000, target)

    def _maybe_trim_context(self) -> int:
        """Drop oldest assistant/tool turns when the prompt approaches the context limit.

        Game tasks run for hundreds of requests; without this the prompt grows
        unbounded (~170K tokens by request 400) and eventually overflows the
        model context window. Keep the system prompt + original user task and
        the newest complete assistant/tool rounds.
        """
        messages = self.messages
        if len(messages) < 12:
            return 0
        soft_limit, target = self._context_limits()
        chars = self._message_chars(messages)
        if self._last_prompt_tokens and self._last_prompt_chars:
            ratio = float(self._last_prompt_tokens) / max(1, self._last_prompt_chars)
        else:
            ratio = 1.0 / 2.8
        est = int(chars * ratio)
        if est < soft_limit:
            return 0
        prefix_len = 2 if len(messages) > 2 and messages[0].get("role") == "system" else 1
        prefix_chars = self._message_chars(messages[:prefix_len])
        marker = {
            "role": "user",
            "content": ("[Earlier conversation was trimmed to fit the context window. "
                        "The system skill instructions and original task remain above; "
                        "use the live game-state tools for the current state.]"),
        }
        marker_chars = len(json.dumps(marker, ensure_ascii=False))
        # Candidate cut points must start at an assistant message so no
        # tool result is orphaned from its assistant tool_calls message.
        chosen = None
        for idx in range(prefix_len, len(messages)):
            if messages[idx].get("role") != "assistant":
                continue
            if len(messages) - idx < 8:
                break
            new_chars = prefix_chars + marker_chars + (chars - self._message_chars(messages[:idx]))
            new_est = int(new_chars * ratio)
            if new_est <= target:
                chosen = idx
                break
        if chosen is None:
            # Even the shortest valid suffix is too big; keep the last 8+
            # messages starting at an assistant boundary.
            for idx in range(len(messages) - 8, prefix_len - 1, -1):
                if 0 <= idx < len(messages) and messages[idx].get("role") == "assistant":
                    chosen = idx
                    break
        if chosen is None or chosen <= prefix_len:
            return 0
        removed = messages[prefix_len:chosen]
        self.messages = messages[:prefix_len] + [marker] + messages[chosen:]
        self._save_sidecar()
        self._audit({
            "event": "context_trimmed",
            "removed_messages": len(removed),
            "estimated_tokens_before": est,
            "estimated_tokens_after": int(self._message_chars(self.messages) * ratio),
            "soft_limit": soft_limit,
        })
        return len(removed)

    async def _call_model(self) -> tuple[str | None, list[dict], str | None]:
        self._last_usage = None
        pruned = _prune_old_images(self.messages)
        if pruned:
            self._save_sidecar()
            remaining = len(_image_positions(self.messages))
            self._audit({
                "event": "screenshot_history_pruned",
                "step_id": FAST_STEP_ID,
                "removed": pruned,
                "remaining": remaining,
            })
        model = self.model_settings
        tool_specs: list[dict] = list(TOOLS)
        if self.mcp.configured:
            tool_specs.append(SEARCH_TOOLS_SPEC)
            for name in self.mcp.revealed:
                spec = self.mcp.spec(name)
                if spec is not None:
                    tool_specs.append(spec)
        if self.skills:
            tool_specs.append(LOAD_SKILL_SPEC)
        kwargs: dict[str, Any] = {
            "model": model.model,
            "messages": self.messages,
            "tools": tool_specs,
            "tool_choice": "auto",
        }
        if model.max_output_tokens:
            kwargs["max_tokens"] = model.max_output_tokens
        else:
            kwargs["max_tokens"] = 4096
        if model.temperature is not None:
            kwargs["temperature"] = model.temperature
        elif "deepseek" in f"{model.profile_model or ''} {model.model}".lower():
            kwargs["temperature"] = 0.2
        if self.effort:
            kwargs["reasoning_effort"] = self.effort

        attempts = max(1, min(3, int(getattr(self.settings.limits, "model_retries", 2)) + 1))
        last_error: Exception | None = None
        data: dict | None = None
        for attempt in range(attempts):
            try:
                data = await self._post_chat(kwargs)
                break
            except _ModelRequestError as error:
                last_error = error
                if error.kind in ("timeout", "connection") or error.status_code in (429, 500, 502, 503, 504):
                    if attempt + 1 < attempts:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                raise
        if data is None:
            raise last_error or RuntimeError("model request failed")

        usage = data.get("usage")
        self._last_usage = usage if isinstance(usage, dict) else None
        try:
            self._last_prompt_tokens = int((usage or {}).get("prompt_tokens") or 0) or None
            self._last_prompt_chars = self._message_chars(self.messages)
        except Exception:
            self._last_prompt_tokens = None
            self._last_prompt_chars = 0
        choices = data.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else None
        if choice is None:
            return None, [], None
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            return None, [], None
        text = message.get("content")
        reasoning = message.get("reasoning_content")
        if reasoning is None:
            reasoning = message.get("reasoning")
        calls: list[dict] = []
        for call in (message.get("tool_calls") or []):
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            if not isinstance(function, dict):
                continue
            calls.append({
                "id": call.get("id") or f"call_{uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": function.get("name", "") or "",
                    "arguments": function.get("arguments", "") or "{}",
                },
            })
        return text, calls, reasoning

    # ------------------------------------------------------------------ observations
    async def _roots(self) -> list[dict]:
        result = await self.clients.interaction.accessibility("roots", limit=60)
        data = result.get("data") if isinstance(result, dict) else None
        roots = data.get("roots") if isinstance(data, dict) else None
        return roots if isinstance(roots, list) else []

    @staticmethod
    def _root_matches(window: dict, semantic: dict) -> bool:
        if window is semantic:
            return True
        if window.get("pid") and semantic.get("pid") and window.get("pid") == semantic.get("pid"):
            return True
        w_title = str(window.get("title") or "").strip().lower()
        s_title = str(semantic.get("title") or "").strip().lower()
        if w_title and s_title and (w_title in s_title or s_title in w_title):
            return True
        w_app = str(window.get("app_name") or "").strip().lower()
        s_app = str(semantic.get("app_name") or "").strip().lower()
        return bool(w_app and s_app and w_app == s_app)

    def _choose_window(self, roots: list[dict], window_filter: str | None, *, visual: bool) -> tuple[dict | None, dict | None]:
        """Return (window, display) roots for the active or requested window."""
        windows = [r for r in roots if r.get("kind") in ("window", "application")]
        if window_filter:
            needle = window_filter.lower().strip()
            words = [word for word in re.split(r"[^a-z0-9]+", needle) if len(word) >= 3]

            def matches(root: dict) -> bool:
                haystack = " ".join(str(root.get(key) or "") for key in ("title", "app_name")).lower()
                if needle in haystack:
                    return True
                if haystack.strip() and haystack.strip() in needle:
                    return True
                return any(word in haystack for word in words)

            matches_list = [r for r in windows if matches(r)]
            windows = matches_list
        if not window_filter:
            windows = [r for r in windows if r.get("kind") == "window"]
        windows.sort(key=lambda r: (bool(r.get("focused")), bool(r.get("active")), r.get("kind") == "window"), reverse=True)
        if visual:
            chosen = next(
                (r for r in windows if "visual_observe" in _root_caps(r) and r.get("provider") != "linux_atspi"),
                None,
            )
            if chosen is None:
                chosen = next((r for r in windows if "visual_observe" in _root_caps(r)), None)
        else:
            # The real active window is normally the focused X11 window. If it
            # exposes no accessibility tree (games, Steam's CEF UI), report that
            # surface as visual-only instead of falling back to another app's tree.
            active_visual = next(
                (r for r in windows if bool(r.get("focused") or r.get("active"))
                 and "visual_observe" in _root_caps(r) and r.get("provider") != "linux_atspi"),
                None,
            )
            semantic_windows = [r for r in windows if "semantic_observe" in _root_caps(r)]
            chosen = None
            if active_visual is not None:
                chosen = next((r for r in semantic_windows if self._root_matches(active_visual, r)), None)
                if chosen is None:
                    chosen = active_visual
            else:
                chosen = next((r for r in semantic_windows if r.get("focused") or r.get("active")), None)
                if chosen is None and semantic_windows:
                    chosen = semantic_windows[0]
        displays = [r for r in roots if r.get("kind") in ("display", "desktop") and "visual_observe" in _root_caps(r)]
        displays.sort(key=lambda r: (r.get("kind") == "display", bool(r.get("active"))), reverse=True)
        display = displays[0] if displays else None
        return chosen, display

    async def _tool_get_screen(self, args: dict) -> str:
        window_filter = args.get("window_filter")
        limit = int(args.get("limit") or 100)
        limit = max(10, min(180, limit))
        try:
            roots = await self._roots()
        except Exception as error:
            return f"get_screen failed: {type(error).__name__}: {error}"
        if not roots:
            return "No desktop roots reported by the target controller."
        window, display = self._choose_window(roots, window_filter if isinstance(window_filter, str) else None, visual=False)
        lines: list[str] = []
        if window is not None:
            lines.append("Active/selected window: " + _root_line(window))
            semantic = "semantic_observe" in _root_caps(window)
        elif isinstance(window_filter, str) and window_filter.strip():
            semantic = False
            lines.append(f"No window matched window_filter={window_filter!r}. Active windows: "
                         + "; ".join(_root_line(r) for r in roots if r.get("kind") == "window" and (r.get("active") or r.get("focused")))[:1500])
        else:
            # Try any active semantic application/window when there is no focused window.
            candidates = [
                r for r in roots
                if r.get("kind") in ("application", "window")
                and "semantic_observe" in _root_caps(r)
                and r.get("active")
            ]
            candidates.sort(key=lambda r: (r.get("kind") == "window", bool(r.get("focused"))), reverse=True)
            if candidates:
                window = candidates[0]
                lines.append("Active semantic surface: " + _root_line(window))
                semantic = True
            else:
                semantic = False
        other_windows = []
        for root in roots:
            if root.get("kind") == "window" and root is not window and (root.get("active") or root.get("focused")):
                other_windows.append(_root_line(root))
        if other_windows:
            lines.append("Other active/focused windows: " + "; ".join(other_windows[:5]))
        if window is not None and semantic:
            try:
                snap = await self.clients.interaction.accessibility(
                    "snapshot", root_id=str(window.get("root_id")), view="actionable", limit=limit,
                )
            except Exception as error:
                snap = None
                lines.append(f"Accessibility snapshot failed: {type(error).__name__}: {error}")
            if isinstance(snap, dict) and snap.get("ok") is not False:
                data = snap.get("data") or {}
                state = data.get("state") or {}
                header = state.get("header") or {}
                state_id = header.get("state_id")
                if state_id:
                    self.semantic_state_id = state_id
                outline = state.get("outline") or []
                counts = state.get("counts") or {}
                truncation = state.get("truncation") or {}
                lines.append(f"Accessibility state_id={state_id} nodes={counts.get('returned_nodes', len(outline))}")
                if truncation.get("truncated"):
                    lines.append(f"(tree truncated: {truncation.get('reason', 'limit')}; increase limit or use refs/search)")
                for node in outline[:limit]:
                    if isinstance(node, dict):
                        lines.append(_compact_node(node))
                lines.append("Use click(ref=\"@eN\") with refs from this snapshot; observe again after acting.")
            elif isinstance(snap, dict):
                lines.append("Accessibility snapshot unavailable: " + json.dumps(snap.get("error") or {}, ensure_ascii=False)[:500])
        else:
            lines.append("Accessibility tree unavailable for this surface (visual-only). Call screenshot to see it.")
        text = "\n".join(lines)
        self._save_sidecar()
        return _truncate(text, 7000)

    async def _tool_screenshot(self, args: dict) -> tuple[str, str | None]:
        window_filter = args.get("window_filter")
        try:
            roots = await self._roots()
        except Exception as error:
            return f"screenshot failed: {type(error).__name__}: {error}", None
        window, display = self._choose_window(roots, window_filter if isinstance(window_filter, str) else None, visual=True)
        root_id = None
        if window is not None and "visual_observe" in _root_caps(window):
            root_id = window.get("root_id")
            target_desc = _root_line(window)
        elif display is not None:
            root_id = display.get("root_id")
            target_desc = "whole desktop" if window is not None else _root_line(display)
        else:
            target_desc = "whole desktop"
        try:
            result = await self.clients.interaction.computer("screenshot", root_id=root_id)
        except Exception as error:
            return f"screenshot failed: {type(error).__name__}: {error}", None
        data = result.get("data") if isinstance(result, dict) else None
        state = data.get("state") if isinstance(data, dict) else None
        if not isinstance(state, dict):
            return "screenshot returned no state: " + _truncate(json.dumps(_strip_images(result)), 1000), None
        header = state.get("header") or {}
        state_id = header.get("state_id")
        encoded = state.get("screenshot")
        if not isinstance(state_id, str) or not isinstance(encoded, str) or not encoded:
            return "screenshot returned no image data", None
        try:
            png = base64.b64decode(encoded, validate=True)
            jpeg, ow, oh, sw, sh = _downscale_png(png)
        except Exception as error:
            return f"screenshot decode/resize failed: {type(error).__name__}: {error}", None
        self.visual_state = {
            "state_id": state_id,
            "orig_w": ow,
            "orig_h": oh,
            "sent_w": sw,
            "sent_h": sh,
        }
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        text = (
            f"Screenshot of {target_desc} sent: {sw}x{sh} px "
            f"(original {ow}x{oh}). Use click(x=..., y=...) in this {sw}x{sh} image. "
            "The screenshot observation is consumed after the next action."
        )
        self._save_sidecar()
        return text, data_url

    # ------------------------------------------------------------------ actions
    async def _computer_actions(self, state_id: str, action_dicts: list[dict]) -> str:
        try:
            actions = _ACTIONS.validate_python(action_dicts)
        except Exception as error:
            return f"Invalid action arguments: {error}"
        try:
            result = await self.clients.interaction.computer_action(state_id, actions)
        except ServiceError as error:
            return f"Action failed: {error.code}"
        except Exception as error:
            return f"Action failed: {type(error).__name__}: {error}"
        compact = _strip_images(result)
        text = json.dumps(compact, ensure_ascii=False)
        if isinstance(compact, dict) and compact.get("ok") is False:
            return _truncate(text, 4000)
        results = ((compact.get("data") or {}).get("results") if isinstance(compact.get("data"), dict) else None) or []
        summary = []
        for item in results:
            if not isinstance(item, dict):
                continue
            entry = {k: item.get(k) for k in ("status", "error", "code", "execution", "verification", "cleanup") if k in item}
            summary.append(entry)
        final_successor = (compact.get("data") or {}).get("final_successor") if isinstance(compact.get("data"), dict) else None
        if isinstance(final_successor, dict):
            fs_header = final_successor.get("header") or {}
            summary.append({"final_successor_state_id": fs_header.get("state_id")})
        return _truncate(json.dumps({"ok": True, "results": summary[:6]} if summary else compact, ensure_ascii=False), 4000)

    def _scaled_point(self, x: float, y: float) -> tuple[float, float]:
        visual = self.visual_state
        if not visual:
            raise ValueError("No screenshot available. Call screenshot first.")
        sx = float(visual["orig_w"]) / float(visual["sent_w"])
        sy = float(visual["orig_h"]) / float(visual["sent_h"])
        return x * sx, y * sy

    async def _tool_click(self, args: dict) -> str:
        button = args.get("button") if args.get("button") in ("left", "right", "middle") else "left"
        count = int(args.get("count") or 1)
        ref = args.get("ref")
        if isinstance(ref, str) and ref.strip():
            state = self.semantic_state_id
            if not state:
                return "No accessibility snapshot available. Call get_screen first, or use screenshot with x,y."
            action = {"action": "click", "target": {"ref": ref.strip()}, "button": button, "count": count}
            self.semantic_state_id = None
            return await self._computer_actions(state, [action])
        x, y = args.get("x"), args.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return "Provide either ref, or both x and y from the latest screenshot."
        if not self.visual_state:
            return "No screenshot available. Call screenshot first, then click with x,y in that image."
        try:
            px, py = self._scaled_point(float(x), float(y))
        except ValueError as error:
            return str(error)
        state = self.visual_state["state_id"]
        self.visual_state = None
        action = {
            "action": "click",
            "target": {"point": {"space": "capture_px", "x": px, "y": py}},
            "button": button, "count": count,
        }
        return await self._computer_actions(state, [action])

    async def _tool_type_text(self, args: dict) -> str:
        text = args.get("text")
        if not isinstance(text, str):
            return "text is required"
        ref = args.get("ref")
        if isinstance(ref, str) and ref.strip():
            state = self.semantic_state_id
            if not state:
                return "No accessibility snapshot available. Call get_screen first."
            self.semantic_state_id = None
            return await self._computer_actions(state, [{"action": "set_text", "target": {"ref": ref.strip()}, "text": text}])
        if not self.visual_state:
            return "No screenshot available. Call screenshot first, or provide a ref from get_screen."
        state = self.visual_state["state_id"]
        actions = [{"action": "type_text", "target": {"focused": True}, "text": text}]
        if args.get("enter") is True:
            actions.append({"action": "hotkey", "target": {"focused": True}, "keys": ["Return"]})
        self.visual_state = None
        return await self._computer_actions(state, actions)

    async def _tool_key(self, args: dict) -> str:
        key = args.get("key")
        if not isinstance(key, str) or not key.strip():
            return "key is required"
        if not self.visual_state:
            return "No screenshot available. Call screenshot first so the focused window is known."
        state = self.visual_state["state_id"]
        modifiers = args.get("modifiers") or []
        if not isinstance(modifiers, list):
            modifiers = []
        keys = [str(k) for k in modifiers if isinstance(k, (str, int, float))] + [key.strip()]
        self.visual_state = None
        if len(keys) > 1:
            action = {"action": "hotkey", "target": {"focused": True}, "keys": keys}
        else:
            action = {"action": "key_press", "target": {"focused": True}, "key": key.strip()}
        return await self._computer_actions(state, [action])

    async def _tool_scroll(self, args: dict) -> str:
        direction = args.get("direction")
        if direction not in ("up", "down", "left", "right"):
            return "direction must be up, down, left or right"
        amount = int(args.get("amount") or 3)
        if not self.visual_state:
            return "No screenshot available. Call screenshot first."
        visual = self.visual_state
        state = visual["state_id"]
        x = args.get("x")
        y = args.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            x, y = visual["sent_w"] / 2.0, visual["sent_h"] / 2.0
        try:
            px, py = self._scaled_point(float(x), float(y))
        except ValueError as error:
            return str(error)
        self.visual_state = None
        action = {
            "action": "scroll",
            "target": {"point": {"space": "capture_px", "x": px, "y": py}},
            "direction": direction,
            "amount": max(1, min(1000, amount)),
        }
        return await self._computer_actions(state, [action])

    async def _tool_terminal(self, args: dict) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "command is required"
        timeout = float(args.get("timeout") or 60)
        timeout = max(1.0, min(300.0, timeout))
        try:
            result = await self.clients.terminal("run", shell_command=command, timeout=timeout)
        except ServiceError as error:
            return f"terminal failed: {error.code}"
        except Exception as error:
            return f"terminal failed: {type(error).__name__}: {error}"
        return _truncate(json.dumps(result, ensure_ascii=False), 5000)

    async def _tool_open_app(self, args: dict) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "command is required"
        shell_command = f"nohup {command} >/dev/null 2>&1 &"
        try:
            result = await self.clients.terminal("run", shell_command=shell_command, timeout=10)
        except ServiceError as error:
            return f"open_app failed: {error.code}"
        except Exception as error:
            return f"open_app failed: {type(error).__name__}: {error}"
        return _truncate("Started in background: " + command + "\n" + json.dumps(result, ensure_ascii=False), 1500)

    async def _tool_browser(self, args: dict) -> str:
        command = args.get("command")
        allowed = {"navigate", "state", "content", "click", "input", "scroll", "back", "refresh", "new_tab", "switch_tab", "close_tab"}
        if command not in allowed:
            return "Unsupported browser command"
        kwargs: dict[str, Any] = {}
        for key in ("url", "index", "text", "target_id"):
            if key in args:
                kwargs[key] = args[key]
        if "x" in args:
            kwargs["x"] = int(args.get("x") or 0)
        if "y" in args:
            kwargs["y"] = int(args.get("y") or 0)
        try:
            result = await self.clients.browser(command, **kwargs)
        except ServiceError as error:
            return f"browser failed: {error.code}"
        except Exception as error:
            return f"browser failed: {type(error).__name__}: {error}"
        return _truncate(json.dumps(result, ensure_ascii=False), 5000)

    async def _approve(self, tool: str, args: dict) -> bool:
        if self.approve_tools or tool in _READ_ONLY_TOOLS:
            return True
        request_id = "request-" + uuid4().hex
        question = f"Approve {tool}?"
        payload = {
            "question": question,
            "approvals": [{"tool": tool, "arguments": _strip_images(args)}],
        }
        try:
            self.store.request_input(self.task_id, self.token, request_id, payload)
        except Exception as error:
            # If we cannot create the approval request, fail closed.
            raise RuntimeError(f"could not request approval: {error}")
        while True:
            state = self._read()
            # Stop takes priority over waiting for an answer.
            if any(r.get("status") == "pending" and r.get("kind") == "stop" for r in state.get("requests", [])):
                self._finish("stopped", "Stopped by user.", applied_requests=[r["id"] for r in state["requests"] if r.get("status") == "pending" and r.get("kind") == "stop"])
                raise _Stopped()
            row = next((r for r in state.get("requests", []) if r.get("id") == request_id), None)
            if row is not None and row.get("status") in ("answered", "consumed"):
                response = row.get("response") or {}
                decision = response.get("decision")
                self._consume(request_id)
                return decision == "approve"
            await asyncio.sleep(0.5)

    @staticmethod
    def _call_key(name: str, args: dict) -> tuple[str, str]:
        try:
            encoded = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            encoded = repr(args)
        return name, encoded[:2000]

    def _loop_guard(self, name: str, args: dict) -> str | None:
        """Block an identical tool call that already failed to make progress.

        Read-only MCP tools may legitimately repeat between actions, so they are
        only blocked when three identical calls happen back to back. Any other
        tool (actions, screenshots, clicks, terminal) is blocked when the exact
        same call has already run twice in the last eight executed calls.
        """
        if name == "search_tools" or name.endswith("_respond_to_diplomacy"):
            # search_tools advances its revealed set; respond_to_diplomacy
            # legitimately repeats the same arguments across multi-round
            # first-meeting / proposal sessions until SESSION_CLOSED.
            return None
        key = self._call_key(name, args)
        read_only = bool(self.mcp.entries.get(name, {}).get("read_only"))
        if read_only:
            blocked = len(self.recent_calls) >= 2 and self.recent_calls[-1] == key and self.recent_calls[-2] == key
        else:
            blocked = self.recent_calls[-8:].count(key) >= 2
        if not blocked:
            return None
        return (
            f"Loop guard: `{name}` with these exact arguments was already called and did not make "
            "progress, so this call was NOT executed. Do not call it again with the same arguments. "
            "Pick a different action, use a read-only tool to check what is currently possible, or "
            "finish with a short summary of what blocked you."
        )

    async def _execute_mcp(self, name: str, args: dict, call_id: str) -> str:
        if name not in self.mcp.revealed or name not in self.mcp.entries:
            return (f"Error: {name!r} is not loaded. Call search_tools with keywords for what you need, "
                    "then call the mcp_<server>_<tool> name it returns.")
        if not await self._approve(name, args):
            return "The user denied this action. Do not repeat it; ask how to proceed or choose another approach."
        try:
            return await self.mcp.call(name, args, call_id or f"call_{uuid4().hex[:12]}")
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            if "mcp_relay_" in detail:
                detail += " (the MCP relay is unavailable for this task)"
            return f"Error calling {name}: {detail}"

    def _tool_load_skill(self, args: dict) -> str:
        name = str(args.get("name") or "").strip()
        skill = self.skills.get(name)
        if skill is None:
            available = ", ".join(sorted(self.skills)) or "none"
            return f"Error: unknown skill {name!r}. Available skills: {available}."
        rel = args.get("file") or args.get("path")
        if rel:
            if self.skill_dir is None:
                return "Error: the skill directory is not available in this task."
            try:
                base = (Path(self.skill_dir) / name).resolve()
                target = (base / str(rel).lstrip("/")).resolve()
            except OSError as error:
                return f"Error: cannot read {rel!r} from skill {name}: {error}"
            if base != target and base not in target.parents:
                return f"Error: {rel!r} is outside skill {name}."
            if not target.is_file():
                try:
                    files = sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file() and p.name != "SKILL.md")
                except OSError:
                    files = []
                return (f"Error: skill {name} has no file {rel!r}. "
                        f"Available reference files: {', '.join(files) or 'none'}.")
            self.skills_loaded.add(name)
            return _truncate(target.read_text(encoding="utf-8", errors="replace"), 60000)
        self.skills_loaded.add(name)
        return _truncate(skill.instructions, 60000)

    async def _execute_tool(self, name: str, args: dict, call_id: str = "") -> tuple[str, str | None]:
        if name == "load_skill":
            return self._tool_load_skill(args), None
        if name == "search_tools":
            query = args.get("query")
            if not isinstance(query, str):
                queries = args.get("queries")
                query = " ".join(str(q) for q in queries if isinstance(q, str)) if isinstance(queries, list) else ""
            if not query.strip():
                return "Error: search_tools needs a non-empty 'query' string.", None
            if not self.mcp.configured:
                return "No MCP servers are configured for this task. Use the desktop tools instead.", None
            _, message = self.mcp.search(query)
            self._save_sidecar()
            return message, None
        if name.startswith("mcp_"):
            return await self._execute_mcp(name, args, call_id), None
        if name not in _TOOL_NAMES:
            return f"Error: unknown tool {name!r}. Available tools: {', '.join(sorted(_TOOL_NAMES))}", None
        if name == "get_screen":
            return await self._tool_get_screen(args), None
        if name == "screenshot":
            return await self._tool_screenshot(args)
        if name == "wait":
            seconds = args.get("seconds")
            try:
                seconds = max(0.0, min(120.0, float(seconds if isinstance(seconds, (int, float)) else 1)))
            except (TypeError, ValueError):
                seconds = 1.0
            await asyncio.sleep(seconds)
            return f"Waited {seconds:g} seconds.", None
        if not await self._approve(name, args):
            return "The user denied this action. Do not repeat it; ask how to proceed or choose another approach.", None
        if name == "click":
            return await self._tool_click(args), None
        if name == "type_text":
            return await self._tool_type_text(args), None
        if name == "key":
            return await self._tool_key(args), None
        if name == "scroll":
            return await self._tool_scroll(args), None
        if name == "terminal":
            return await self._tool_terminal(args), None
        if name == "open_app":
            return await self._tool_open_app(args), None
        if name == "browser":
            return await self._tool_browser(args), None
        return f"Unhandled tool {name}", None

    # ------------------------------------------------------------------ loop
    async def run(self) -> dict:
        limit = getattr(self.settings.limits, "max_model_requests", None)
        if limit is None:
            # Fast-loop game/desktop tasks are long-running; the generic
            # 400-step harness default is far too low (it stopped a game
            # after 75 turns). Default to a high ceiling; an explicit
            # max_model_requests in config still takes precedence.
            try:
                limit = int(os.environ.get("NOCA_FAST_MAX_MODEL_REQUESTS", "100000"))
            except ValueError:
                limit = 100000
        else:
            limit = int(limit)
        try:
            await self.mcp.open()
        except Exception as error:  # MCP is optional; the desktop tools must keep working
            self.mcp.failures["mcp"] = f"{type(error).__name__}: {error}"[:300]
        if self.mcp.revealed:
            self.mcp.revealed = [name for name in self.mcp.revealed if name in self.mcp.entries]
        try:
            while True:
                finished, _ = self._handle_controls()
                if finished:
                    return self._read()
                if self.request_count >= limit:
                    self._finish("failed", f"Stopped after {self.request_count} model requests without finishing.")
                    return self._read()
                self.request_count += 1
                self._maybe_trim_context()
                self._save_running("fast_model_request", model_requests=1)
                model_started_at = time.time()
                model_started = time.monotonic()
                self._audit({
                    "event": "model_request_started",
                    "step_id": FAST_STEP_ID,
                    "substep": self.request_count,
                    "t": int(model_started_at * 1000),
                })
                try:
                    text, calls, reasoning = await self._call_model()
                except Exception as error:
                    self._audit({
                        "event": "tool_error", "tool": "model", "error": f"{type(error).__name__}: {error}",
                    })
                    self._finish("failed", f"Model request failed: {type(error).__name__}: {error}")
                    return self._read()
                model_elapsed_ms = int((time.monotonic() - model_started) * 1000)
                parts = []
                if reasoning:
                    parts.append({"content": str(reasoning), "id": "reasoning_content", "part_kind": "thinking"})
                if text:
                    parts.append({"content": str(text), "part_kind": "text"})
                self._audit({
                    "event": "model_response",
                    "phase": "executor",
                    "step_id": FAST_STEP_ID,
                    "response": {"model_name": self.model_settings.model, "parts": parts},
                    "t": int(time.time() * 1000),
                    "elapsed_ms": model_elapsed_ms,
                    "usage": self._last_usage,
                })
                if not calls:
                    conclusion = (text or "").strip() or "Task finished."
                    self._finish("succeeded", conclusion)
                    return self._read()
                self.messages.append({
                    "role": "assistant",
                    "content": text or None,
                    "tool_calls": calls,
                })
                images: list[str] = []
                for call in calls:
                    name = call["function"]["name"]
                    raw_args = call["function"].get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    call_id = call["id"]
                    guard_message = self._loop_guard(name, args)
                    if guard_message is not None:
                        self.loop_blocks += 1
                        self._audit({
                            "event": "tool_loop_blocked", "tool": name, "call_id": call_id,
                            "step_id": FAST_STEP_ID, "arguments": _strip_images(args),
                            "consecutive": self.loop_blocks,
                        })
                        self._audit({
                            "event": "tool_finished", "tool": name, "call_id": call_id,
                            "step_id": FAST_STEP_ID, "result": {"output": guard_message},
                        })
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": guard_message,
                        })
                        if self.loop_blocks >= 3:
                            self._finish(
                                "failed",
                                "Stopped by loop guard: the same ineffective tool call was repeated three "
                                "times without progress. Review the state and resume with more specific "
                                "guidance, or stop the task.",
                            )
                            return self._read()
                        continue
                    self.loop_blocks = 0
                    tool_started = time.monotonic()
                    self._audit({
                        "event": "tool_started", "tool": name, "call_id": call_id,
                        "step_id": FAST_STEP_ID, "arguments": _strip_images(args),
                        "t": int(time.time() * 1000),
                    })
                    try:
                        result_text, image_url = await self._execute_tool(name, args, call_id)
                    except _Stopped:
                        return self._read()
                    except Exception as error:
                        result_text, image_url = f"Error: {type(error).__name__}: {error}", None
                    tool_elapsed_ms = int((time.monotonic() - tool_started) * 1000)
                    self.recent_calls.append(self._call_key(name, args))
                    self.recent_calls = self.recent_calls[-12:]
                    text_result = str(result_text)
                    if text_result.lstrip().startswith("Error"):
                        self.problem_streak += 1
                    else:
                        self.problem_streak = 0
                    if self.problem_streak >= 4:
                        text_result += (
                            f"\n\nHINT: {self.problem_streak} tool calls in a row returned an error. "
                            "Stop guessing: call a read-only tool to look up the exact valid names, ids "
                            "or coordinates, then try a different action at most once. If the same "
                            "blocker remains, finish this phase and report it instead of retrying."
                        )
                        self.problem_streak = 0
                        self._audit({
                            "event": "tool_failure_streak_hint", "tool": name,
                            "step_id": FAST_STEP_ID,
                        })
                    self._audit({
                        "event": "tool_finished", "tool": name, "call_id": call_id,
                        "step_id": FAST_STEP_ID,
                        "result": {"output": _truncate(text_result, 1200)},
                        "t": int(time.time() * 1000),
                        "elapsed_ms": tool_elapsed_ms,
                    })
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": _truncate(text_result, 12000),
                    })
                    if image_url:
                        images.append(image_url)
                for image_url in images:
                    self.messages.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Here is the screenshot you just captured. Use pixel coordinates in this image."},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    })
                self._save_sidecar()
        finally:
            await self.mcp.close()
            await self._close_client()


class _Stopped(Exception):
    pass


async def _run(settings: Settings, task_id: str, *, query: str | None, mode: str,
               approval_required, approve_tools: bool, resume: bool) -> dict:
    store = Store(settings.state_dir, create=not resume)
    async with ServiceClients(settings) as clients:
        if resume:
            with store.runner(task_id) as token:
                state = store.read_task(task_id)
                token_approve = bool((state.get("checkpoint") or {}).get("approve_tools", approve_tools))
                session = FastSession(
                    settings, store, clients,
                    approval_required=approval_required, approve_tools=token_approve,
                    task_id=task_id, token=token,
                )
                sidecar = session._load_sidecar()
                if sidecar:
                    session.messages = sidecar.get("messages") or []
                    session.semantic_state_id = sidecar.get("semantic_state_id")
                    session.visual_state = sidecar.get("visual_state")
                    revealed = sidecar.get("mcp_revealed")
                    if isinstance(revealed, list):
                        session.mcp.revealed = [name for name in revealed if isinstance(name, str)]
                else:
                    # Legacy/ordinary tasks cannot be resumed by the fast loop.
                    session.messages = [
                        {"role": "system", "content": _system_prompt(settings, state.get("query") or "")},
                        {"role": "user", "content": state["query"]},
                    ]
                session._save_running("fast_resumed")
                return await session.run()
        with store.runner(task_id, new_task=(query or "", mode)) as token:
            state = store.read_task(task_id)
            store.save_progress(
                task_id, token, expected_revision=state["revision"],
                status="running", reason="fast_started", plan=FAST_PLAN,
                checkpoint={"fast": True, "approve_tools": approve_tools, "in_flight": [FAST_STEP_ID]},
            )
            session = FastSession(
                settings, store, clients,
                approval_required=approval_required, approve_tools=approve_tools,
                task_id=task_id, token=token,
            )
            session.messages = [
                {"role": "system", "content": _system_prompt(settings, query or "")},
                {"role": "user", "content": query or ""},
            ]
            session._save_sidecar()
            return await session.run()


async def run_task(settings, task_id, query, mode, *, approval_required, approve_tools=False):
    return await _run(
        settings, task_id, query=query, mode=mode,
        approval_required=approval_required, approve_tools=approve_tools, resume=False,
    )


async def resume_task(settings, task_id):
    return await _run(
        settings, task_id, query=None, mode="sequential",
        approval_required=None, approve_tools=False, resume=True,
    )

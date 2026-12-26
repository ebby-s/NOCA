# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import unittest

from PIL import Image

from noca_agent.config import ModelSettings
from noca_agent.fast_runner import (
    FastSession,
    _ACTIONS,
    _compact_node,
    _downscale_png,
    _effort_for,
    _image_positions,
    _prune_old_images,
    _strip_images,
)


def root(root_id, kind, provider, caps, **extra):
    value = {
        "root_id": root_id,
        "kind": kind,
        "provider": provider,
        "capabilities": caps,
        "active": False,
        "focused": False,
    }
    value.update(extra)
    return value


class FastRunnerHelpers(unittest.TestCase):
    def test_compact_node_renders_ref_role_label_and_actions(self):
        line = _compact_node({
            "ref": "@e12", "depth": 1, "role": "push button",
            "name": {"status": "present", "value": "Save"},
            "states": ["enabled"], "actions": ["click"], "child_count": 0,
        })
        self.assertIn("[@e12] push button", line)
        self.assertIn('"Save"', line)
        self.assertIn("actions=click", line)

    def test_strip_images_removes_screenshot_payloads(self):
        result = _strip_images({"ok": True, "data": {"state": {"screenshot": "AAAA", "image": {"base64": "BBBB", "width": 10}}}})
        self.assertNotIn("screenshot", result["data"]["state"])
        self.assertNotIn("base64", result["data"]["state"]["image"])
        self.assertEqual(result["data"]["state"]["image"]["width"], 10)

    def test_downscale_png_keeps_aspect_and_reports_dimensions(self):
        image = Image.new("RGB", (1600, 900), "red")
        source = io.BytesIO()
        image.save(source, format="PNG")
        jpeg, ow, oh, sw, sh = _downscale_png(source.getvalue(), max_width=1280)
        self.assertEqual((ow, oh), (1600, 900))
        self.assertEqual((sw, sh), (1280, 720))
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertEqual(Image.open(io.BytesIO(jpeg)).size, (1280, 720))
        # Native desktop-sized captures stay at full resolution for accurate coordinates.
        jpeg, ow, oh, sw, sh = _downscale_png(source.getvalue())
        self.assertEqual((sw, sh), (1600, 900))
        self.assertEqual(Image.open(io.BytesIO(jpeg)).size, (1600, 900))

    def test_current_tool_actions_validate(self):
        actions = _ACTIONS.validate_python([
            {"action": "click", "target": {"ref": "@e4"}},
            {"action": "type_text", "target": {"focused": True}, "text": "hello"},
            {"action": "hotkey", "target": {"focused": True}, "keys": ["ctrl", "l"]},
            {"action": "scroll", "target": {"point": {"space": "capture_px", "x": 5, "y": 6}}, "direction": "down", "amount": 3},
        ])
        self.assertEqual([type(a).__name__ for a in actions], ["Click", "TypeText", "Hotkey", "Scroll"])

    def test_effort_defaults_to_none_for_reasoning_models(self):
        model = ModelSettings(model="noca/general", base_url="http://x/v1", profile_model="local:deepseek-v4.1-flash")
        self.assertEqual(_effort_for(model), "none")
        explicit = ModelSettings(model="noca/general", base_url="http://x/v1", reasoning_effort="low")
        self.assertEqual(_effort_for(explicit), "low")


class FastRunnerImagePruning(unittest.TestCase):
    @staticmethod
    def history(images):
        messages = [{"role": "system", "content": "system"}]
        for i in range(images):
            messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}"}]})
            messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Here is the screenshot you just captured."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,img{i}"}},
                ],
            })
        return messages

    def test_no_prune_below_keep_plus_batch(self):
        messages = self.history(12)  # keep 3 + batch 10 => threshold 13
        self.assertEqual(_prune_old_images(messages, keep=3, batch=10), 0)
        self.assertEqual(len(_image_positions(messages)), 12)

    def test_batch_prune_keeps_newest_images_and_tool_pairing(self):
        messages = self.history(14)
        removed = _prune_old_images(messages, keep=3, batch=10)
        self.assertEqual(removed, 10)
        positions = _image_positions(messages)
        self.assertEqual(len(positions), 4)
        remaining_urls = [messages[mi]["content"][pi]["image_url"]["url"] for mi, pi in positions]
        self.assertEqual(remaining_urls, ["data:image/jpeg;base64,img10", "data:image/jpeg;base64,img11",
                                          "data:image/jpeg;base64,img12", "data:image/jpeg;base64,img13"])
        # Text placeholders replace images; message count and tool pairing are unchanged.
        self.assertEqual(sum(1 for m in messages if m.get("role") == "tool"), 14)
        placeholder_count = sum(
            1 for m in messages for part in (m.get("content") if isinstance(m.get("content"), list) else [])
            if isinstance(part, dict) and part.get("text") == "[earlier screenshot omitted]"
        )
        self.assertEqual(placeholder_count, 10)
        # A second call is a no-op until another batch accumulates.
        self.assertEqual(_prune_old_images(messages, keep=3, batch=10), 0)


class FastRunnerWindowChoice(unittest.TestCase):
    def setUp(self):
        # _choose_window only uses pure helpers, so no settings/client setup is needed.
        self.session = FastSession.__new__(FastSession)

    def test_visual_only_focused_window_is_not_replaced_by_another_apps_tree(self):
        roots = [
            root("game", "window", "linux-x11", ["visual_action", "visual_observe"], focused=True, active=True, title="Game", app_name="game"),
            root("panel", "window", "linux_atspi", ["semantic_action", "semantic_observe"], focused=True, active=True, title="panel", app_name="cinnamon"),
            root("display", "display", "linux-x11", ["visual_action", "visual_observe"], active=True),
        ]
        window, _ = self.session._choose_window(roots, None, visual=False)
        self.assertEqual(window["root_id"], "game")

    def test_semantic_window_matching_active_pid_is_preferred(self):
        roots = [
            root("game", "window", "linux-x11", ["visual_action", "visual_observe"], focused=True, active=True, title="Editor", app_name="editor", pid=42),
            root("semantic", "window", "linux_atspi", ["semantic_action", "semantic_observe"], active=True, title="Editor", app_name="editor", pid=42),
            root("panel", "window", "linux_atspi", ["semantic_action", "semantic_observe"], focused=True, active=True, title="panel", app_name="cinnamon", pid=7),
        ]
        window, _ = self.session._choose_window(roots, None, visual=False)
        self.assertEqual(window["root_id"], "semantic")

    def test_window_filter_matches_application_roots(self):
        roots = [
            root("game", "window", "linux-x11", ["visual_action", "visual_observe"], active=True, title="Game", app_name="game"),
            root("zen", "application", "linux_atspi", ["semantic_action", "semantic_observe"], title="Dialog", app_name="zenity", pid=99),
        ]
        window, _ = self.session._choose_window(roots, "Dialog", visual=False)
        self.assertEqual(window["root_id"], "zen")
        window, _ = self.session._choose_window(roots, "zenity", visual=False)
        self.assertEqual(window["root_id"], "zen")

    def test_unmatched_filter_does_not_fall_back_to_another_window(self):
        roots = [root("game", "window", "linux-x11", ["visual_action", "visual_observe"], active=True, title="Game", app_name="game")]
        window, _ = self.session._choose_window(roots, "missing-app", visual=False)
        self.assertIsNone(window)


if __name__ == "__main__":
    unittest.main()

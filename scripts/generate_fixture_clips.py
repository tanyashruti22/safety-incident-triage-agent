"""Generate real (synthetic, non-copyrighted) frame images for each fixture
video clip in fixtures/video/clips.json.

There is no real camera/CCTV system to pull footage from (see spec: "do not
require proprietary camera infrastructure"), so this script draws simple,
deterministic scene diagrams with Pillow -- real image bytes, not text -- so
that GeminiVideoAnalyzer can run genuine multimodal vision analysis on them
when LLM_PROVIDER=gemini. The MockVideoAnalyzer never looks at these images;
it reads the authored `ground_truth` in clips.json directly, which is why
mock-mode analysis stays free and deterministic.

Run: python scripts/generate_fixture_clips.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIPS_PATH = REPO_ROOT / "fixtures" / "video" / "clips.json"
OUT_DIR = REPO_ROOT / "fixtures" / "video" / "clips"

W, H = 480, 300
FLOOR_Y = 240

PALETTE = {
    "bg": (222, 228, 232),
    "floor": (150, 155, 160),
    "machine": (90, 100, 110),
    "person": (40, 90, 160),
    "hazard": (200, 60, 40),
    "ok": (50, 140, 70),
    "text_bg": (20, 20, 20),
    "text_fg": (255, 255, 255),
}


def _base_frame(caption: str) -> Image.Image:
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, FLOOR_Y, W, H], fill=PALETTE["floor"])
    draw.rectangle([0, H - 34, W, H], fill=PALETTE["text_bg"])
    draw.text((8, H - 26), caption, fill=PALETTE["text_fg"])
    return img


def _person(draw: ImageDraw.ImageDraw, x: int, y: int, *, hard_hat: bool, color=None) -> None:
    color = color or PALETTE["person"]
    draw.ellipse([x - 8, y - 40, x + 8, y - 24], outline=color, width=3)  # head
    if hard_hat:
        draw.arc([x - 10, y - 46, x + 10, y - 30], 180, 360, fill=(240, 200, 30), width=4)
    draw.line([x, y - 24, x, y], fill=color, width=3)  # torso
    draw.line([x, y, x - 8, y + 16], fill=color, width=3)
    draw.line([x, y, x + 8, y + 16], fill=color, width=3)
    draw.line([x, y - 16, x - 12, y - 4], fill=color, width=3)
    draw.line([x, y - 16, x + 12, y - 4], fill=color, width=3)


def _forklift(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.rectangle([x - 26, y - 24, x + 10, y], fill=(240, 170, 20))
    draw.ellipse([x - 22, y, x - 10, y + 12], fill=(30, 30, 30))
    draw.ellipse([x - 2, y, x + 10, y + 12], fill=(30, 30, 30))
    draw.line([x + 10, y - 30, x + 10, y], fill=(90, 90, 90), width=6)


def _machine(draw: ImageDraw.ImageDraw, x: int, y: int, *, guard_open: bool) -> None:
    draw.rectangle([x - 30, y - 60, x + 30, y], fill=PALETTE["machine"])
    if guard_open:
        draw.line([x - 30, y - 60, x + 30, y - 60], fill=PALETTE["hazard"], width=4)
        draw.line([x - 25, y - 55, x + 25, y - 5], fill=PALETTE["hazard"], width=3)
    else:
        draw.rectangle([x - 30, y - 60, x + 30, y], outline=PALETTE["ok"], width=3)


def _spill(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.ellipse([x - 30, y - 6, x + 30, y + 12], fill=(70, 120, 220))


def _smoke(draw: ImageDraw.ImageDraw, x: int, y: int, seed: int) -> None:
    rng = random.Random(seed)
    for i in range(6):
        r = 10 + i * 3
        dx = rng.randint(-10, 10)
        dy = -i * 14
        draw.ellipse([x + dx - r, y + dy - r, x + dx + r, y + dy + r], fill=(140, 140, 140))


def _lock_panel(draw: ImageDraw.ImageDraw, x: int, y: int, *, locked: bool) -> None:
    draw.rectangle([x - 16, y - 40, x + 16, y], fill=(60, 60, 65))
    if locked:
        draw.ellipse([x - 6, y - 26, x + 6, y - 14], outline=(240, 200, 30), width=3)
    else:
        draw.line([x - 10, y - 20, x + 10, y - 20], fill=PALETTE["hazard"], width=4)


def render_scene(scenario: str, frame_index: int, caption: str) -> Image.Image:
    img = _base_frame(caption)
    draw = ImageDraw.Draw(img)
    t = frame_index

    if scenario == "forklift_near_pedestrian":
        _forklift(draw, 60 + t * 90, FLOOR_Y)
        _person(draw, 300, FLOOR_Y, hard_hat=True)
    elif scenario == "ppe_violation":
        _person(draw, 200, FLOOR_Y, hard_hat=False)
        draw.rectangle([260, FLOOR_Y - 50, 320, FLOOR_Y - 10], fill=(150, 120, 80))
    elif scenario == "unguarded_machine":
        _machine(draw, 240, FLOOR_Y, guard_open=True)
        _person(draw, 300, FLOOR_Y, hard_hat=True)
    elif scenario == "wet_floor_spill":
        _spill(draw, 220, FLOOR_Y)
        _person(draw, 120 + t * 40, FLOOR_Y, hard_hat=True)
    elif scenario == "normal_operation":
        _person(draw, 180, FLOOR_Y, hard_hat=True)
        _machine(draw, 300, FLOOR_Y, guard_open=False)
    elif scenario == "fire_smoke":
        _machine(draw, 260, FLOOR_Y, guard_open=False)
        _smoke(draw, 260, FLOOR_Y - 60, seed=frame_index)
        _person(draw, 400 - t * 20, FLOOR_Y, hard_hat=True, color=PALETTE["hazard"])
    elif scenario == "ambiguous_lowlight":
        overlay = Image.new("RGB", (W, H), (10, 10, 15))
        img = Image.blend(img, overlay, 0.75)
        draw = ImageDraw.Draw(img)
        _person(draw, 240, FLOOR_Y, hard_hat=False, color=(60, 60, 70))
        draw.rectangle([0, H - 34, W, H], fill=PALETTE["text_bg"])
        draw.text((8, H - 26), caption, fill=PALETTE["text_fg"])
    elif scenario == "improper_lockout":
        _lock_panel(draw, 240, FLOOR_Y, locked=False)
        _person(draw, 300, FLOOR_Y, hard_hat=True)
    elif scenario == "no_visible_hazard":
        _person(draw, 200, FLOOR_Y, hard_hat=True)
        _person(draw, 300, FLOOR_Y, hard_hat=True)
    return img


def main() -> None:
    clips = json.loads(CLIPS_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for clip in clips:
        if not clip.get("available", True):
            continue  # missing-footage fixture intentionally has no frames
        clip_dir = OUT_DIR / clip["clip_id"]
        clip_dir.mkdir(parents=True, exist_ok=True)
        scenario = clip["scenario"]
        caption = f"{clip['clip_id']} | {clip['camera_id']} | {scenario.replace('_', ' ')}"

        frames = []
        for i in range(4):
            frame = render_scene(scenario, i, caption)
            frame_path = clip_dir / f"frame_{i}.jpg"
            frame.save(frame_path, "JPEG", quality=85)
            frames.append(frame)

        gif_path = clip_dir / "preview.gif"
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=400, loop=0)
        print(f"generated {clip['clip_id']}: {len(frames)} frames + preview.gif")


if __name__ == "__main__":
    main()

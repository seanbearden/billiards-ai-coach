"""Draw the reading on a still: ball outline, centre line, the cue's line (violet) and a label.

python annotate.py            # writes annotated/<name>.jpg for every still in frames/
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tip_faces import both

HERE = Path(__file__).parent
VIOLET = (150, 0, 255)
WHITE = (255, 255, 255)
CROP = (330, 48, 830, 250)  # region around the cue ball (it sits at x 640, y 100 of the 900 x 506 still)
SCALE = 2


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(entry: dict, label: str, src: Path, dst: Path) -> None:
    image = Image.open(src).convert("RGB").crop(CROP)
    image = image.resize((image.width * SCALE, image.height * SCALE), Image.LANCZOS)
    draw = ImageDraw.Draw(image)

    def to(point: tuple[float, float]) -> tuple[float, float]:
        return (point[0] - CROP[0]) * SCALE, (point[1] - CROP[1]) * SCALE

    cx, cy = to(tuple(entry["ball_centre_px"]))
    rx, ry = entry["ball_radius_px"] * SCALE, entry["ball_half_height_px"] * SCALE
    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=WHITE, width=1)
    draw.line((cx - rx - 70, cy, cx + rx + 26, cy), fill=WHITE, width=1)
    if entry.get("cue_line_px"):
        (x0, y0), (x1, y1) = (to(tuple(p)) for p in entry["cue_line_px"])
        slope = (y1 - y0) / (x1 - x0)
        xe = cx - rx  # the ball's near edge
        ye = y1 + slope * (xe - x1)
        draw.line((x0, y0, xe, ye), fill=VIOLET, width=3)
        draw.ellipse((xe - 5, ye - 5, xe + 5, ye + 5), outline=VIOLET, width=3)
    size = 22
    f = font(size)
    box = draw.textbbox((0, 0), label, font=f)
    while box[2] + 36 > image.width and size > 14:  # keep the label inside the picture
        size -= 1
        f = font(size)
        box = draw.textbbox((0, 0), label, font=f)
    draw.rectangle((10, image.height - box[3] - 22, box[2] + 26, image.height - 8), fill=(0, 0, 0))
    draw.text((18, image.height - box[3] - 17), label, fill=WHITE, font=f)
    dst.parent.mkdir(exist_ok=True)
    image.save(dst, quality=88)


def main() -> None:
    import pandas as pd

    entries = {Path(e["file"]).name: e for e in json.loads((HERE / "inputs" / "frames.json").read_text())}
    shots = pd.read_csv(HERE / "inputs" / "frames_pass_2026-11-30.csv").set_index(["drill", "run", "n"])
    for src in sorted((HERE / "frames").glob("F?_r*_s*.jpg")):
        if "address" in src.name:
            continue
        e = entries[src.name]
        row = shots.loc[(e["drill"], e["run"], e["n"])]
        stop = row.stop_from_contact_mm
        if e["drill"] == "F4":
            where = "stop not read" if stop != stop else f"came back {-stop:.0f} mm"
        else:
            where = (
                "stop not read"
                if stop != stop
                else (
                    "stopped on the spot"
                    if abs(stop) < 5
                    else f"{abs(stop):.0f} mm {'forward' if stop > 0 else 'back'}"
                )
            )
        label = f"position {e['position']}  |  {both(row.height_mm)} low, {row.speed_m_s:.1f} m/s  |  {row.outcome}, {where}"
        annotate(e, label, src, HERE / "annotated" / src.name)


if __name__ == "__main__":
    main()

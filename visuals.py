"""Portable Pillow plots: no web assets, no plotting backend, no model download."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#0B1220"
CARD = "#131E30"
GRID = "#26354A"
TEXT = "#EDF3FA"
MUTED = "#99ABC2"
BLUE = "#57C1FF"
GREEN = "#69DFBE"
AMBER = "#FFC772"


def font(size, bold=False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ),
        Path(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
            if bold
            else "/System/Library/Fonts/Supplemental/Arial.ttf"
        ),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def label(draw, xy, text, size=22, fill=TEXT, bold=False, anchor=None):
    draw.text(xy, text, font=font(size, bold), fill=fill, anchor=anchor)


def card(draw, bounds, radius=20):
    draw.rounded_rectangle(bounds, radius, fill=CARD, outline=GRID, width=1)


def topdown(draw, bounds, points, color=BLUE, target=None):
    """Equal-scale bird's-eye plot, x forward UP and y left LEFT."""
    left, top, right, bottom = bounds
    arrays = [np.asarray(points, dtype=float)]
    if target is not None:
        arrays.append(np.asarray(target, dtype=float))
    all_points = np.concatenate([np.zeros((1, 2)), *arrays])
    xmin = min(0.0, float(all_points[:, 0].min()) - 1)
    xmax = max(20.0, float(all_points[:, 0].max()) + 2)
    lateral = max(8.0, float(np.abs(all_points[:, 1]).max()) + 2)
    scale = min((right - left) / (2 * lateral), (bottom - top) / (xmax - xmin))
    ox = (left + right) / 2
    oy = bottom + xmin * scale

    def point(xy):
        x, y = xy
        return (ox - float(y) * scale, oy - float(x) * scale)

    for forward in np.linspace(0, xmax, 5):
        a, b = point((forward, -lateral)), point((forward, lateral))
        draw.line([a, b], fill=GRID, width=1)
        label(
            draw, (left - 8, a[1]), f"{forward:.0f}", size=15, fill=MUTED, anchor="rm"
        )
    for lateral_value in np.linspace(-lateral, lateral, 5):
        a, b = point((xmin, lateral_value)), point((xmax, lateral_value))
        draw.line([a, b], fill=GRID, width=1)
        label(
            draw,
            (a[0], bottom + 8),
            f"{lateral_value:.0f}",
            size=15,
            fill=MUTED,
            anchor="mt",
        )
    draw.line([point((xmin, 0)), point((xmax, 0))], fill="#46617E", width=2)
    label(draw, (left, top - 25), "x forward (m)", size=16, fill=MUTED)
    label(
        draw,
        ((left + right) / 2, bottom + 38),
        "<  y left (m)",
        size=16,
        fill=MUTED,
        anchor="mt",
    )
    if target is not None:
        gt = [point((0, 0)), *[point(p) for p in target]]
        draw.line(gt, fill=GREEN, width=4)
        for x, y in gt[1:]:
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=GREEN, width=2)
    pts = [point((0, 0)), *[point(p) for p in points]]
    draw.line(pts, fill=color, width=5)
    for index, (x, y) in enumerate(pts[1:], 1):
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline=CARD, width=2)
        label(
            draw, (x + 12, y - 2), f"{index*0.5:.1f}s", size=14, fill=MUTED, anchor="lm"
        )
    cx, cy = point((0, 0))
    draw.rounded_rectangle((cx - 10, cy - 18, cx + 10, cy + 5), 4, fill=TEXT)
    return point


def save_png(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True)


def prediction_figure(prediction, path, target=None, source="EXTERNAL PREDICTION JSON"):
    image = Image.new("RGB", (1100, 880), BG)
    draw = ImageDraw.Draw(image)
    label(draw, (54, 38), "Trajectory inspection", 42, bold=True)
    label(draw, (56, 98), source, 17, AMBER, bold=True)
    card(draw, (48, 150, 1052, 800))
    topdown(draw, (130, 220, 690, 705), prediction, target=target)
    draw.line([(788, 250), (833, 250)], fill=BLUE, width=5)
    label(draw, (790, 270), "Prediction", 20)
    if target is not None:
        draw.line([(788, 335), (833, 335)], fill=GREEN, width=5)
        label(draw, (790, 355), "Ground truth", 20)
    label(draw, (785, 450), "6 points", 24, bold=True)
    label(draw, (785, 492), "0.5 - 3.0 seconds", 19, MUTED)
    label(draw, (785, 530), "Current ego frame", 19, MUTED)
    label(
        draw,
        (54, 829),
        "Visualization only. Provenance and evaluation protocol must accompany any reported metrics.",
        17,
        MUTED,
    )
    save_png(image, path)

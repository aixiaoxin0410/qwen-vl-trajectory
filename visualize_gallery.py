"""Code-generated geometry, rule, architecture and horizon visuals.

All trajectory values come from demo.build_demo(). Architecture nodes are a
schematic of the implemented model, not inference outputs or benchmark data.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from visuals import (
    BG,
    CARD,
    GRID,
    TEXT,
    MUTED,
    BLUE,
    GREEN,
    AMBER,
    card,
    font,
    label,
    save_png,
)

PURPLE = "#BFA9FF"
DIM = "#3D506B"


def arrow(draw, start, end, color=BLUE, width=4, head=12):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    delta = end - start
    length = np.linalg.norm(delta)
    if length < 1e-8:
        return
    direction = delta / length
    normal = np.asarray([-direction[1], direction[0]])
    draw.line([tuple(start), tuple(end)], fill=color, width=width)
    draw.polygon(
        [
            tuple(end),
            tuple(end - direction * head + normal * head * 0.5),
            tuple(end - direction * head - normal * head * 0.5),
        ],
        fill=color,
    )


def header(title, subtitle, eyebrow, size=(1600, 1040)):
    image = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(image)
    label(draw, (56, 32), eyebrow, 18, BLUE, bold=True)
    label(draw, (54, 77), title, 43, bold=True)
    label(draw, (57, 139), subtitle, 21, MUTED)
    return image, draw


def pill(draw, xy, text, color=BLUE):
    x, y = xy
    width = draw.textlength(text, font=font(16, True)) + 28
    draw.rounded_rectangle((x, y, x + width, y + 34), 9, fill="#233146")
    label(draw, (x + 14, y + 8), text, 16, color, bold=True)


def xy_grid(draw, bounds, xlim, ylim, xticks, yticks, xlabel, ylabel):
    left, top, right, bottom = bounds
    scale = min(
        (right - left) / (xlim[1] - xlim[0]), (bottom - top) / (ylim[1] - ylim[0])
    )
    plot_width = (xlim[1] - xlim[0]) * scale
    plot_height = (ylim[1] - ylim[0]) * scale
    x0 = left + (right - left - plot_width) / 2
    y0 = top + (bottom - top - plot_height) / 2

    def point(values):
        x, y = values[:2]
        return x0 + (x - xlim[0]) * scale, y0 + (ylim[1] - y) * scale

    for x in xticks:
        a, b = point((x, ylim[0])), point((x, ylim[1]))
        draw.line([a, b], fill=GRID, width=1)
        label(draw, (a[0], y0 + plot_height + 10), f"{x:g}", 15, MUTED, anchor="mt")
    for y in yticks:
        a, b = point((xlim[0], y)), point((xlim[1], y))
        draw.line([a, b], fill=GRID, width=1)
        label(draw, (x0 - 12, a[1]), f"{y:g}", 15, MUTED, anchor="rm")
    label(draw, (x0, y0 - 31), ylabel, 17, MUTED)
    label(
        draw,
        (x0 + plot_width / 2, y0 + plot_height + 41),
        xlabel,
        17,
        MUTED,
        anchor="mt",
    )
    return point


def curve(draw, point, points, color=BLUE, width=5, origin=None):
    values = ([origin] if origin is not None else []) + list(points)
    pixel_points = [point(p) for p in values]
    if len(pixel_points) > 1:
        draw.line(pixel_points, fill=color, width=width)
    for index, p in enumerate(pixel_points):
        x, y = p
        radius = 7 if index == 0 and origin is not None else 5
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=TEXT if radius == 7 else color,
        )
    return pixel_points


def coordinate_figure(result, path):
    case = result["cases"][0]
    world = np.asarray(
        [p["global_pose"]["translation"][:2] for p in case["future_ego_trajectory"]]
    )
    local = np.asarray(case["future_xy"])
    origin = np.asarray(case["current_global_pose"]["translation"][:2])
    current_q = case["current_global_pose"]["rotation"]
    heading = math.degrees(2 * math.atan2(current_q[3], current_q[0]))
    angle = math.radians(heading)
    image, draw = header(
        "One trajectory, two coordinate frames",
        "Subtract the current position, then rotate into the vehicle frame.",
        "01 / COORDINATE GEOMETRY",
    )
    pill(draw, (1260, 32), "SYNTHETIC POSES", AMBER)
    panels = [(56, 209, 772, 842), (828, 209, 1544, 842)]
    for bounds in panels:
        card(draw, bounds)
    label(draw, (85, 234), "GLOBAL FRAME", 26, BLUE, bold=True)
    label(
        draw,
        (85, 277),
        f"Current position ({origin[0]:.0f}, {origin[1]:.0f}) m  |  heading {heading:.0f} deg",
        19,
        MUTED,
    )
    label(draw, (858, 234), "CURRENT EGO FRAME", 26, GREEN, bold=True)
    label(draw, (858, 277), "Current position (0, 0) m  |  heading 0 deg", 19, MUTED)

    global_point = xy_grid(
        draw,
        (140, 350, 700, 722),
        (95, 120),
        (195, 220),
        range(95, 121, 5),
        range(195, 221, 5),
        "Global x (m)",
        "Global y (m)",
    )
    curve(draw, global_point, world, BLUE, origin=origin)
    # Local basis vectors in the global frame; lengths are visual guides in meters.
    basis_x = origin + np.asarray([math.cos(angle), math.sin(angle)]) * 6
    basis_y = origin + np.asarray([-math.sin(angle), math.cos(angle)]) * 6
    arrow(draw, global_point(origin), global_point(basis_x), BLUE)
    arrow(draw, global_point(origin), global_point(basis_y), GREEN)
    gx, gy = global_point(basis_x)
    label(draw, (gx + 13, gy + 10), "x forward", 17, BLUE)
    gx, gy = global_point(basis_y)
    label(draw, (gx - 6, gy - 22), "y left", 17, GREEN, anchor="mm")
    gx, gy = global_point(world[-1])
    label(draw, (gx + 13, gy - 12), "t = 3.0 s", 17, TEXT)

    ego_point = xy_grid(
        draw,
        (920, 350, 1480, 722),
        (-2, 22),
        (-2, 14),
        range(0, 21, 4),
        range(0, 13, 4),
        "Ego x forward (m)",
        "Ego y left (m)",
    )
    curve(draw, ego_point, local, GREEN, origin=(0, 0))
    arrow(draw, ego_point((0, 0)), ego_point((5, 0)), BLUE)
    arrow(draw, ego_point((0, 0)), ego_point((0, 5)), GREEN)
    ex, ey = ego_point(local[-1])
    label(
        draw,
        (ex - 5, ey - 29),
        f"({local[-1,0]:.2f}, {local[-1,1]:.2f}) m",
        18,
        GREEN,
        anchor="mm",
    )
    label(
        draw,
        (85, 794),
        f"Final global: ({world[-1,0]:.2f}, {world[-1,1]:.2f}) m",
        19,
        TEXT,
    )
    label(
        draw,
        (858, 794),
        f"Final ego: ({local[-1,0]:.2f}, {local[-1,1]:.2f}) m",
        19,
        TEXT,
    )

    card(draw, (56, 866, 1544, 978))
    label(draw, (86, 887), "TRANSFORM", 17, BLUE, bold=True)
    label(
        draw,
        (310, 886),
        "p_ego = transpose(R_current) @ (p_global - p_current)",
        28,
        TEXT,
        bold=True,
    )
    label(
        draw,
        (312, 930),
        "Same six samples, same geometry; only the coordinate reference changes.",
        19,
        MUTED,
    )
    label(
        draw,
        (58, 1000),
        "Computed by global_pose_to_current_ego() from the published synthetic pose JSON.",
        17,
        MUTED,
    )
    save_png(image, path)


def birdseye(
    draw, bounds, points, color=BLUE, active_t=None, yaw_deg=None, time_labels=False
):
    left, top, right, bottom = bounds
    scale = min((right - left) / 16, (bottom - top) / 20)
    center = (left + right) / 2

    def point(xy):
        return center - float(xy[1]) * scale, bottom - float(xy[0]) * scale

    for x in (0, 5, 10, 15, 20):
        y = point((x, 0))[1]
        draw.line([(point((x, 8))), (point((x, -8)))], fill=GRID, width=1)
        label(draw, (left - 10, y), str(x), 14, MUTED, anchor="rm")
    for y in (-8, -4, 0, 4, 8):
        px = point((0, y))[0]
        draw.line(
            [(px, bottom), (px, point((20, y))[1])],
            fill=DIM if y == 0 else GRID,
            width=1,
        )
        label(draw, (px, bottom + 9), str(y), 14, MUTED, anchor="mt")
    label(draw, (left, top - 29), "x forward (m)", 15, MUTED)
    label(
        draw, ((left + right) / 2, bottom + 35), "<  y left (m)", 15, MUTED, anchor="mt"
    )
    values = np.vstack([np.zeros((1, 2)), np.asarray(points, dtype=float)])
    if active_t is None:
        active = values
        sample_count = 6
    else:
        draw.line([point(p) for p in values], fill=DIM, width=3)
        sample_count = min(6, int(math.floor(active_t / 0.5 + 1e-8)))
        active = values[: sample_count + 1]
        if sample_count < 6:
            fraction = (active_t - 0.5 * sample_count) / 0.5
            partial = values[sample_count] + fraction * (
                values[sample_count + 1] - values[sample_count]
            )
            active = np.vstack([active, partial])
    if len(active) > 1:
        draw.line([point(p) for p in active], fill=color, width=5)
    for index, p in enumerate(values[1 : sample_count + 1], 1):
        x, y = point(p)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        if time_labels:
            label(draw, (x + 10, y), f"{index*.5:g}s", 13, MUTED, anchor="lm")
    start_x, start_y = point((0, 0))
    draw.ellipse((start_x - 6, start_y - 6, start_x + 6, start_y + 6), fill=TEXT)
    if active_t is not None:
        x, y = point(active[-1])
        radius = 10
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=color,
            outline=TEXT,
            width=2,
        )
    if yaw_deg is not None:
        end = np.asarray(point(active[-1]))
        angle = math.radians(yaw_deg)
        heading = np.asarray([-math.sin(angle), -math.cos(angle)]) * 42
        arrow(draw, end, end + heading, PURPLE, width=4, head=11)
    return point


def instruction_figure(result, path):
    cases = [result["cases"][0], result["cases"][3], result["cases"][4]]
    image, draw = header(
        "Accept useful intent. Abstain on ambiguity.",
        "Inspect motion, lateral displacement and heading together before keeping a weak label.",
        "02 / INSTRUCTION QUALITY",
        size=(1600, 1180),
    )
    pill(draw, (1260, 32), "RULE OUTPUT", AMBER)
    titles = ["CONSISTENT LEFT TURN", "LOW MOTION", "CONFLICTING SIGNALS"]
    for index, case in enumerate(cases):
        left = 56 + index * 500
        decision = case["instruction"]
        accepted = decision["code"] != "uncertain"
        color = GREEN if accepted else AMBER
        card(draw, (left, 211, left + 482, 956))
        label(draw, (left + 25, 237), titles[index], 23, color, bold=True)
        pill(
            draw,
            (left + 25, 280),
            f"KEEP / {decision['code'].upper()}" if accepted else "ABSTAIN / UNCERTAIN",
            color,
        )
        birdseye(
            draw,
            (left + 66, 376, left + 415, 691),
            case["future_xy"],
            BLUE,
            yaw_deg=decision["yaw_change_deg"],
        )
        tail_lateral = (
            0.0
            if abs(decision["terminal_lateral_m"]) < 0.005
            else decision["terminal_lateral_m"]
        )
        rows = [
            ("Net displacement", f"{decision['travel_m']:.2f} m"),
            ("Mean tail lateral", f"{tail_lateral:+.2f} m"),
            ("Final heading", f"{decision['yaw_change_deg']:+.0f} deg"),
        ]
        for row, (name, value) in enumerate(rows):
            label(draw, (left + 25, 777 + row * 38), name, 19, MUTED)
            label(
                draw,
                (left + 454, 777 + row * 38),
                value,
                21,
                TEXT,
                bold=True,
                anchor="ra",
            )
        reason = [
            "Lateral and heading agree.",
            "Less than 2.0 m of net travel.",
            "Leftward path, rightward heading.",
        ][index]
        label(draw, (left + 25, 915), reason, 18, color)
    draw.line([(60, 995), (111, 995)], fill=BLUE, width=5)
    label(draw, (125, 983), "Synthetic future positions", 19, MUTED)
    arrow(draw, (472, 998), (513, 981), PURPLE, width=3, head=10)
    label(draw, (530, 983), "Final relative heading", 19, MUTED)
    card(draw, (56, 1031, 1544, 1128))
    cfg = result["rules"]
    label(draw, (81, 1048), "RULE THRESHOLDS", 17, BLUE, bold=True)
    label(draw, (82, 1082), f"Net travel >= {cfg['min_travel_m']:.1f} m", 20, TEXT)
    label(
        draw,
        (485, 1082),
        f"Lateral signal >= {cfg['straight_lateral_m']:.1f} m",
        20,
        TEXT,
    )
    label(
        draw,
        (920, 1082),
        f"Heading signal >= {cfg['straight_yaw_deg']:.0f} deg",
        20,
        TEXT,
    )
    label(
        draw,
        (58, 1150),
        "Values and decisions are read directly from classify_instruction() outputs.",
        17,
        MUTED,
    )
    save_png(image, path)


def architecture_figure(path):
    image, draw = header(
        "From image + instruction to six waypoints",
        "A frozen multimodal backbone supplies memory to a compact, trainable trajectory head.",
        "03 / MODEL ARCHITECTURE",
        size=(1600, 940),
    )
    pill(draw, (1245, 32), "SCHEMATIC", PURPLE)
    boxes = [
        (56, 231, 339, 622),
        (400, 231, 765, 622),
        (826, 231, 1207, 622),
        (1268, 231, 1544, 622),
    ]
    for b in boxes:
        card(draw, b)
    for a, b in zip(boxes, boxes[1:]):
        arrow(draw, (a[2] + 11, 432), (b[0] - 13, 432), DIM, 3, 11)
    label(draw, (80, 255), "01 / INPUT", 22, BLUE, bold=True)
    draw.rounded_rectangle((81, 315, 314, 441), 12, fill="#23394C")
    draw.line([(92, 395), (302, 395)], fill="#506880", width=2)
    draw.polygon([(157, 362), (225, 362), (286, 429), (100, 429)], fill="#384E63")
    draw.line([(190, 368), (185, 430)], fill=AMBER, width=4)
    label(draw, (98, 330), "CAM_FRONT", 16, TEXT, bold=True)
    label(draw, (82, 462), "Current front image", 18, MUTED)
    draw.rounded_rectangle((81, 508, 314, 563), 10, fill="#213B3E")
    label(draw, (100, 524), '"Drive left"', 22, GREEN, bold=True)
    label(draw, (82, 583), "External or weak intent", 17, MUTED)

    label(draw, (426, 255), "02 / FROZEN BACKBONE", 22, BLUE, bold=True)
    label(draw, (426, 328), "Qwen2.5-VL", 32, TEXT, bold=True)
    label(draw, (428, 375), "3B Instruct", 22, MUTED)
    pill(draw, (428, 421), "NO GRADIENT UPDATE", BLUE)
    for row in range(2):
        for col in range(7):
            x = 429 + col * 42
            y = 488 + row * 29
            draw.rounded_rectangle(
                (x, y, x + 31, y + 17),
                4,
                fill=BLUE if (row + col) % 3 == 0 else "#365F7C",
            )
    label(draw, (428, 565), "last_hidden_state", 22, TEXT)
    label(draw, (428, 594), "Visual + text token memory", 16, MUTED)

    label(draw, (851, 255), "03 / TRAJECTORY HEAD", 22, GREEN, bold=True)
    label(draw, (851, 319), "6 learnable queries", 22, TEXT, bold=True)
    for i in range(6):
        x = 854 + i * 51
        draw.rounded_rectangle(
            (x, 363, x + 34, 397), 6, fill="#225447", outline=GREEN, width=1
        )
        label(draw, (x + 17, 370), str(i + 1), 16, GREEN, bold=True, anchor="ma")
    label(draw, (851, 436), "Transformer decoder", 24, TEXT, bold=True)
    label(draw, (851, 475), "2 layers / 8 heads / d = 512", 18, MUTED)
    draw.line([(851, 517), (1178, 517)], fill=GRID, width=1)
    label(draw, (851, 544), "Coordinate MLP", 24, GREEN, bold=True)
    label(draw, (851, 583), "Only this head is trained", 17, MUTED)

    label(draw, (1291, 255), "04 / OUTPUT", 22, AMBER, bold=True)
    label(draw, (1290, 330), "6 x 2", 56, TEXT, bold=True)
    label(draw, (1294, 413), "(x forward, y left)", 19, MUTED)
    label(draw, (1294, 452), "Meters / ego frame", 18, MUTED)
    for i in range(6):
        x = 1296 + (i % 3) * 73
        y = 512 + (i // 3) * 39
        label(draw, (x, y), f"{(i+1)*.5:.1f}s", 18, AMBER)
    label(draw, (1294, 592), "3.0-second horizon", 18, TEXT)

    card(draw, (56, 661, 1544, 850))
    label(draw, (82, 684), "SUPERVISION / TRAINING PATH", 19, PURPLE, bold=True)
    for x, large, small in [
        (82, "nuScenes future poses", "Global position + ego rotation"),
        (520, "Ego targets + weak intent", "Coordinate transform + label rules"),
        (1080, "Smooth L1 loss", "Optimize the trajectory head"),
    ]:
        label(draw, (x, 733), large, 24, TEXT, bold=True)
        label(draw, (x, 779), small, 18, MUTED)
    arrow(draw, (430, 762), (480, 762), PURPLE, 3, 10)
    arrow(draw, (988, 762), (1037, 762), PURPLE, 3, 10)
    label(
        draw,
        (58, 888),
        "Architecture schematic from trajectory_model.py and train_remote.py; generated without loading model weights.",
        18,
        MUTED,
    )
    save_png(image, path)


def horizon_frame(result, timestamp):
    image = Image.new("RGB", (1200, 800), BG)
    draw = ImageDraw.Draw(image)
    label(
        draw, (39, 25), "SYNTHETIC TRAJECTORIES / 3-SECOND HORIZON", 17, BLUE, bold=True
    )
    label(draw, (38, 62), "Six samples. Three motion patterns.", 34, TEXT, bold=True)
    label(
        draw,
        (40, 112),
        "Progressive reveal of the same pose sequences used by the rule demo.",
        18,
        MUTED,
    )
    for index, (case, color, title) in enumerate(
        zip(result["cases"][:3], [BLUE, GREEN, AMBER], ["LEFT", "STRAIGHT", "RIGHT"])
    ):
        left = 39 + index * 383
        card(draw, (left, 168, left + 357, 643), 16)
        label(draw, (left + 21, 188), title, 25, color, bold=True)
        birdseye(
            draw,
            (left + 48, 272, left + 311, 548),
            case["future_xy"],
            color,
            active_t=timestamp,
        )
        label(
            draw,
            (left + 22, 613),
            f"{min(6,int(timestamp/.5+1e-8))} / 6 samples revealed",
            17,
            MUTED,
        )
    # The animation interpolates between actual 0.5-second samples for playback.
    label(draw, (40, 675), f"t = {timestamp:0.1f} s", 27, TEXT, bold=True)
    x0, x1, y = 241, 1152, 695
    draw.rounded_rectangle((x0, y - 5, x1, y + 5), 5, fill=GRID)
    if timestamp > 0:
        draw.rounded_rectangle(
            (x0, y - 5, x0 + (x1 - x0) * timestamp / 3, y + 5), 5, fill=BLUE
        )
    for t in np.arange(0, 3.01, 0.5):
        x = x0 + (x1 - x0) * t / 3
        draw.ellipse(
            (x - 5, y - 5, x + 5, y + 5), fill=BLUE if t <= timestamp + 1e-8 else DIM
        )
        label(draw, (x, y + 15), f"{t:.1f}", 14, MUTED, anchor="mt")
    label(
        draw,
        (40, 763),
        "Linear interpolation is used for playback; the data contains six future points at 0.5 s intervals.",
        16,
        MUTED,
    )
    return image


def animation(result, path):
    timestamps = np.linspace(0, 3, 31)
    frames = [horizon_frame(result, float(t)) for t in timestamps]
    palette = frames[-1].convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [300] + [100] * 29 + [1000]
    indexed[0].save(
        path,
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        optimize=False,
        disposal=2,
    )
    return {
        "frames": len(frames),
        "horizon_s": 3.0,
        "sample_interval_s": 0.5,
        "playback_duration_ms": sum(durations),
        "interpolation": "linear between synthetic samples",
    }


def generate_gallery(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    coordinate_figure(result, output_dir / "coordinate_frames.png")
    instruction_figure(result, output_dir / "instruction_audit.png")
    architecture_figure(output_dir / "model_architecture.png")
    animation_info = animation(result, output_dir / "trajectory_horizon.gif")
    return {
        "artifacts": {
            "coordinate_frames.png": "synthetic_pose_coordinate_transform",
            "instruction_audit.png": "synthetic_pose_rule_outputs",
            "model_architecture.png": "architecture_schematic",
            "trajectory_horizon.gif": "synthetic_pose_animation",
        },
        "animation": animation_info,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "assets"
    )
    args = parser.parse_args()
    from demo import build_demo

    generated = generate_gallery(build_demo(), args.output_dir)
    for name in generated["artifacts"]:
        print(args.output_dir / name)


if __name__ == "__main__":
    main()

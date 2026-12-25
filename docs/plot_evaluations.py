"""Build the README figures from aggregate results using the standard library."""
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parent
RESULTS = DOCS.parent / "results/m8-full"
MINT, BLUE, DIM, GOLD = "#5be0bb", "#9fcfff", "#b2c5da", "#ffd277"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def text(x, y, label, size=19, color="#f4f8fc", anchor="start", bold=False):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" font-weight="{700 if bold else 400}">{label}</text>')


def box(x, y, width, height, color, radius=5):
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'rx="{radius}" fill="{color}"/>')


MOTION = """<style>
@media (prefers-reduced-motion:no-preference) {
 .bar {transform-box:fill-box;transform-origin:left center;animation:draw 8s ease-in-out infinite;animation-delay:var(--delay)}
 .reverse {transform-origin:right center}
 .cell {animation:focus 8s ease-in-out infinite;animation-delay:var(--delay)}
}
@keyframes draw {
 0% {transform:scaleX(.04);opacity:.45}
 14%,92% {transform:scaleX(1);opacity:1}
 100% {transform:scaleX(.04);opacity:.45}
}
@keyframes focus {
 0%,24%,100% {stroke:transparent;stroke-width:0}
 5%,19% {stroke:#8dffe1;stroke-width:2.5}
}
</style>"""


def animate(rect, index, kind="bar"):
    delay = (2 if kind == "cell" else 0.18) * index
    return rect.replace("<rect ", f'<rect class="{kind}" style="--delay:{delay:.2f}s" ')


def save(name, title, caption, height, shapes):
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
        f'viewBox="0 0 1000 {height}" role="img" aria-labelledby="title">',
        f'<title id="title">{title}. {caption}</title>',
        MOTION,
        box(0, 0, 1000, height, "#101d2c", 18),
        '<g font-family="DejaVu Sans, sans-serif">',
        text(36, 45, title, 26, bold=True), text(36, 78, caption, 18, DIM),
        *shapes, "</g></svg>",
    ]
    (DOCS / "assets" / "charts" / f"{name}.svg").write_text("\n".join(parts) + "\n")


def recovery():
    # Earlier columns are transcribed from the matched evaluation table.
    paired = read("paired")
    rows = [
        ("Stateful", "stateful", 10, 94), ("Arguments", "arguments", 4, 96),
        ("Verification", "verification", 72, 96), ("Workflow", "workflow", 85, 56),
        ("Decision", "decision", 21, 91),
    ]
    shapes = []
    totals = [0] * 4
    for i, stage in enumerate(["Base", "SFT v3", "+ DPO", "+ GRPO"]):
        shapes.append(text(330 + 178*i, 123, stage, 19, DIM, "middle", True))
    for j, (label, key, base, sft) in enumerate(rows):
        y = 138 + 50*j
        shapes.append(text(36, y+28, label))
        row = paired[key]
        for i, v in enumerate([base, sft, row["dpo"], row["grpo"]]):
            totals[i] += v
            color = ["#283849", "#305370", "#226b75", "#16796d", "#106955"][sum(
                v >= t for t in (24, 48, 72, 90))]
            shapes.extend([animate(box(247+i*178, y, 166, 42, color), i, "cell"),
                           text(330+i*178, y+28, v, 21, "#fff", "middle", True)])
    assert totals == [192, 433, 450, 458]
    save("pools", "Recovery by task", "Strict passes out of 96 per row. Greener cells indicate more passes.", 411, shapes)


def overall():
    shapes = []
    for i, (name, value, color) in enumerate(zip(
            ["Base", "SFT v3", "+ DPO", "+ GRPO"], [192, 433, 450, 458], [DIM, BLUE, BLUE, MINT])):
        y = 110 + 48*i
        shapes.extend([text(36, y+21, name), box(170, y, 680, 26, "#293f55"),
                       animate(box(170, y, round(value*680/480, 2), 26, color), i),
                       text(950, y+21, value, 20, color, "end", True)])
    save("recovery", "Tool recovery", "Strict passes out of 480 matched trials.", 320, shapes)


def transfer():
    data = read("transfer")
    shapes = []
    for i, (key, label) in enumerate([("timeout_before", "Before reservation"),
                                       ("timeout_after", "After reservation")]):
        x = 36 + i*482
        group = data[key]
        assert group["n"] == 48
        shapes.append(text(x, 129, label, 21, bold=True))
        for j, (stage, v, color) in enumerate(zip(
                ["SFT v3", "+ DPO", "+ GRPO"], group["passed"], [DIM, BLUE, MINT])):
            y = 156 + j*48
            shapes.extend([text(x, y+20, stage, 18), box(x+98, y, 264, 24, "#293f55"),
                           animate(box(x+98, y, v*5.5, 24, color), j), text(x+378, y+20, f"{v}/48", 18, color)])
        shapes.append(text(x, 334, f"+{group['fixed']} passes over DPO", 19, MINT, bold=True))
    save("timeouts", "Transfer under timeouts", "When did the timeout occur? Each group contains 48 trials.", 365, shapes)


def bfcl():
    # Base counts from the original five-category BFCL audit.
    original = read("bfcl-base")["by_category"]
    keys = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
    groups = read("compare_report")["by_category"]
    base = [original[k]["correct"] for k in keys]
    final = [groups[k]["correct"] for k in keys]
    assert sum(base) == 435 and sum(final) == 432
    shapes = [box(552, 110, 2, 222, "#68809c", 0), text(552, 109, "0", 16, DIM, "middle")]
    for j, label in enumerate(["Simple Python", "Multiple", "Parallel", "Parallel multiple", "Irrelevance"]):
        delta = final[j] - base[j]
        y = 120 + 43*j
        color = MINT if delta > 0 else GOLD if delta else DIM
        shapes.extend([text(36, y+19, label), animate(box(553 + min(delta, 0)*20, y, abs(delta)*20, 23, color), j,
                               "bar reverse" if delta < 0 else "bar"),
                       text(553 + delta*20 + (10 if delta >= 0 else -10), y+19, f"{delta:+}" if delta else "0", 19,
                            color, "start" if delta >= 0 else "end", True),
                       text(962, y+19, f"{base[j]} → {final[j]}", 19, DIM, "end")])
    save("bfcl", "Function calling versus the base model",
         "Change in passes per 100 cases. Counts on the right show base → release.", 358, shapes)


if __name__ == "__main__":
    recovery()
    overall()
    transfer()
    bfcl()

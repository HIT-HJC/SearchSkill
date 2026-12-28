"""Generate the 3B GRPO comparison with the seven-benchmark figure's palette."""

import json
from pathlib import Path
from statistics import mean

from plot_self_evolved_results import DATASETS as SOURCE_DATASETS
from plot_self_evolved_results import METHODS, PANELS, svg_patterns, svg_text


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "reinforcement_learning/skill_grpo/results/toolstar.json"
DATASETS = ["HotpotQA", "2Wiki", "MuSiQue", "Bamboogle", "NQ", "TriviaQA", "PopQA", "Avg."]
LABELS = [
    "Search-R1-Instruct (GRPO)",
    "SearchSkill, self-generated skills",
    "SearchSkill, GPT-5.4 skills",
    "SearchSkill, self-generated skills + skill-framework RL",
]
LEFT, RIGHT, TOP, BOTTOM = 62, 1100, 110, 365
GROUP_WIDTH = 124
AVG_START = LEFT + GROUP_WIDTH * (len(DATASETS) - 1)


def scores():
    panel = next(p for p in PANELS if p["title"] == "3B Models")
    previous = {m["name"]: dict(zip(SOURCE_DATASETS, row)) for m, row in zip(METHODS, panel["values"])}
    rows = []
    for method in (
        "SearchR1-Instruct (GRPO)",
        "SearchSkill (Self-Evolved)",
        "SearchSkill (GPT-5.4 writes skills)",
    ):
        row = [previous[method][name] for name in DATASETS[:-1]]
        if round(mean(row), 2) != previous[method]["Avg."]:
            raise ValueError(f"Inconsistent macro EM for {method}")
        rows.append(row)

    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    checkpoint = next(item for item in data["checkpoints"] if item["step"] == 400)
    row = [checkpoint["datasets"][name.lower()]["em"] for name in DATASETS[:-1]]
    if round(mean(row), 4) != checkpoint["macro_em"]:
        raise ValueError("Inconsistent macro EM at step 400")
    rows.append(row)
    return [row + [mean(row)] for row in rows]


def bar(x, y, width, height, style):
    rect = f'<rect x="{x:.1f}" y="{y:.1f}" width="{width}" height="{height:.1f}"'
    yield f'{rect} fill="{style["fill"]}" stroke="#315F70" stroke-width="0.75"/>'
    if style["pattern"]:
        yield f'{rect} fill="url(#{style["pattern"]})"/>'


def build_svg():
    values = scores()
    title = "3B-Instruct Results on Seven QA Benchmarks"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="410" viewBox="0 0 1120 410">',
        f"<title>{title}</title>",
        "<desc>Macro EM across seven benchmarks. "
        + ", ".join(f"{name} {row[-1]:.2f}%" for name, row in zip(LABELS, values))
        + ".</desc>",
        *svg_patterns(),
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(560, 30, title, anchor="middle", size=24, weight=700),
        f'<rect x="{AVG_START}" y="{TOP}" width="{RIGHT - AVG_START}" height="289" fill="#EDF5F7"/>',
    ]
    for i, (label, style) in enumerate(zip(LABELS, METHODS)):
        x, y = 225 + 285 * (i % 2), 49 + 27 * (i // 2)
        lines.extend(bar(x, y, 23, 13, style))
        lines.append(svg_text(x + 31, y + 12, label, size=16))

    scale = (BOTTOM - TOP) / 70
    for tick in (0, 20, 40, 60):
        y = BOTTOM - tick * scale
        lines.append(f'<path d="M{LEFT},{y:.1f} H{RIGHT}" stroke="#cfcfcf" stroke-dasharray="4 4"/>')
        lines.append(svg_text(LEFT - 10, f"{y + 5:.1f}", tick, anchor="end", size=15))
    lines.append(f'<path d="M{LEFT},{TOP} V{BOTTOM} H{RIGHT}" fill="none" stroke="#222"/>')
    lines.append('<g transform="translate(20 238) rotate(-90)">')
    lines.append(svg_text(0, 0, "EM (%)", anchor="middle", size=17, weight=700))
    lines.append("</g>")

    for i, name in enumerate(DATASETS):
        avg = i == len(DATASETS) - 1
        center = (AVG_START + RIGHT) / 2 if avg else LEFT + (i + 0.5) * GROUP_WIDTH
        width, spacing = (28, 38) if avg else (22, 27)
        for j, (style, row) in enumerate(zip(METHODS, values)):
            x = center + (j - 1.5) * spacing
            height = row[i] * scale
            y = BOTTOM - height
            lines.extend(bar(x - width / 2, y, width, height, style))
            # Keep horizontal gridlines out of the value labels.
            lines.append(
                f'<rect x="{x - spacing / 2}" y="{y - 18:.1f}" width="{spacing}" height="15" '
                f'fill="{"#EDF5F7" if avg else "white"}"/>'
            )
            lines.append(svg_text(
                x, f"{y - 6:.1f}", f"{row[i]:.2f}" if avg else f"{row[i]:.1f}",
                anchor="middle", size=14 if avg else 13,
                weight=700 if j == 3 else 400, fill="#174D61" if j == 3 else "#315F70",
            ))
        lines.append(svg_text(center, BOTTOM + 25, name, anchor="middle", size=16, weight=700 if avg else 400))
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (HERE / "skill_grpo_3b_results.svg").write_text(build_svg(), encoding="utf-8", newline="\n")

from pathlib import Path


METHODS = [
    {
        "name": "ZeroSearch (GRPO)",
        "fill": "#C8DDE1",
        "pattern": None,
        "label": "#5F858D",
    },
    {
        "name": "SearchR1-Instruct (GRPO)",
        "fill": "#A9CBD4",
        "pattern": "diag",
        "label": "#4F7D8D",
    },
    {
        "name": "SearchSkill (GPT-5.4 writes skills)",
        "fill": "#7FB2C4",
        "pattern": "cross",
        "label": "#2F7891",
    },
    {
        "name": "SearchSkill (Self-Evolved)",
        "fill": "#2F7891",
        "pattern": None,
        "label": "#174D61",
    },
]

DATASETS = [
    "NQ",
    "TriviaQA",
    "PopQA",
    "HotpotQA",
    "2Wiki",
    "MuSiQue",
    "Bamboogle",
    "Avg.",
]

PANELS = [
    {
        "title": "7B Models",
        "top": 108,
        "bottom": 312,
        "title_y": 91,
        "label_y": 338,
        "values": [
            [36.70, 58.90, 47.30, 29.00, 31.00, 7.50, 22.40, 33.26],
            [39.66, 60.51, 41.09, 40.00, 37.50, 16.00, 36.00, 38.68],
            [41.60, 61.04, 51.40, 43.00, 44.50, 15.50, 38.40, 42.21],
            [38.00, 59.20, 47.40, 39.50, 40.00, 12.50, 31.20, 38.26],
        ],
    },
    {
        "title": "3B Models",
        "top": 402,
        "bottom": 606,
        "title_y": 385,
        "label_y": 632,
        "values": [
            [38.60, 57.50, 44.90, 26.00, 30.00, 6.50, 16.00, 31.36],
            [33.60, 56.00, 43.90, 29.00, 31.00, 10.50, 28.00, 33.14],
            [37.50, 54.30, 46.60, 35.50, 41.50, 16.00, 27.20, 36.94],
            [35.80, 53.90, 43.90, 39.50, 35.50, 11.50, 24.00, 34.87],
        ],
    },
]

WIDTH = 1080
HEIGHT = 650
LEFT = 72
RIGHT = 1060
MAX_Y = 70
BAR_WIDTH = 20
BAR_GAP = 3


def svg_text(x, y, text, *, anchor="start", size=13, weight=400, fill="#222"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        'font-family="Times New Roman, DejaVu Serif, serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{text}</text>'
    )


def svg_patterns():
    return [
        "  <defs>",
        '    <pattern id="diag" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)">',
        '      <rect width="7" height="7" fill="transparent"/>',
        '      <line x1="0" y1="0" x2="0" y2="7" stroke="#315F70" stroke-width="1.15" opacity="0.60"/>',
        "    </pattern>",
        '    <pattern id="cross" patternUnits="userSpaceOnUse" width="7" height="7">',
        '      <rect width="7" height="7" fill="transparent"/>',
        '      <path d="M0,0 L7,7 M7,0 L0,7" stroke="#174D61" stroke-width="0.9" opacity="0.58"/>',
        "    </pattern>",
        "  </defs>",
    ]


def build_svg():
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}">',
        "  <title>SearchSkill results on seven QA benchmarks</title>",
        "  <desc>Two panels compare ZeroSearch, SearchR1-Instruct, SearchSkill with GPT-5.4-written skills, and self-evolved SearchSkill at 7B and 3B scales on three single-hop and four multi-hop benchmarks, followed by the seven-task macro average.</desc>",
        *svg_patterns(),
        '  <rect width="100%" height="100%" fill="white"/>',
        "  " + svg_text(540, 28, "SearchSkill: Seven-Benchmark Results", anchor="middle", size=23, weight=700),
    ]

    legend_widths = [175, 225, 290, 225]
    legend_x = (WIDTH - sum(legend_widths)) / 2
    for method, item_width in zip(METHODS, legend_widths):
        lines.append(
            f'  <rect x="{legend_x:.1f}" y="45" width="23" height="12" rx="1" '
            f'fill="{method["fill"]}" stroke="#315F70" stroke-width="0.8"/>'
        )
        if method["pattern"]:
            lines.append(
                f'  <rect x="{legend_x:.1f}" y="45" width="23" height="12" rx="1" '
                f'fill="url(#{method["pattern"]})"/>'
            )
        lines.append("  " + svg_text(f"{legend_x + 30:.1f}", 56, method["name"], size=13))
        legend_x += item_width

    plot_width = RIGHT - LEFT
    group_step = plot_width / len(DATASETS)
    group_width = len(METHODS) * BAR_WIDTH + (len(METHODS) - 1) * BAR_GAP

    for panel in PANELS:
        lines.append(
            "  "
            + svg_text(
                540,
                panel["title_y"],
                panel["title"],
                anchor="middle",
                size=19,
                weight=700,
            )
        )
        plot_height = panel["bottom"] - panel["top"]
        for tick in [0, 20, 40, 60]:
            y = panel["bottom"] - tick / MAX_Y * plot_height
            lines.append(
                f'  <line x1="{LEFT}" x2="{RIGHT}" y1="{y:.1f}" y2="{y:.1f}" '
                'stroke="#cfcfcf" stroke-width="0.8" stroke-dasharray="4 4"/>'
            )
            lines.append("  " + svg_text(LEFT - 11, f"{y + 4:.1f}", str(tick), anchor="end", size=12))

        lines.extend(
            [
                f'  <line x1="{LEFT}" y1="{panel["top"]}" x2="{LEFT}" y2="{panel["bottom"]}" stroke="#222" stroke-width="1"/>',
                f'  <line x1="{LEFT}" y1="{panel["bottom"]}" x2="{RIGHT}" y2="{panel["bottom"]}" stroke="#222" stroke-width="1"/>',
                f'  <text x="19" y="{(panel["top"] + panel["bottom"]) / 2:.1f}" '
                f'transform="rotate(-90 19 {(panel["top"] + panel["bottom"]) / 2:.1f})" '
                'text-anchor="middle" font-family="Times New Roman, DejaVu Serif, serif" '
                'font-size="16" font-weight="700">EM (%)</text>',
            ]
        )

        for dataset_index, dataset in enumerate(DATASETS):
            center_x = LEFT + group_step * (dataset_index + 0.5)
            first_x = center_x - group_width / 2
            for method_index, method in enumerate(METHODS):
                value = panel["values"][method_index][dataset_index]
                bar_height = value / MAX_Y * plot_height
                y = panel["bottom"] - bar_height
                x = first_x + method_index * (BAR_WIDTH + BAR_GAP)
                lines.append(
                    f'  <rect x="{x:.1f}" y="{y:.1f}" width="{BAR_WIDTH}" height="{bar_height:.1f}" '
                    f'fill="{method["fill"]}" stroke="#315F70" stroke-width="0.75"/>'
                )
                if method["pattern"]:
                    lines.append(
                        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{BAR_WIDTH}" height="{bar_height:.1f}" '
                        f'fill="url(#{method["pattern"]})"/>'
                    )
                lines.append(
                    "  "
                    + svg_text(
                        f"{x + BAR_WIDTH / 2:.1f}",
                        f"{max(panel['top'] + 9, y - 4):.1f}",
                        f"{value:.1f}",
                        anchor="middle",
                        size=9.5,
                        weight=700 if method_index == 3 else 400,
                        fill=method["label"],
                    )
                )

            lines.append(
                "  "
                + svg_text(
                    f"{center_x:.1f}",
                    panel["label_y"],
                    dataset,
                    anchor="middle",
                    size=12 if dataset == "Bamboogle" else 13,
                )
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    output = Path(__file__).with_name("self_evolved_seven_benchmark_results.svg")
    output.write_text(build_svg(), encoding="utf-8")

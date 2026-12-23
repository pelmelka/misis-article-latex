"""Reproduce the geometry-only reading-order benchmark (Python 3.10+)."""

import csv
import json
import random
from itertools import combinations
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
SEED = 231223
PAGES_PER_LAYOUT = 80
LAYOUTS = {
    "plain": 0,
    "one_insert": 1,
    "two_inserts": 2,
    "offset_gutter": 1,
    "overlap": 1,
}


def generate_page(rng, layout, number):
    """Generate an ordered semantic layout, then shuffle the input blocks."""
    blocks = []

    def add(x0, y0, x1, y1):
        bounds = [round(coord, 4) for coord in (x0, y0, x1, y1)]
        blocks.append(dict(zip(("id", "x0", "y0", "x1", "y1"),
                               (len(blocks) + 1, *bounds))))

    add(.08, .045, .92, .075)
    cuts = LAYOUTS[layout]
    gap = rng.uniform(.465, .535)
    if layout == "offset_gutter":
        shift = rng.choice((-1, 1)) * rng.uniform(.095, .15)
        gap = .5 + shift
    half_gutter = rng.uniform(.018, .035)
    band_height = .81 / (cuts + 1)

    for band in range(cuts + 1):
        top = .115 + band * band_height
        bottom = top + band_height - (.075 if band < cuts else .035)
        for left, right in ((.08, gap - half_gutter), (gap + half_gutter, .92)):
            count = rng.randint(2, 5)
            pitch = (bottom - top) / count
            for row in range(count):
                y0 = top + pitch * (row + rng.uniform(0, .34))
                height = pitch * rng.uniform(.42, .62)
                x0 = left + rng.uniform(0, .012)
                x1 = right - rng.uniform(0, .026)
                if layout == "overlap" and band < cuts and row == count - 1:
                    y0 = bottom - height
                    height += rng.uniform(.018, .042)
                add(x0, y0, x1, y0 + height)

        if band < cuts:
            if layout == "offset_gutter":
                # Short insert centered on the shifted gutter.
                half_width = rng.uniform(.052, .10)
                x0, x1 = gap - half_width, gap + half_width
            else:
                x0, x1 = rng.uniform(.08, .22), rng.uniform(.78, .92)
            add(x0, bottom + .013, x1, bottom + .047)

    expected = [block["id"] for block in blocks]
    # Randomized IDs prevent the method from recovering labels by sorting IDs.
    shuffled_ids = expected.copy()
    rng.shuffle(shuffled_ids)
    for block, identifier in zip(blocks, shuffled_ids):
        block["id"] = identifier
    rng.shuffle(blocks)
    return {"page": number, "layout": layout, "blocks": blocks,
            "expected_order": shuffled_ids}


def by_position(block):
    return block["y0"], block["x0"], block["id"]


def x_center(block):
    return (block["x0"] + block["x1"]) / 2


def rows(blocks):
    return sorted(blocks, key=by_position)


def read_columns(blocks, axis):
    return sorted(blocks, key=lambda block: (x_center(block) >= axis, *by_position(block)))


def fixed_columns(blocks):
    ordered = rows(blocks)
    first, *rest = ordered
    if first["x0"] < .5 < first["x1"]:
        return [first, *read_columns(rest, .5)]
    return read_columns(ordered, .5)


def overlap_y(a, b):
    return min(a["y1"], b["y1"]) > max(a["y0"], b["y0"])


def gutter_axis(blocks):
    side_by_side = set()
    for a, b in combinations(blocks, 2):
        disjoint_x = a["x1"] <= b["x0"] or b["x1"] <= a["x0"]
        if disjoint_x and overlap_y(a, b):
            side_by_side.update((a["id"], b["id"]))
    candidates = sorted((block for block in blocks if block["id"] in side_by_side),
                        key=x_center)
    if len(candidates) < 2:
        return .5
    split = max(range(1, len(candidates)),
                key=lambda i: x_center(candidates[i]) - x_center(candidates[i - 1]))
    left = median(block["x1"] for block in candidates[:split])
    right = median(block["x0"] for block in candidates[split:])
    return (left + right) / 2


def bands(blocks, axis):
    separators = [
        block for block in rows(blocks)
        if block["x0"] + .015 <= axis <= block["x1"] - .015
        and not any(other is not block and overlap_y(block, other) for other in blocks)
    ]
    separator_ids = {block["id"] for block in separators}
    remaining = [block for block in rows(blocks) if block["id"] not in separator_ids]
    output = []
    start = 0
    for separator in separators:
        end = start
        while end < len(remaining) and remaining[end]["y1"] <= separator["y0"]:
            end += 1
        output.extend(read_columns(remaining[start:end], axis))
        output.append(separator)
        start = end
    output.extend(read_columns(remaining[start:], axis))
    return output


METHODS = {
    "rows": rows,
    "columns": fixed_columns,
    "bands_fixed": lambda blocks: bands(blocks, .5),
    "bands_adaptive": lambda blocks: bands(blocks, gutter_axis(blocks)),
}


def evaluate(page, method):
    output = [block["id"] for block in method(page["blocks"])]
    expected = page["expected_order"]
    if len(output) != len(expected) or set(output) != set(expected):
        raise ValueError(f"Invalid permutation on page {page['page']}")
    rank = {identifier: index for index, identifier in enumerate(output)}
    pairs = list(combinations(expected, 2))
    errors = sum(rank[a] > rank[b] for a, b in pairs)
    return errors / len(pairs), int(errors == 0)


def main():
    rng = random.Random(SEED)
    pages = []
    for layout in LAYOUTS:
        for _ in range(PAGES_PER_LAYOUT):
            pages.append(generate_page(rng, layout, len(pages) + 1))

    data_path = ROOT / "dataset.jsonl"
    with data_path.open("w", encoding="utf-8", newline="\n") as file:
        for page in pages:
            file.write(json.dumps(page, separators=(",", ":")) + "\n")
    with data_path.open(encoding="utf-8") as file:
        pages = [json.loads(line) for line in file]

    with (ROOT / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("layout", "method", "pages", "mean_inversion_pct", "exact_pages_pct"))
        for layout in (*LAYOUTS, "all"):
            subset = [p for p in pages if layout == "all" or p["layout"] == layout]
            for name, method in METHODS.items():
                errors, exact = zip(*(evaluate(page, method) for page in subset))
                writer.writerow((layout, name, len(subset),
                                 f"{100 * mean(errors):.4f}", f"{100 * mean(exact):.2f}"))


if __name__ == "__main__":
    main()

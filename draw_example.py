"""Draw one page from the dataset, with and without gutter adaptation."""

import json

from PIL import Image, ImageDraw, ImageFont

from experiment import ROOT, bands, evaluate, gutter_axis


def main():
    with (ROOT / "dataset.jsonl").open(encoding="utf-8") as file:
        pages = [json.loads(line) for line in file]
    page = next(page for page in pages
                if page["layout"] == "offset_gutter"
                and evaluate(page, lambda blocks: bands(blocks, .5))[0] > .07
                and len(page["blocks"]) < 13)
    blocks = page["blocks"]
    img = Image.new("RGB", (880, 602), "white")
    draw = ImageDraw.Draw(img)
    regular = ImageFont.load_default(size=24)
    bold = ImageFont.load_default(size=34)
    ink, gray = "#111111", "#595959"
    adaptive = gutter_axis(blocks)
    for label, x, axis in (("A", 52, .5), ("B", 488, adaptive)):
        y, width, height = 68, 340, 482
        draw.text((x + width / 2, 34), label, font=bold, fill=ink, anchor="mm")
        draw.rectangle((x, y, x + width, y + height), outline=ink, width=3)
        ranks = {block["id"]: i for i, block in enumerate(bands(blocks, axis), start=1)}
        axis_x = x + width * axis
        for mark in range(y, y + height, 17):
            draw.line((axis_x, mark, axis_x, min(mark + 7, y + height)), fill=gray, width=3)
        for block in blocks:
            x0, x1 = x + width * block["x0"], x + width * block["x1"]
            y0, y1 = y + height * block["y0"], y + height * block["y1"]
            spans_gutter = block["x0"] < adaptive < block["x1"]
            is_title = block["y0"] < .1
            fill = "#f4f4f4" if not (spans_gutter or is_title) else "#b8b8b8"
            draw.rectangle((x0, y0, x1, y1), fill=fill, outline=ink, width=2)
            draw.text(((x0 + x1) / 2, (y0 + y1) / 2), str(ranks[block["id"]]),
                      fill=ink, font=regular, anchor="mm")
        draw.text((x + width / 2, 575), f"x = {axis:.2f}", fill=ink,
                  font=regular, anchor="mm")
    img.save(ROOT / "reading-order.png")
    print(f"Illustrated page: {page['page']}; adaptive gutter: {adaptive:.4f}")


if __name__ == "__main__":
    main()

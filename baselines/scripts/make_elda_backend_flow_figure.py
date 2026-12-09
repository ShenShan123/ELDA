#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


ROOT = Path("/path/to/workspace")
DESIGN = "sc100c32_082_v61_u50"
FLOW = ROOT / "openroad/OpenROAD-flow-scripts/flow"
REPORT = FLOW / f"reports/nangate45/{DESIGN}/sc100"
RESULT = FLOW / f"results/nangate45/{DESIGN}/sc100"
OUT = (
    ROOT
    / "eda_synthesis_baselines/reports/final_baseline/phase10_7_full_design_case_study"
    / "elda_backend_flow_figure"
)


def render_gds(gds: Path, out_png: Path) -> bool:
    if out_png.exists():
        return True
    script = r'''
import pya

gds = r"__GDS__"
out = r"__OUT__"

view = pya.LayoutView()
view.load_layout(gds, 0)
view.max_hier()
view.zoom_fit()
view.save_image(out, 1400, 1400)
'''.replace("__GDS__", str(gds)).replace("__OUT__", str(out_png))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
        script_path = Path(handle.name)
        handle.write(script)
    try:
        subprocess.run(
            ["klayout", "-zz", "-r", str(script_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception as exc:
        print(f"[warn] KLayout GDS render failed: {exc}")
        return False
    finally:
        script_path.unlink(missing_ok=True)
    return out_png.exists()


def fit_rgb(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (255, 255, 255))
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def fit_image(path: Path, size: tuple[int, int]) -> Image.Image:
    return fit_rgb(Image.open(path), size)


def crop_non_background(image: Image.Image, threshold: int = 8, pad: int = 18) -> Image.Image:
    gray = image.convert("L")
    mask = gray.point(lambda p: 255 if p > threshold else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return image
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(image.width, bbox[2] + pad)
    bottom = min(image.height, bbox[3] + pad)
    return image.crop((left, top, right, bottom))


def high_contrast_layout(path: Path, size: tuple[int, int], threshold: int = 18, dilate: int = 3) -> Image.Image:
    image = crop_non_background(Image.open(path).convert("RGB"), threshold=threshold, pad=24)
    gray = image.convert("L")
    mask = gray.point(lambda p: 255 if p > threshold else 0)
    if dilate > 1:
        mask = mask.filter(ImageFilter.MaxFilter(dilate))
    layout = Image.new("RGB", image.size, (255, 255, 255))
    layout.paste(Image.new("RGB", image.size, (0, 0, 0)), mask=mask)
    return fit_rgb(layout, size)


def enhanced_color(path: Path, size: tuple[int, int]) -> Image.Image:
    image = crop_non_background(Image.open(path).convert("RGB"), threshold=8, pad=24)
    image = ImageOps.autocontrast(image, cutoff=0.2)
    return fit_rgb(image, size)


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
    except Exception:
        font = ImageFont.load_default()
    x, y = xy
    margin = 12
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle(
        (
            bbox[0] - margin,
            bbox[1] - margin,
            bbox[2] + margin,
            bbox[3] + margin,
        ),
        fill=(255, 255, 255),
        outline=(30, 30, 30),
        width=2,
    )
    draw.text((x, y), text, font=font, fill=(0, 0, 0))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gds_png = OUT / f"{DESIGN}_gds_klayout.png"
    gds_ok = render_gds(RESULT / "6_final.gds", gds_png)
    panels = [
        ("Placement", REPORT / "final_placement.webp.png"),
        ("CTS / clocks", REPORT / "final_clocks.webp.png"),
        ("Routing", REPORT / "final_routing.webp.png"),
        (
            "Final GDS (KLayout)" if gds_ok else "Final GDS proxy",
            gds_png if gds_ok else REPORT / "final_all.webp.png",
        ),
    ]
    clean_panel_size = (1400, 1400)
    clean_panels = [
        ("placement", high_contrast_layout(REPORT / "final_placement.webp.png", clean_panel_size)),
        ("clock_cells", high_contrast_layout(REPORT / "final_clocks.webp.png", clean_panel_size, threshold=14, dilate=5)),
        ("routing", enhanced_color(REPORT / "final_routing.webp.png", clean_panel_size)),
        ("gds", enhanced_color(gds_png if gds_ok else REPORT / "final_all.webp.png", clean_panel_size)),
    ]
    clean_paths: list[Path] = []
    for name, image in clean_panels:
        out = OUT / f"{DESIGN}_{name}_clean.png"
        image.save(out)
        clean_paths.append(out)

    small_size = (900, 900)
    small_images = [fit_rgb(image.copy(), small_size) for _, image in clean_panels]
    clean_gutter = 24
    clean_width = small_size[0] * 2 + clean_gutter * 3
    clean_height = small_size[1] * 2 + clean_gutter * 3
    clean_figure = Image.new("RGB", (clean_width, clean_height), (255, 255, 255))
    clean_positions = [
        (clean_gutter, clean_gutter),
        (clean_gutter * 2 + small_size[0], clean_gutter),
        (clean_gutter, clean_gutter * 2 + small_size[1]),
        (clean_gutter * 2 + small_size[0], clean_gutter * 2 + small_size[1]),
    ]
    clean_draw = ImageDraw.Draw(clean_figure)
    for image, pos in zip(small_images, clean_positions):
        clean_figure.paste(image, pos)
        x, y = pos
        clean_draw.rectangle((x, y, x + small_size[0], y + small_size[1]), outline=(0, 0, 0), width=2)
    clean_png = OUT / f"{DESIGN}_backend_flow_2x2_clean.png"
    clean_pdf = OUT / f"{DESIGN}_backend_flow_2x2_clean.pdf"
    clean_figure.save(clean_png)
    clean_figure.save(clean_pdf)

    strip_size = (520, 520)
    strip_images = [fit_rgb(image.copy(), strip_size) for _, image in clean_panels]
    strip_gutter = 18
    strip_width = strip_size[0] * 4 + strip_gutter * 5
    strip_height = strip_size[1] + strip_gutter * 2
    strip = Image.new("RGB", (strip_width, strip_height), (255, 255, 255))
    strip_draw = ImageDraw.Draw(strip)
    for idx, image in enumerate(strip_images):
        x = strip_gutter + idx * (strip_size[0] + strip_gutter)
        y = strip_gutter
        strip.paste(image, (x, y))
        strip_draw.rectangle((x, y, x + strip_size[0], y + strip_size[1]), outline=(0, 0, 0), width=2)
    strip_png = OUT / f"{DESIGN}_backend_flow_strip_clean.png"
    strip_pdf = OUT / f"{DESIGN}_backend_flow_strip_clean.pdf"
    strip.save(strip_png)
    strip.save(strip_pdf)

    panel_size = (900, 900)
    gutter = 36
    title_h = 90
    width = panel_size[0] * 2 + gutter * 3
    height = title_h + panel_size[1] * 2 + gutter * 3
    figure = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(figure)
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except Exception:
        title_font = ImageFont.load_default()
    title = f"ELDA backend flow: {DESIGN} (Nangate45, placed util. 81.75%)"
    draw.text((gutter, 26), title, font=title_font, fill=(0, 0, 0))
    positions = [
        (gutter, title_h + gutter),
        (gutter * 2 + panel_size[0], title_h + gutter),
        (gutter, title_h + gutter * 2 + panel_size[1]),
        (gutter * 2 + panel_size[0], title_h + gutter * 2 + panel_size[1]),
    ]
    for (label, path), pos in zip(panels, positions):
        if not path.exists():
            raise FileNotFoundError(path)
        image = fit_image(path, panel_size)
        figure.paste(image, pos)
        x, y = pos
        draw.rectangle((x, y, x + panel_size[0], y + panel_size[1]), outline=(0, 0, 0), width=2)
        draw_label(draw, (x + 24, y + 24), label)
    out_png = OUT / f"{DESIGN}_backend_flow_2x2.png"
    out_pdf = OUT / f"{DESIGN}_backend_flow_2x2.pdf"
    figure.save(out_png)
    figure.save(out_pdf)
    manifest = OUT / f"{DESIGN}_backend_flow_figure_sources.txt"
    manifest.write_text(
        "\n".join(
            [
                f"design={DESIGN}",
                f"reports={REPORT}",
                f"results={RESULT}",
                f"placement={REPORT / 'final_placement.webp.png'}",
                f"cts={REPORT / 'final_clocks.webp.png'}",
                f"routing={REPORT / 'final_routing.webp.png'}",
                f"gds={RESULT / '6_final.gds'}",
                f"gds_render={gds_png if gds_ok else 'KLayout render failed; used final_all proxy'}",
                f"figure_png={out_png}",
                f"figure_pdf={out_pdf}",
                f"clean_figure_png={clean_png}",
                f"clean_figure_pdf={clean_pdf}",
                f"clean_strip_png={strip_png}",
                f"clean_strip_pdf={strip_pdf}",
                f"clean_panel_pngs={','.join(str(path) for path in clean_paths)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(out_png)
    print(out_pdf)
    print(clean_png)
    print(clean_pdf)
    print(strip_png)
    print(strip_pdf)
    print(manifest)


if __name__ == "__main__":
    main()

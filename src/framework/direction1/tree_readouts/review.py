"""Local PDF, PNG and VS Code Markdown review before gallery replay."""

import os
import sys
import subprocess
from pathlib import Path
from PIL import Image, ImageChops, ImageStat
from ..cart.site_sources import require


def preview(raw, cfg, bundle):
    root = Path(os.environ["MLP_RUNS"])
    renderer = (root / cfg["decoder"] / "renderer").read_text().splitlines()
    sys.path.append(
        str(
            root
            / "direction1/cart-joint-final-v1/20261213t171038z-ec377235-4650-42c0-8c15-82cfb24e57da/review-tools"
        )
    )
    import pymupdf

    for name in cfg["inventory"]:
        pdf = bundle / "figures" / (name + ".pdf")
        with pymupdf.open(pdf) as doc, Image.open(pdf.with_suffix(".png")) as image:
            require(len(doc) == 1 and abs(image.info["dpi"][0] - 300) < 0.1, "figure format")
            page = doc[0]
            require(
                all(
                    label in page.get_text()
                    for label in ("CART", "Coordinate", "Ridge", "Random forest", "Extra Trees", "h1")
                ),
                "missing legend",
            )
            pix = page.get_pixmap(matrix=pymupdf.Matrix(0.9, 0.9))
            raster = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            delta = ImageStat.Stat(
                ImageChops.difference(raster, image.convert("RGB").resize(raster.size))
            ).mean
            require(max(delta) < 14, "PDF and PNG disagree")
            raster.save(raw / ("preview-" + name + ".png"))
    html = raw / "review.html"
    subprocess.run([*renderer, bundle / "SUMMARY.md", html], check=True)
    require(html.read_text().count("<img ") == len(cfg["inventory"]), "Markdown preview")


def review_heatmaps(raw, cfg, bundle):
    """Review each export at a 940-pixel content width, including standalone views."""
    root = Path(os.environ["MLP_RUNS"])
    renderer = (root / cfg["decoder"] / "renderer").read_text().splitlines()
    sys.path.append(
        str(
            root
            / "direction1/cart-joint-final-v1/20261213t171038z-ec377235-4650-42c0-8c15-82cfb24e57da/review-tools"
        )
    )
    import pymupdf

    figures = bundle / "figures"
    files = sorted(figures.glob("*.pdf"))
    require(len(files) == len(list(figures.glob("*.png"))) == 50, "Figure count")
    for pdf in files:
        with pymupdf.open(pdf) as doc, Image.open(pdf.with_suffix(".png")) as image:
            require(len(doc) == 1 and abs(image.info["dpi"][0] - 300) < 0.1, "Format")
            page = doc[0]
            words = page.get_text("words")
            text = page.get_text()
            n = 25 if pdf.stem.startswith("absolute-value") else 30
            if not pdf.stem.endswith(("-x", "-h1")):
                n *= 2
            require(
                text.count("±") + text.count("N/A") >= n and "CART" in text and "ridge" in text,
                pdf.name + " labels",
            )
            require(
                all(min(w[0], w[1], page.rect.width - w[2], page.rect.height - w[3]) > 1 for w in words),
                pdf.name + " margins",
            )
            scale = 940 / page.rect.width
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
            raster = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            thumb = image.convert("RGB").resize(raster.size)
            delta = ImageStat.Stat(ImageChops.difference(raster, thumb)).mean
            require(max(delta) < 14, pdf.name + " PDF and PNG disagree")
            thumb.save(raw / ("preview-" + pdf.stem + ".png"))
    html = raw / "review.html"
    subprocess.run([*renderer, bundle / "SUMMARY.md", html], check=True)
    require(html.read_text().count("<img ") == 10, "Markdown preview")

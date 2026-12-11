"""Refresh the figures embedded in the author's clean Word documents."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import posixpath
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageOps

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}


def figures_in_document(doc, count):
    xml = ET.fromstring(doc.read("word/document.xml"))
    if any(xml.find(f".//w:{tag}", NS) is not None for tag in ("ins", "del", "commentRangeStart")):
        raise ValueError("Supply the clean document without tracked edits or comments")
    rels = {r.attrib["Id"]: r.attrib["Target"] for r in ET.fromstring(doc.read("word/_rels/document.xml.rels"))}
    media = []
    for drawing in xml.findall(".//w:drawing", NS):
        blip = drawing.find(".//a:blip", NS)
        if blip is None:
            continue
        target = rels[blip.attrib["{" + NS["r"] + "}embed"]]
        path = posixpath.normpath(posixpath.join("word", target))
        if not path.startswith("word/media/") or not path.endswith(".png"):
            raise ValueError(f"Unexpected figure relationship {target}")
        extent = drawing.find(".//wp:extent", NS)
        media.append((path, int(extent.attrib["cx"]), int(extent.attrib["cy"])))
    if len(media) != count or len({name for name, _, _ in media}) != count:
        raise ValueError(f"Expected {count} distinct figures in manuscript order, found {len(media)}")
    return media


def fitted_png(path, width, height):
    # DrawingML sizes are English Metric Units. Preserve its page layout at 300 dpi.
    size = (max(1, round(width / 914400 * 300)), max(1, round(height / 914400 * 300)))
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        frame = ImageOps.pad(white, size, method=Image.Resampling.LANCZOS, color="white")
    buf = BytesIO()
    frame.save(buf, format="PNG", dpi=(300, 300))
    return buf.getvalue()


def build(source, plots, count, prefix, inkscape, temp):
    with ZipFile(source) as src:
        replacements = {}
        for number, (media, width, height) in enumerate(figures_in_document(src, count), 1):
            stem = f"Figure_{prefix}{number}"
            image = plots / (stem + ".png")
            if not prefix and number <= 2 and not image.is_file():
                if not inkscape:
                    # The clean originals already contain the final schematic exports.
                    continue
                image = temp / (stem + ".png")
                subprocess.run([inkscape, plots / (stem + ".svg"), "--export-dpi=300",
                                "--export-filename=" + str(image)], check=True)
            replacements[media] = fitted_png(image, width, height)
        result = temp / source.name
        with ZipFile(result, "w") as archive:
            for info in src.infolist():
                archive.writestr(info, replacements[info.filename] if info.filename in replacements else src.read(info))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, required=True, help="Directory holding the two clean DOCX files")
    parser.add_argument("--figures", type=Path, required=True, help="Output of plot-study --group all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inkscape", help="Inkscape executable to refresh the embedded Figure 1 and 2 schematics")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.templates.resolve() == args.out.resolve():
        parser.error("Choose an output directory separate from the source documents")
    with TemporaryDirectory(dir=args.out) as folder:
        temp = Path(folder)
        files = []
        for label, count, prefix in [("manuscript", 5, ""), ("supplement", 28, "S")]:
            name = f"FlowTransOP_{label}_clean.docx"
            files.append(build(args.templates / name, args.figures, count, prefix, args.inkscape, temp))
        for path in files:
            dest = args.out / path.name
            os.replace(path, dest)
            print(dest)


if __name__ == "__main__":
    main()

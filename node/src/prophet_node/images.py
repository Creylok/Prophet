"""Pictures in granted folders, made small enough for a model to look at.

The core asks for a picture by its granted folder and path (the same checks as
any read, in files.py); this code opens it with Pillow, turns it the right way
up, shrinks it so its longer side is at most `side` pixels and gives it back as
JPEG (PNG when it has transparency), in base64. The original file is never
changed. HEIC photos are read when pillow-heif is installed.

A PDF page is shown by its biggest picture (a scanned page is one picture),
so a scan with no text layer can still be read by a model that sees pictures.
"""

import base64
import io

from prophet_node.files import FileError, inside

SIDE = 1568  # pixels of the longer side, by default (what Claude and Qwen take whole)
SIDE_MIN, SIDE_MAX = 64, 4096
FILE_MAX = 50 * 2**20  # bytes of a picture file that is opened at all
PIXELS_MAX = 120_000_000  # a bigger picture is refused, not decoded (a "zip bomb")
JPEG_QUALITY = 85

try:  # iPhone photos; optional
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover - depends on the machine
    pass


def _pdf_page(target, page) -> io.BytesIO:
    """The biggest picture on a PDF page (a scan's page), as its file bytes."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    if type(page) is not int or page < 1:
        raise FileError("page: the PDF page to look at, from 1")
    try:
        reader = PdfReader(str(target))
        if reader.is_encrypted and not reader.decrypt(""):
            raise FileError(f"{target.name} is locked with a password")
        if page > len(reader.pages):
            raise FileError(f"{target.name} has {len(reader.pages)} pages")
        best, area = None, 0
        for picture in reader.pages[page - 1].images:
            img = picture.image
            if img is not None and img.width * img.height > area:
                best, area = picture.data, img.width * img.height
    except FileError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise FileError(f"{target.name}: the PDF cannot be read ({type(exc).__name__})") from None
    if best is None:
        raise FileError(f"page {page} of {target.name} has no picture: read_file reads its text")
    return io.BytesIO(best)


def image(args: dict) -> dict:
    """{"root", "path", "side", "page"} → {"path", "media_type", "width", "height", "data"}.
    `page` is for a PDF: the page whose picture is shown (1 by default)."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    _, target = inside(args.get("root"), args.get("path"))
    if not target.is_file():
        raise FileError(f"{args.get('path')} is a folder")
    side = args.get("side") or SIDE
    if type(side) is not int or not SIDE_MIN <= side <= SIDE_MAX:
        raise FileError(f"side: {SIDE_MIN} to {SIDE_MAX} pixels")
    if target.stat().st_size > FILE_MAX:
        raise FileError(f"{target.name} is over {FILE_MAX // 2**20} MB")
    Image.MAX_IMAGE_PIXELS = PIXELS_MAX
    source = target
    if target.suffix.lower() == ".pdf":
        source = _pdf_page(target, args.get("page") or 1)
    try:
        with Image.open(source) as img:
            img.seek(0)  # the first frame of a GIF or a multi-page TIFF
            img = ImageOps.exif_transpose(img)
            img.thumbnail((side, side))
            clear = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
            out = io.BytesIO()
            if clear:
                img.convert("RGBA").save(out, "PNG", optimize=True)
                media = "image/png"
            else:
                img.convert("RGB").save(out, "JPEG", quality=JPEG_QUALITY)
                media = "image/jpeg"
            width, height = img.size
    except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise FileError(f"{target.name} is not a picture this node can open: {exc}") from None
    except OSError as exc:
        raise FileError(f"{target.name}: {exc}") from None
    return {
        "path": str(target),
        "media_type": media,
        "width": width,
        "height": height,
        "data": base64.b64encode(out.getvalue()).decode(),
    }

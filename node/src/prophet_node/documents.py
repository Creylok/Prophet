"""Text of documents in granted folders: PDF, Word (.docx) and Excel (.xlsx).

The core reads these like text files (list, search, read, files in memory):
this node takes the text out, so the core gets plain lines. Nothing in a
document runs: a PDF's text is read with pypdf, a .docx is a zip whose
word/document.xml is parsed for its paragraphs and table rows, an .xlsx is read
with openpyxl (values only, formulas as their last computed value) sheet by
sheet, one line per row with cells split by " | ". A scanned PDF with no text
layer says so (no OCR here) and points to look_at, which shows its pages.

The text of a document is kept for a while (by path, size and modification
time), so listing, searching and reading the same file do not take it out
again.
"""

import zipfile
from collections import OrderedDict
from pathlib import Path
from xml.etree import ElementTree

KINDS = {".pdf": "pdf", ".docx": "docx", ".xlsx": "xlsx", ".xlsm": "xlsx"}
DOC_MAX = 50 * 2**20  # bytes: a bigger document is not read
TEXT_CHARS = 4 * 2**20  # characters taken from one document
XML_MAX = 64 * 2**20  # bytes of word/document.xml unpacked, at most
KEEP = 32  # documents whose text is kept

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_cache: OrderedDict[tuple, str] = OrderedDict()


class DocumentError(Exception):
    pass


def kind(path: Path) -> str | None:
    return KINDS.get(path.suffix.lower())


def _pdf(path: Path) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("the PDF is locked with a password")
        parts, chars = [], 0
        for n, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            part = f"--- page {n} ---\n{text}"
            parts.append(part)
            chars += len(part)
            if chars >= TEXT_CHARS:
                break
    except DocumentError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise DocumentError(f"the PDF cannot be read: {type(exc).__name__}") from None
    if parts and not any(p.split("\n", 1)[1] for p in parts):
        return (
            f"(no text: a scan of {len(parts)} pages, and this node does no OCR."
            " look_at with a page number shows a page as a picture to a model that sees pictures.)"
        )
    return "\n\n".join(parts)


def _cell(value) -> str:
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value).replace("\n", " ")


def _xlsx(path: Path) -> str:
    import openpyxl

    try:
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001 (zip, XML and openpyxl's own errors)
        raise DocumentError(f"the .xlsx cannot be read: {type(exc).__name__}") from None
    lines: list[str] = []
    chars = 0
    try:
        for sheet in book.worksheets:
            lines.append(f"--- sheet {sheet.title} ---")
            for row in sheet.iter_rows(values_only=True):
                cells = [_cell(v) for v in row]
                while cells and not cells[-1]:
                    cells.pop()
                if not cells:
                    continue
                line = " | ".join(cells)
                lines.append(line)
                chars += len(line) + 1
                if chars >= TEXT_CHARS:
                    return "\n".join(lines)
    except DocumentError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DocumentError(f"the .xlsx cannot be read: {type(exc).__name__}") from None
    finally:
        book.close()
    return "\n".join(lines)


def _paragraph(p) -> str:
    out = []
    for node in p.iter():
        if node.tag == _W + "t" and node.text:
            out.append(node.text)
        elif node.tag == _W + "tab":
            out.append("\t")
        elif node.tag in (_W + "br", _W + "cr"):
            out.append("\n")
    return "".join(out)


def _docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            info = z.getinfo("word/document.xml")
            if info.file_size > XML_MAX:
                raise DocumentError("the document's text is too big")
            data = z.read(info)
            if b"<!DOCTYPE" in data[:4096] or b"<!ENTITY" in data:
                raise DocumentError("the document declares entities: not read")
            root = ElementTree.fromstring(data)  # noqa: S314 (no DTD, no entities: checked above)
    except DocumentError:
        raise
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError, OSError) as exc:
        raise DocumentError(f"the .docx cannot be read: {type(exc).__name__}") from None
    body = root.find(_W + "body")
    lines: list[str] = []
    for block in body if body is not None else []:
        if block.tag == _W + "p":
            lines.append(_paragraph(block))
        elif block.tag == _W + "tbl":
            for row in block.iter(_W + "tr"):
                cells = [
                    " ".join(_paragraph(p) for p in cell.iter(_W + "p")).strip()
                    for cell in row.iter(_W + "tc")
                ]
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def text(path: Path, size: int) -> str:
    """The document's text; DocumentError when it cannot be read."""
    if size > DOC_MAX:
        raise DocumentError(f"over {DOC_MAX // 2**20} MB")
    try:
        key = (str(path), size, path.stat().st_mtime_ns)
    except OSError as exc:
        raise DocumentError(exc.strerror or str(exc)) from None
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    read = {"pdf": _pdf, "docx": _docx, "xlsx": _xlsx}[kind(path)]
    out = read(path)[:TEXT_CHARS]
    _cache[key] = out
    while len(_cache) > KEEP:
        _cache.popitem(last=False)
    return out

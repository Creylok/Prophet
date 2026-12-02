"""PDF and Word documents read as their text, on the node and in the core."""

import zipfile

import pytest
from test_folders import home  # noqa: F401  (a fixture)

from prophet import general, memory_files
from prophet_node import documents, files


def a_pdf(path, *pages: str) -> None:
    """A small real PDF, one line of Helvetica text per page."""
    objs = [
        "<</Type/Catalog/Pages 2 0 R>>",
        None,
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
        objs.append(f"<</Length {len(stream)}>>\nstream\n{stream.decode()}\nendstream")
        objs.append(
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents {len(objs)} 0 R"
            "/Resources<</Font<</F1 3 0 R>>>>>>"
        )
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<</Type/Pages/Kids[{' '.join(kids)}]/Count {len(kids)}>>"
    out, offsets = b"%PDF-1.4\n", []
    for n, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<</Size {len(objs) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def a_docx(path, body: str, head: str = "") -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr(
            "word/document.xml", f"{head}<w:document {W}><w:body>{body}</w:body></w:document>"
        )


def para(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


DOCX_BODY = (
    para("Supply contract")
    + para("Payment within 30 days.")
    + "<w:tbl><w:tr><w:tc>" + para("Item") + "</w:tc><w:tc>" + para("Qty") + "</w:tc></w:tr>"
    + "<w:tr><w:tc>" + para("Bolts") + "</w:tc><w:tc>" + para("400") + "</w:tc></w:tr></w:tbl>"
)  # fmt: skip


def test_the_node_reads_pdf_and_docx_as_text(home):  # noqa: F811
    project = home / "Work" / "notes"
    a_pdf(project / "invoice.pdf", "Invoice total 1200 EUR", "Due on 1 December")
    a_docx(project / "contract.docx", DOCX_BODY)
    (project / "broken.pdf").write_bytes(b"%PDF-1.4 not really\0")
    root = str(project)

    listed = {f["path"]: f for f in files.listing({"root": root})["files"]}
    assert listed["invoice.pdf"]["document"] == "pdf" and "text" not in listed["invoice.pdf"]
    assert listed["contract.docx"]["document"] == "docx"
    assert listed["image.png"]["text"] is False

    pdf = files.read({"root": root, "path": "invoice.pdf"})
    assert pdf["lines"][:2] == ["--- page 1 ---", "Invoice total 1200 EUR"]
    assert "Due on 1 December" in pdf["lines"] and pdf["total_lines"] == len(pdf["lines"])
    doc = files.read({"root": root, "path": "contract.docx"})
    assert doc["lines"] == [
        "Supply contract",
        "Payment within 30 days.",
        "Item | Qty",
        "Bolts | 400",
    ]
    with pytest.raises(files.FileError, match="cannot be read"):
        files.read({"root": root, "path": "broken.pdf"})

    found = files.search({"root": root, "texts": ["bolts", "invoice total"]})
    assert sorted((h["path"], h["text"]) for h in found["hits"]) == [
        ("contract.docx", "Bolts | 400"),
        ("invoice.pdf", "Invoice total 1200 EUR"),
    ]
    assert found["skipped"]["binary or too big"] >= 2  # the picture and the broken PDF


def test_a_docx_with_entities_is_not_parsed(tmp_path):
    bomb = tmp_path / "bomb.docx"
    a_docx(bomb, para("&a;"), head='<!DOCTYPE d [<!ENTITY a "aaaa">]>')
    with pytest.raises(documents.DocumentError, match="entities"):
        documents.text(bomb, bomb.stat().st_size)
    with pytest.raises(documents.DocumentError, match="cannot be read"):
        (tmp_path / "x.docx").write_bytes(b"not a zip")
        documents.text(tmp_path / "x.docx", 9)


def test_documents_go_into_memory_and_into_a_general_task():
    assert memory_files.taken("Contracts/Supply.PDF") and memory_files.taken("a/b.docx")
    assert not memory_files.taken("a/b.doc")

    class Folders:  # what the core's Folders gives: a listing and paged reads
        async def listing(self, node, path):
            return {"root": "/w", "files": [{"path": "c.pdf", "bytes": 900, "document": "pdf"}]}

        async def read(self, node, path, offset=1, limit=2000):
            lines = ["--- page 1 ---", "Invoice total 1200 EUR", "", "--- page 2 ---", "Due"]
            return {"lines": lines[offset - 1 : offset - 1 + limit], "total_lines": len(lines)}

    import anyio

    items, left = anyio.run(general.file_items, Folders(), [{"node": "mac", "path": "/w"}])
    assert left == []
    [item] = items
    assert (item["name"], item["file"], item["from"], item["to"]) == ("mac:c.pdf", "/w/c.pdf", 1, 5)
    assert anyio.run(general.file_text, Folders(), item).startswith("--- page 1 ---\nInvoice")


def test_a_scanned_pdf_is_seen_page_by_page_and_other_files_say_why_not(tmp_path):
    """F15 (Prophet_v2#276): a scan has no text, so look_at shows its pages; a picture or an
    old Office file read as text says what to do instead."""
    from PIL import Image

    from prophet_node import images

    pages = [Image.new("RGB", (400, 300), c) for c in ("white", "red")]
    scan = tmp_path / "scan.pdf"
    pages[0].save(scan, save_all=True, append_images=pages[1:])
    root = str(tmp_path)
    read = files.read({"root": root, "path": "scan.pdf"})
    assert "a scan of 2 pages" in read["lines"][0] and "look_at" in read["lines"][0]

    second = images.image({"root": root, "path": "scan.pdf", "page": 2})
    assert second["media_type"] == "image/jpeg" and second["width"] == 400
    with pytest.raises(files.FileError, match="has 2 pages"):
        images.image({"root": root, "path": "scan.pdf", "page": 3})
    a_pdf(tmp_path / "text.pdf", "Only text here")
    with pytest.raises(files.FileError, match="no picture: read_file"):
        images.image({"root": root, "path": "text.pdf"})

    pages[0].save(tmp_path / "photo.png")
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0\0\0")
    (tmp_path / "data.bin").write_bytes(b"\0\1\2")
    for name, why in [
        ("photo.png", "is a picture: look_at"),
        ("old.doc", r"old Office file \(.doc\): this node reads .docx"),
        ("data.bin", "is a bin file, not text"),
    ]:
        with pytest.raises(files.FileError, match=why):
            files.read({"root": root, "path": name})

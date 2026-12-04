"""100%-offline local file text extraction for per-chat file inspection.

Zero mandatory third-party dependencies:
- Plain text, Markdown, code, CSV, JSON, YAML, TOML, XML, logs: decoded directly in memory.
- HTML: stripped to readable text via Python's stdlib `html.parser`.
- DOCX / DOC / RTF / ODT: converted via macOS built-in `/usr/bin/textutil` (auto-deleted temp dir).
- PDF: extracted via optional `pypdf`, `pdftotext`, or macOS built-in PDFKit (`osascript` JXA).

Uploaded files are never persisted to disk and never leave 127.0.0.1.
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

MAX_FILE_BYTES = 15_000_000       # 15 MB raw upload cap
DEFAULT_MAX_CHARS = 80_000        # ~20K tokens default cap per file
HARD_MAX_CHARS = 160_000

TEXT_EXTS = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".conf", ".xml", ".log", ".tex", ".css", ".scss", ".svg",
    ".py", ".swift", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".rs", ".go",
    ".c", ".h", ".cpp", ".cc", ".hpp", ".java", ".kt", ".rb", ".php", ".sh", ".bash", ".zsh",
    ".sql", ".r", ".m", ".mm", ".pl", ".lua", ".zig", ".dart", ".scala", ".ex", ".exs",
})
HTML_EXTS = frozenset({".html", ".htm"})
TEXTUTIL_EXTS = frozenset({".docx", ".doc", ".rtf", ".odt"})
PDF_EXTS = frozenset({".pdf"})

_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "iframe"}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "tr", "blockquote", "pre", "br",
}

_PDFKIT_JXA = """
ObjC.import("Foundation");
ObjC.import("PDFKit");
function run(argv) {
  var url = $.NSURL.fileURLWithPath(argv[0]);
  var doc = $.PDFDocument.alloc.initWithURL(url);
  if (!doc || doc.isNil()) return JSON.stringify({pages: 0, text: ""});
  var n = Number(doc.pageCount);
  var out = [];
  for (var i = 0; i < n; i++) {
    var page = doc.pageAtIndex(i);
    var raw = page ? page.string : null;
    var s = (raw && !raw.isNil()) ? String(ObjC.unwrap(raw)).trim() : "";
    if (s) out.push("[Page " + (i + 1) + "]\\n" + s);
  }
  return JSON.stringify({pages: n, text: out.join("\\n\\n")});
}
""".strip()


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip_depth == 0:
            self.chunks.append(data)


def extract_readable_html(raw_html: str) -> tuple[str, str]:
    """Return (page_title, clean_text) from an HTML document."""
    parser = _ReadableHTMLParser()
    parser.feed(raw_html)
    title = " ".join("".join(parser.title_parts).split())
    text = html.unescape("".join(parser.chunks))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned = [ln for ln in lines if len(ln) >= 24 or (len(ln) >= 6 and ln.endswith((".", "?", "!", ":")))]
    if not cleaned:
        cleaned = [ln for ln in lines if ln]
    body = "\n\n".join(cleaned)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return title, body


def sanitize_filename(name: str) -> str:
    """Strip any directory components or control characters from an uploaded filename."""
    clean = Path(str(name or "").replace("\\", "/")).name
    clean = "".join(ch for ch in clean if ch >= " " and ch not in '<>"')
    return clean.strip() or "attachment.txt"


def _extract_textutil(data: bytes, suffix: str) -> str:
    if not Path("/usr/bin/textutil").exists():
        raise ValueError(f"{suffix} extraction requires macOS /usr/bin/textutil")
    with tempfile.TemporaryDirectory(prefix="nvspool-file-") as td:
        p = Path(td) / f"doc{suffix}"
        p.write_bytes(data)
        proc = subprocess.run(
            ["/usr/bin/textutil", "-convert", "txt", "-stdout", str(p)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(f"could not extract text from {suffix} file")
        return proc.stdout.strip()


def _extract_pdf(data: bytes) -> tuple[str, int | None]:
    # 1. Optional pure-Python pypdf (in-memory, fast if installed)
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(data))
        parts = []
        for idx, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            if txt:
                parts.append(f"[Page {idx + 1}]\n{txt}")
        return "\n\n".join(parts), len(reader.pages)
    except ImportError:
        pass
    except Exception:
        pass

    # 2. Optional pdftotext CLI
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        with tempfile.TemporaryDirectory(prefix="nvspool-pdf-") as td:
            p = Path(td) / "doc.pdf"
            p.write_bytes(data)
            proc = subprocess.run(
                [pdftotext, "-layout", str(p), "-"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip(), None

    # 3. Built-in macOS PDFKit via JXA (zero third-party dependencies)
    if Path("/usr/bin/osascript").exists():
        with tempfile.TemporaryDirectory(prefix="nvspool-pdf-") as td:
            p = Path(td) / "doc.pdf"
            p.write_bytes(data)
            proc = subprocess.run(
                ["/usr/bin/osascript", "-l", "JavaScript", "-e", _PDFKIT_JXA, str(p)],
                capture_output=True,
                text=True,
                timeout=25,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    obj = json.loads(proc.stdout.strip())
                    return str(obj.get("text") or "").strip(), int(obj.get("pages") or 0) or None
                except json.JSONDecodeError:
                    pass

    raise ValueError("could not extract text from PDF (install pypdf or poppler, or use a text-based PDF on macOS)")


def extract_bytes(filename: str, data: bytes, *, max_chars: int = DEFAULT_MAX_CHARS) -> dict[str, object]:
    """Extract readable text from uploaded bytes with strict size caps."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("file content must be bytes")
    if len(data) == 0:
        raise ValueError("file is empty")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"file is {len(data) / 1e6:.1f} MB; the limit is {MAX_FILE_BYTES / 1e6:.0f} MB")

    cap = max(1000, min(int(max_chars or DEFAULT_MAX_CHARS), HARD_MAX_CHARS))
    clean_name = sanitize_filename(filename)
    ext = Path(clean_name).suffix.lower()
    pages: int | None = None

    if ext in PDF_EXTS:
        text, pages = _extract_pdf(bytes(data))
        if not text:
            raise ValueError(f"{clean_name}: no extractable text found (scanned/image-only PDF?)")
    elif ext in TEXTUTIL_EXTS:
        text = _extract_textutil(bytes(data), ext)
        if not text:
            raise ValueError(f"{clean_name}: no readable text found")
    elif ext in HTML_EXTS:
        raw = bytes(data).decode("utf-8", errors="replace")
        title, body = extract_readable_html(raw)
        text = f"{title}\n\n{body}".strip() if title else body
    elif ext in TEXT_EXTS or not ext:
        if b"\x00" in data[:4096]:
            raise ValueError(f"{clean_name}: binary files are not supported")
        text = bytes(data).decode("utf-8", errors="replace").strip()
    else:
        # Unknown extension: allow if it looks like plain UTF-8 text without NUL bytes.
        if b"\x00" in data[:4096]:
            raise ValueError(f"{clean_name}: unsupported binary file type ({ext})")
        try:
            text = bytes(data).decode("utf-8").strip()
        except UnicodeDecodeError as err:
            raise ValueError(f"{clean_name}: unsupported file type ({ext})") from err

    if not text:
        raise ValueError(f"{clean_name}: file has no readable text")

    truncated = len(text) > cap
    if truncated:
        text = text[:cap].rstrip() + f"\n\n[… truncated at {cap:,} characters]"

    return {
        "name": clean_name,
        "text": text,
        "chars": len(text),
        "approx_tokens": max(1, len(text) // 4),
        "truncated": truncated,
        "pages": pages,
    }


def extract_base64(filename: str, content_base64: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> dict[str, object]:
    """Decode base64 file payload and extract readable text."""
    if not isinstance(content_base64, str) or not content_base64.strip():
        raise ValueError("content_base64 must be a non-empty string")
    # Reject obviously oversized base64 before allocating decoded bytes.
    if len(content_base64) > int(MAX_FILE_BYTES * 1.4) + 1024:
        raise ValueError(f"file exceeds the {MAX_FILE_BYTES / 1e6:.0f} MB limit")
    try:
        raw = base64.b64decode(content_base64, validate=True)
    except Exception as err:
        raise ValueError("content_base64 is not valid base64") from err
    return extract_bytes(filename, raw, max_chars=max_chars)

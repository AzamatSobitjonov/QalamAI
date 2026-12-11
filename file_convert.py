"""QalamAI file converter: a typed file -> the same file in the new Latin alphabet.

    python file_convert.py document.docx        -> document_new.docx
    python file_convert.py report.pdf           -> report_new.pdf
    python file_convert.py table.xlsx slides.pptx notes.txt

No AI is used here. A typed Word / Excel / PowerPoint / PDF / .txt file already contains
its text, so the text is taken out, converted with the rules (converter.py) and put back
in the same place. Tables, pictures, charts, shapes, headers, footers and formatting stay.

Limits: text that is part of a PICTURE (a scan, a photo, a picture of a table) is not
text - use part 2 of the website for handwriting. English words with sh/ch are converted
too (the rules are for Uzbek). Old .doc files: open in Word and "Save As" .docx first.
"""
import html, os, re, sys, zipfile
from converter import to_new_latin

SUPPORTED = (".docx", ".xlsx", ".pptx", ".pdf", ".txt")


class ScanPDF(ValueError):
    """The PDF has no text inside (it is a scan / photo of pages)."""


# ---------------------------------------------------------------- shared helper
def convert_pieces(pieces):
    """Convert text that is split into pieces (Word 'runs', PDF 'spans') as ONE text,
    then give every piece its share back. So 'o' + 'ʻ' or 's' + 'h' in two different
    pieces are still converted, and each piece keeps its own formatting."""
    outs, done, prefix = [], "", ""
    for t in pieces:
        prefix += t
        conv = to_new_latin(prefix)
        if not conv.startswith(done):              # the new piece changed the end of the old ones
            k = 0
            while k < min(len(done), len(conv)) and done[k] == conv[k]:
                k += 1
            extra = len(done) - k
            j = len(outs) - 1
            while extra > 0 and j >= 0:            # take the changed end back from earlier pieces
                cut = min(extra, len(outs[j]))
                outs[j] = outs[j][:len(outs[j]) - cut]
                extra -= cut
                j -= 1
            done = done[:k]
        outs.append(conv[len(done):])
        done = conv
    return outs


# ---------------------------------------------------------------- Word / Excel / PowerPoint
# These files are ZIP folders of XML. Text sits in <w:t> (Word), <a:t> (shapes, charts,
# PowerPoint), <c:v> (chart labels) and <t> (Excel). Paragraph-like groups: <w:p>, <a:p>,
# Excel <si> / <is>.
GROUP = r"w:p|a:p|si|is"
TEXT = r"w:t|a:t|c:v|t"
TOKEN = re.compile(rf"<(/?)({GROUP})(?=[\s/>])[^>]*?(/?)>"
                   rf"|<({TEXT})(?=[\s/>])([^>]*?)(?:/>|>([^<]*)</\4>)")
PARTS = {".docx": re.compile(r"word/(?!_rels/).*\.xml$"),
         ".pptx": re.compile(r"ppt/(slides|notesSlides|charts|diagrams|slideLayouts|slideMasters)/[^/]*\.xml$"),
         ".xlsx": re.compile(r"xl/(sharedStrings\.xml|worksheets/[^/]*\.xml|charts/[^/]*\.xml|drawings/[^/]*\.xml)$")}
MAIN = {".docx": "word/document.xml", ".pptx": "ppt/slides/", ".xlsx": "xl/sharedStrings.xml"}


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _convert_xml(xml, samples):
    """Returns (new xml, number of changed paragraphs/cells)."""
    groups, stack, loose = [], [], []
    for m in TOKEN.finditer(xml):
        if m.group(2):                                   # paragraph open / close
            if m.group(3):                               # <w:p/> (empty)
                continue
            if m.group(1):
                if stack:
                    groups.append(stack.pop())
            else:
                stack.append([])
        else:                                            # a text element
            item = (m, html.unescape(m.group(6) or ""))
            (stack[-1] if stack else loose).append(item)
    groups += stack
    groups += [[it] for it in loose]                     # e.g. chart labels <c:v>
    edits, changed = [], 0
    for g in groups:
        old = [t for _, t in g]
        new = convert_pieces(old)
        if new == old:
            continue
        changed += 1
        if len(samples) < 12 and "".join(old).strip():
            samples.append(("".join(old).strip(), "".join(new).strip()))
        for (m, t), n in zip(g, new):
            if n == t:
                continue
            tag, attrs = m.group(4), m.group(5) or ""
            if tag == "w:t" and "xml:space" not in attrs:
                attrs += ' xml:space="preserve"'         # keep spaces at the start / end
            edits.append((m.start(), m.end(), f"<{tag}{attrs}>{_esc(n)}</{tag}>"))
    if not edits:
        return xml, 0
    out, pos = [], 0
    for s, e, rep in sorted(edits):
        out += [xml[pos:s], rep]
        pos = e
    out.append(xml[pos:])
    return "".join(out), changed


def convert_office(src, dst):
    ext = os.path.splitext(src)[1].lower()
    want, main = PARTS[ext], MAIN[ext]
    stats = dict(changed=0, samples=[], kind=ext[1:].upper())
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        names = zin.namelist()
        # the main text first, so the preview shows the document body
        order = sorted((n for n in names if want.match(n)), key=lambda n: not n.startswith(main))
        new_parts = {}
        for name in order:
            xml = zin.read(name).decode("utf-8")
            new, n = _convert_xml(xml, stats["samples"])
            if n:
                new_parts[name] = new.encode("utf-8")
                stats["changed"] += n
        for info in zin.infolist():
            if info.is_dir():
                continue
            zout.writestr(info, new_parts.get(info.filename, zin.read(info.filename)),
                          compress_type=zipfile.ZIP_DEFLATED)
    return stats


# ---------------------------------------------------------------- PDF
FONT_DIRS = [r"C:\Windows\Fonts", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu",
             "/Library/Fonts", "/System/Library/Fonts/Supplemental"]
FONT_FILES = {  # (serif?, bold?, italic?) -> file names to try (must have ö ğ ş ç)
    (False, False, False): ["arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf", "Arial.ttf"],
    (False, True, False): ["arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"],
    (False, False, True): ["ariali.ttf", "LiberationSans-Italic.ttf", "DejaVuSans-Oblique.ttf", "Arial Italic.ttf"],
    (False, True, True): ["arialbi.ttf", "LiberationSans-BoldItalic.ttf", "DejaVuSans-BoldOblique.ttf"],
    (True, False, False): ["times.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf", "Times New Roman.ttf"],
    (True, True, False): ["timesbd.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"],
    (True, False, True): ["timesi.ttf", "LiberationSerif-Italic.ttf", "DejaVuSerif-Italic.ttf"],
    (True, True, True): ["timesbi.ttf", "LiberationSerif-BoldItalic.ttf", "DejaVuSerif-BoldItalic.ttf"],
}


def _font_file(serif, bold, italic):
    for key in [(serif, bold, italic), (serif, bold, False), (serif, False, False), (False, False, False)]:
        for name in FONT_FILES[key]:
            for d in FONT_DIRS:
                p = os.path.join(d, name)
                if os.path.exists(p):
                    return p
    raise FileNotFoundError("No font with Uzbek letters found (Arial / Liberation / DejaVu).")


def convert_pdf(src, dst):
    import pymupdf
    doc = pymupdf.open(src)
    if not any(page.get_text("text").strip() for page in doc):
        raise ScanPDF("This PDF has no text inside - it is a scan (a picture of pages). "
                         "QalamAI can only convert PDFs made from typed text.")
    stats = dict(changed=0, samples=[], kind="PDF")
    fonts = {}
    for page in doc:
        if page.rotation:
            page.remove_rotation()
        jobs = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"]]
                old = [s["text"] for s in spans]
                new = convert_pieces(old)
                if new == old:
                    continue
                stats["changed"] += 1
                if len(stats["samples"]) < 12 and "".join(old).strip():
                    stats["samples"].append(("".join(old).strip(), "".join(new).strip()))
                jobs.append((line["dir"], list(zip(spans, new))))
        if not jobs:
            continue
        for _, pairs in jobs:                               # 1) remove the old text of changed lines
            for s, _ in pairs:
                r = pymupdf.Rect(s["bbox"])
                pad = r.height * 0.15
                page.add_redact_annot(pymupdf.Rect(r.x0, r.y0 + pad, r.x1, r.y1 - pad), fill=False)
        try:                                                # keep pictures and table lines
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                                  graphics=getattr(pymupdf, "PDF_REDACT_LINE_ART_NONE", 0))
        except TypeError:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)
        for (dx, dy), pairs in jobs:                        # 2) write the new text in the same place
            rotate = {(1, 0): 0, (0, -1): 90, (-1, 0): 180, (0, 1): 270}.get((round(dx), round(dy)), 0)
            for s, text in pairs:
                if not text.strip():
                    continue
                name = s["font"].lower()
                key = ("times" in name or "serif" in name and "sans" not in name or "roman" in name,
                       bool(s["flags"] & 16) or "bold" in name, bool(s["flags"] & 2) or "italic" in name)
                if key not in fonts:
                    path = _font_file(*key)
                    fonts[key] = (f"qa{len(fonts)}", path, pymupdf.Font(fontfile=path))
                fname, path, font = fonts[key]
                size = s["size"]
                r = pymupdf.Rect(s["bbox"])
                room = r.width if rotate in (0, 180) else r.height
                width = font.text_length(text, fontsize=size)
                if width > room * 1.03 and width > 0:       # longer than before (e.g. е -> ye): shrink a little
                    size *= max(0.75, room * 1.03 / width)
                c = s["color"]
                page.insert_text(s["origin"], text, fontsize=size, fontname=fname, fontfile=path,
                                 color=((c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255),
                                 rotate=rotate)
    doc.save(dst, garbage=3, deflate=True)
    return stats


# ---------------------------------------------------------------- .txt
def convert_txt(src, dst):
    raw = open(src, "rb").read()
    for enc in ("utf-8-sig", "cp1251", "latin-1"):         # old Cyrillic files are often Windows-1251
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    out = to_new_latin(text)
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        f.write(out)
    old_lines, new_lines = text.splitlines(), out.splitlines()
    pairs = [(a.strip(), b.strip()) for a, b in zip(old_lines, new_lines) if a != b and a.strip()]
    return dict(changed=len(pairs), samples=pairs[:12], kind="TXT")


# ---------------------------------------------------------------- main
def convert_file(src, dst=None):
    """Convert one file. Returns (output path, stats). Raises ValueError with a simple message."""
    ext = os.path.splitext(src)[1].lower()
    if ext == ".doc":
        raise ValueError("Old .doc file: open it in Word, choose File > Save As > Word Document (.docx), then upload the .docx.")
    if ext not in SUPPORTED:
        raise ValueError(f"QalamAI converts {', '.join(SUPPORTED)} files. For a photo of handwriting use part 2.")
    dst = dst or os.path.splitext(src)[0] + "_new" + ext
    try:
        if ext == ".pdf":
            stats = convert_pdf(src, dst)
        elif ext == ".txt":
            stats = convert_txt(src, dst)
        else:
            stats = convert_office(src, dst)
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError) as e:
        raise ValueError(f"This file could not be opened as a {ext} file ({e.__class__.__name__}).")
    except RuntimeError as e:                                # PyMuPDF: damaged / locked PDF
        raise ValueError(f"This PDF could not be opened: {e}")
    return dst, stats


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for path in sys.argv[1:]:
        try:
            out, st = convert_file(path)
        except ValueError as e:
            print(f"{path}: {e}")
            continue
        print(f"{path} -> {out}  ({st['changed']} paragraphs / cells / lines changed)")
        for a, b in st["samples"][:5]:
            print(f"   {a[:70]}\n   -> {b[:70]}")

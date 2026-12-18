"""QalamAI cutter: scanned/photographed form pages -> one image per box.

Usage:  python cut_forms.py <images or folders> --out dataset_raw
Accepts photos (.jpg/.png) and scanner PDFs (e.g. CamScanner export, all pages in one PDF).
One PDF = one writer (any file name, e.g. scans/bobur_3.pdf); for photos, one folder
per writer (scans/bobur_3/IMG_1234.jpg). A W017-style ID in the name is used if present.
--many-people: ONE PDF (or folder) with the EXTRA word sheets of MANY people, one paper each,
front and back next to each other: every paper becomes its own person (batch1_P01, batch1_P02, ...).
The page number is read from the corner squares, so pages can be in any order or rotated.
Outputs:
  dataset_raw/letters/<script>_<letter>_<case>/<writer>_p<page>_<rep>.png
  dataset_raw/words/<script>/<writer>_<word>.png
  dataset_raw/manifest.csv     (path, kind, script, label, case, writer, page, ink, empty)
  dataset_raw/qc/<writer>_p<page>.png   (contact sheet to check by eye)
"""
import argparse, csv, json, re, sys
from pathlib import Path
import cv2, numpy as np

# Windows-safe image reading/writing (cv2.imread/imwrite fail on paths with Cyrillic letters)
def imread(path, flags=1):
    import cv2 as _cv2, numpy as _np
    try:
        data = _np.fromfile(str(path), dtype=_np.uint8)
    except OSError:
        return None
    return _cv2.imdecode(data, flags) if data.size else None


def imwrite(path, img):
    import cv2 as _cv2
    ok, buf = _cv2.imencode(Path(str(path)).suffix or ".png", img)
    if ok:
        buf.tofile(str(path))
    return ok


PX_PER_MM = 12          # resolution of the straightened page (~305 dpi)
INSET_MM = 1.3          # crop inside the printed box border
EMPTY_INK = 0.004       # < 0.4 % dark pixels -> box treated as empty

def load_layout(path):
    lay = json.loads(Path(path).read_text(encoding="utf-8"))
    by_id = {}
    for pg in lay["pages"]:
        for mid, tl in zip(pg["marker_ids"], pg["marker_tl_mm"]):
            by_id[mid] = (pg["page"], tl)
    return lay, by_id

def find_page(img, lay, by_id):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None, "no corner markers found"
    ids = ids.flatten()
    pages = [by_id[i][0] for i in ids if i in by_id]
    if not pages:
        return None, "markers are not QalamAI markers"
    page = max(set(pages), key=pages.count)
    mk = lay["pages"][0]["marker_size_mm"]
    src, dst = [], []
    for c, i in zip(corners, ids):
        if i not in by_id or by_id[i][0] != page:
            continue
        x, y = by_id[i][1]
        for (px, py), (dx, dy) in zip(c[0], [(0, 0), (mk, 0), (mk, mk), (0, mk)]):
            src.append((px, py)); dst.append(((x + dx) * PX_PER_MM, (y + dy) * PX_PER_MM))
    n_found = len(src) // 4
    if n_found < 3:
        return None, f"only {n_found} of 4 corner markers visible for page {page}"
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 3.0)
    W, Hh = [int(v * PX_PER_MM) for v in lay["page_size_mm"]]
    warped = cv2.warpPerspective(gray, H, (W, Hh), flags=cv2.INTER_AREA, borderValue=255)
    return (page, warped, n_found), None

def ink_ratio(crop):
    blur = cv2.GaussianBlur(crop, (3, 3), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    return float((th > 0).mean())

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

def writer_id(path):
    """W017-style ID if present; otherwise the PDF's file name (one PDF = one writer)
    or, for photos, the folder name (one folder = one writer)."""
    for part in [path.stem] + [q.name for q in path.parents]:
        m = re.search(r"W\d{2,4}", part, re.IGNORECASE)
        if m:
            return m.group(0).upper()
    if path.suffix.lower() == ".pdf":
        return path.stem
    return path.parent.name or path.stem

def read_inputs(path):
    """Yield (label, BGR image) for an image file or for every page of a PDF."""
    if path.suffix.lower() == ".pdf":
        try:
            import pymupdf
        except ImportError:
            print(f"[skip] {path.name}: install PyMuPDF to read PDFs (pip install pymupdf)"); return
        doc = pymupdf.open(str(path))
        for i, page in enumerate(doc):
            # ~300 dpi, but never more than ~3500 px on the long side (some apps make huge pages)
            zoom = min(300 / 72, 3508 / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
            a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
            a = cv2.cvtColor(a, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR) if pix.n >= 3 else a
            yield f"{path.name} (pdf page {i + 1})", a
    else:
        img = imread(str(path))
        if img is None:
            print(f"[skip] {path.name}: cannot read image"); return
        yield path.name, img

def safe(s):
    return re.sub(r'[\\/:*?"<>|\s]', "_", s)

def crop_box(warped, b):
    x0 = int((b["x"] + INSET_MM) * PX_PER_MM); y0 = int((b["y"] + INSET_MM) * PX_PER_MM)
    x1 = int((b["x"] + b["w"] - INSET_MM) * PX_PER_MM); y1 = int((b["y"] + b["h"] - INSET_MM) * PX_PER_MM)
    return warped[y0:y1, x0:x1]

FONT_CANDIDATES = ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                   "/Library/Fonts/Arial Unicode.ttf"]

def _font(size=14):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for f in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return None

def contact_sheet(items, cols=10, cell=110):
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * (cell + 22), cols * cell), 255, np.uint8)
    for k, (img, label, empty) in enumerate(items):
        r, c = divmod(k, cols)
        t = cv2.resize(img, (cell - 6, cell - 6), interpolation=cv2.INTER_AREA)
        y, x = r * (cell + 22), c * cell
        sheet[y + 3:y + cell - 3, x + 3:x + cell - 3] = t
        if empty:
            cv2.rectangle(sheet, (x + 3, y + 3), (x + cell - 4, y + cell - 4), 160, 2)
    font = _font(14)
    if font is not None:                       # Unicode labels (ʻ, ў, қ ...) via Pillow
        from PIL import Image, ImageDraw
        im = Image.fromarray(sheet); d = ImageDraw.Draw(im)
        for k, (_, label, empty) in enumerate(items):
            r, c = divmod(k, cols)
            d.text((c * cell + 4, r * (cell + 22) + cell), label + ("  (empty)" if empty else ""), font=font, fill=0)
        return np.array(im)
    for k, (_, label, _) in enumerate(items):  # fallback: ASCII only
        r, c = divmod(k, cols)
        cv2.putText(sheet, label.encode("ascii", "replace").decode(), (c * cell + 4, r * (cell + 22) + cell + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
    return sheet

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--layout", default=str(Path(__file__).with_name("layout.json")))
    ap.add_argument("--out", default="dataset_raw")
    ap.add_argument("--many-people", action="store_true",
                    help="one PDF/folder holds the extra word sheets of many people, one paper (2 sides) each")
    a = ap.parse_args()
    papers = {}           # --many-people: per PDF/folder, which person we are on and which pages they have
    lay, by_id = load_layout(a.layout)
    files = []
    for p in map(Path, a.inputs):
        if p.is_dir():
            files += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXT | {".pdf"})
        else:
            files.append(p)
    out = Path(a.out); (out / "qc").mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.csv"
    new = not man_path.exists()
    with open(man_path, "a", newline="", encoding="utf-8-sig") as mf:  # utf-8-sig: opens correctly in Excel
        w = csv.writer(mf)
        if new:
            w.writerow(["path", "kind", "script", "label", "base", "case", "rep", "writer", "page", "ink", "empty"])
        n_ok = n_fail = 0
        seen = set()
        if not new:   # re-run: skip pages already cut earlier, so new PDFs can be added any time
            with open(man_path, newline="", encoding="utf-8-sig") as old_mf:
                seen = {(r["writer"], int(r["page"])) for r in csv.DictReader(old_mf)}
        for f in files:
            writer = safe(writer_id(f))
            for src_name, img in read_inputs(f):
                res, err = find_page(img, lay, by_id)
                if err:
                    print(f"[FAIL] {src_name}: {err}"); n_fail += 1; continue
                page, warped, n_found = res
                if a.many_people and page >= 5:          # extra sheets: pages (5,6) (7,8) (9,10) = one paper
                    st = papers.setdefault(writer, {"n": 0, "cur": set()})
                    partner = page + 1 if page % 2 == 1 else page - 1
                    if not (len(st["cur"]) == 1 and partner in st["cur"]):
                        st["n"] += 1; st["cur"] = set()      # a new paper = a new person
                    st["cur"].add(page)
                    person = f"{writer}_P{st['n']:02d}"
                else:
                    person = writer
                if (person, page) in seen:
                    print(f"[skip] {src_name}: {person} page {page} is already cut — skipped")
                    continue
                seen.add((person, page)); n_ok += 1
                imwrite(str(out / "qc" / f"{person}_p{page}_straightened.png"), warped)
                items, n_empty = [], 0
                for b in lay["pages"][page - 1]["boxes"]:
                    crop = crop_box(warped, b)
                    ink = ink_ratio(crop)
                    empty = ink < EMPTY_INK
                    n_empty += empty
                    if b["kind"] == "letter":
                        d = out / "letters" / f"{b['script']}_{safe(b['base'])}_{b['case']}"
                        name = f"{person}_p{page}_{b['rep']}.png"
                        label = b["letter"]
                        row = [b["kind"], b["script"], b["letter"], b["base"], b["case"], b["rep"]]
                    else:
                        d = out / "words" / b["script"]
                        name = f"{person}_{safe(b['text'])}.png"
                        label = b["text"]
                        row = [b["kind"], b["script"], b["text"], "", "", ""]
                    d.mkdir(parents=True, exist_ok=True)
                    imwrite(str(d / name), crop)
                    w.writerow([str((d / name).relative_to(out))] + row + [person, page, round(ink, 4), int(empty)])
                    if b["kind"] == "letter":
                        items.append((crop, label, empty))
                if items:                                   # word-only pages have no letter sheet
                    imwrite(str(out / "qc" / f"{person}_p{page}.png"), contact_sheet(items))
                print(f"[ok]   {src_name} -> writer {person}, page {page}, {n_found}/4 markers, "
                      f"{len(lay['pages'][page-1]['boxes'])} boxes cut, {n_empty} empty")
                if n_empty > 0.5 * len(lay["pages"][page - 1]["boxes"]):
                    print(f"[WARN] {src_name}: more than half of the boxes are empty — check this page")

    with open(man_path, newline="", encoding="utf-8-sig") as mf:
        rows = [r for r in csv.DictReader(mf) if r["kind"] == "letter"]
    people = {r["writer"] for r in rows}
    with open(man_path, newline="", encoding="utf-8-sig") as f2:
        wrows = [r for r in csv.DictReader(f2) if r["kind"] == "word" and r["empty"] == "0"]
    print(f"\nDone: {n_ok} new pages cut, {n_fail} failed.")
    print(f"Letters: {sum(r['empty'] == '0' for r in rows)} letter pictures from {len(people)} people "
          f"({sum(r['empty'] == '1' for r in rows)} empty boxes).")
    print(f"Words: {len(wrows)} written words from {len({r['writer'] for r in wrows})} people.")
    print(f"Check sheets: {out / 'qc'}")

if __name__ == "__main__":
    main()

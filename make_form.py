"""QalamAI handwriting form generator.
Creates QalamAI_form.pdf (1 instruction page + 4 form pages) and layout.json
(box positions in mm from the page's top-left corner, used by the cutter)."""
import json, cv2
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))

PW, PH = 210.0, 297.0                       # A4 in mm
BOX, GAP, GAP_MID = 15.0, 1.5, 3.0          # letter box size, gap, gap between small and capital boxes
LABEL_W = 11.0
GROUP_W = LABEL_W + 5 * BOX + 3 * GAP + GAP_MID   # 92.5
X0 = (PW - (2 * GROUP_W + 5.0)) / 2               # left margin (10 mm)
X1 = X0 + GROUP_W + 5.0                           # second column of letter groups
ROW_PITCH = 17.5
GRID_TOP = 31.0
MK = 14.0                                   # ArUco marker size
MK_IN = 7.0                                 # marker distance from page edge
WORD_W, WORD_H, WORD_PITCH = GROUP_W, 15.0, 21.0

LATIN = ["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t",
         "u","v","x","y","z","oʻ","gʻ","ö","ğ","ş","ç"]
CYR = ["а","б","в","г","д","е","ё","ж","з","и","й","к","л","м","н","о","п","р","с","т",
       "у","ф","х","ц","ч","ш","ъ","ь","э","ю","я","ў","қ","ғ","ҳ"]
WORDS_CYR = ["Ўзбекистон","шаҳар","ғишт","қўл","чой","Тошкент","ёмғир","юлдуз"]
WORDS_OLD = ["Oʻzbekiston","shahar","gʻisht","qoʻl","choy","Toshkent","yomgʻir","yulduz"]
WORDS_NEW = ["Özbekiston","şahar","ğişt","qöl","çoy","Toşkent","yomğir","yulduz"]

PAGES = [
    dict(n=1, script="lat", title="Latin letters (1/2)", letters=LATIN[:26], words=[]),
    dict(n=2, script="lat", title="Latin letters (2/2) + words", letters=LATIN[26:],
         words=[("Words — current Latin", "old", WORDS_OLD), ("Words — NEW Latin alphabet", "new", WORDS_NEW)]),
    dict(n=3, script="cyr", title="Cyrillic letters (1/2)", letters=CYR[:26], words=[]),
    dict(n=4, script="cyr", title="Cyrillic letters (2/2) + words", letters=CYR[26:],
         words=[("Words — Cyrillic", "cyr", WORDS_CYR)]),
]

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

def upper(ch):
    return ch[0].upper() + ch[1:]

def Y(y_mm):            # top-based mm -> reportlab points
    return (PH - y_mm) * mm

def draw_marker(c, mid, x, y):
    img = cv2.aruco.generateImageMarker(ARUCO, mid, 6)  # 6x6 cells incl. black border
    cell = MK / 6
    c.setFillGray(0)
    for r in range(6):
        for col in range(6):
            if img[r, col] < 128:
                c.rect((x + col * cell) * mm, Y(y + (r + 1) * cell), cell * mm, cell * mm, stroke=0, fill=1)

def marker_corners(page_n):
    ids = [4 * (page_n - 1) + k for k in range(4)]          # TL, TR, BR, BL
    pos = [(MK_IN, MK_IN), (PW - MK_IN - MK, MK_IN),
           (PW - MK_IN - MK, PH - MK_IN - MK), (MK_IN, PH - MK_IN - MK)]
    return list(zip(ids, pos))

def text(c, s, x, y, size=9, font="DV", gray=0, anchor="l"):
    c.setFont(font, size); c.setFillGray(gray)
    if anchor == "c": c.drawCentredString(x * mm, Y(y), s)
    elif anchor == "r": c.drawRightString(x * mm, Y(y), s)
    else: c.drawString(x * mm, Y(y), s)

def box(c, x, y, w, h, gray=0.55, lw=0.6):
    c.setStrokeGray(gray); c.setLineWidth(lw)
    c.rect(x * mm, Y(y + h), w * mm, h * mm, stroke=1, fill=0)

def instructions_page(c):
    text(c, "QalamAI — handwriting form", 20, 30, 20, "DVB")
    text(c, "SOC4040 Artificial Intelligence · Inha University in Tashkent · team project", 20, 38, 10, gray=0.35)
    lines = [
        ("What this is", True),
        ("We are teaching an AI to read handwritten Uzbek in Cyrillic, the current Latin and the NEW", False),
        ("Latin alphabet (ö, ğ, ş, ç). Your handwriting helps it learn. It takes about 15–20 minutes.", False),
        ("", False),
        ("How to fill it in", True),
        ("1.  Do not write your name anywhere. Leave the Writer ID box empty.", False),
        ("2.  Use a black or dark blue pen. No pencil, no thick marker.", False),
        ("3.  In each row: write the printed letter 3 times SMALL (first 3 boxes)", False),
        ("     and 2 times CAPITAL (last 2 boxes).", False),
        ("4.  Use your normal handwriting — do not copy the printed font.", False),
        ("5.  Keep each letter inside its box and do not touch the box edges.", False),
        ("6.  Do not forget the marks (oʻ gʻ · ö ğ ş ç · ў ғ · ё й) and the TAILS on қ and ҳ.", False),
        ("     Write oʻ and gʻ the way YOU normally do (e.g. mark on top, as taught at school).", False),
        ("7.  Mistake? Cross the whole box out with a big X and move on. Do not write a second", False),
        ("     letter in the same box.", False),
        ("8.  Words: copy each word into the box under it in your NORMAL handwriting,", False),
        ("     the way you write every day (joined letters are fine). Stay inside the box.", False),
        ("9.  Do not fold the sheets and do not write on the black corner squares.", False),
        ("", False),
        ("Your data", True),
        ("Only your handwriting is kept — no name or other personal details.", False),
        ("The anonymous letter images are used for this student project and may be shared as an", False),
        ("open research dataset. Tick the box on page 1 if you agree.", False),
        ("", False),
        ("For the team — scanning", True),
        ("Scan at 300 dpi, or photograph each page flat from straight above in good daylight.", False),
        ("All four black corner squares must be fully visible. One page = one image file.", False),
        ("Print pages 2–5 double-sided (flip on long edge) = 2 sheets per writer; this page only once.", False),
        ("Scanner apps: filter Original or Grayscale (not B&W). Export ONE PDF per writer (any file name).", False),
    ]
    y = 52
    for s, head in lines:
        if head:
            text(c, s, 20, y, 12, "DVB"); y += 7
        else:
            text(c, s, 20, y, 10.5); y += 6
    # sample row
    y += 6
    text(c, "Example row:", 20, y, 10.5, "DVB"); y += 4
    x = 20
    c.setFont("DV", 11); c.setFillGray(0)
    c.drawCentredString((x + LABEL_W / 2) * mm, Y(y + 6.5), "a")
    c.drawCentredString((x + LABEL_W / 2) * mm, Y(y + 12.5), "A")
    bx = x + LABEL_W
    sample = ["a", "a", "a", "A", "A"]
    for i in range(5):
        box(c, bx, y, BOX, BOX)
        c.setFont("DV", 22); c.setFillGray(0.25)
        c.drawCentredString((bx + BOX / 2) * mm, Y(y + 11), sample[i])
        bx += BOX + (GAP_MID if i == 2 else GAP)
    text(c, "small × 3", x + LABEL_W + 1.5 * BOX + GAP, y - 1.5, 8, gray=0.4, anchor="c")
    text(c, "capital × 2", x + LABEL_W + 4 * BOX + 2 * GAP + GAP_MID, y - 1.5, 8, gray=0.4, anchor="c")
    c.showPage()

def form_page(c, p, layout):
    n = p["n"]
    for mid, (mx, my) in marker_corners(n):
        draw_marker(c, mid, mx, my)
    # header
    text(c, f"QalamAI handwriting form · page {n}/4 · {p['title']}", 25, 12.5, 10, "DVB")
    text(c, "Writer ID:", 25, 20, 10)
    box(c, 44, 15.5, 28, 6.5, gray=0.3)
    if n == 1:
        box(c, 80, 16.2, 4, 4, gray=0.3)
        text(c, "I agree my anonymous handwriting may be used and shared for research", 85.5, 19.6, 7.5)
    else:
        text(c, "3 × small, 2 × capital · inside the box · not touching the edges", 80, 20, 8, gray=0.35)
    page = dict(page=n, marker_ids=[m for m, _ in marker_corners(n)],
                marker_tl_mm=[list(pos) for _, pos in marker_corners(n)], marker_size_mm=MK, boxes=[])
    # column captions
    for gx in (X0, X1):
        text(c, "small × 3", gx + LABEL_W + 1.5 * BOX + GAP, GRID_TOP - 1.5, 7, gray=0.45, anchor="c")
        text(c, "capital × 2", gx + LABEL_W + 4 * BOX + 2 * GAP + GAP_MID + 0.75, GRID_TOP - 1.5, 7, gray=0.45, anchor="c")
    letters = p["letters"]
    y = GRID_TOP
    for i, ch in enumerate(letters):
        gx = X0 if i % 2 == 0 else X1
        if i % 2 == 0 and i > 0:
            y += ROW_PITCH
        # label: small over capital
        c.setFont("DV", 11); c.setFillGray(0)
        c.drawCentredString((gx + LABEL_W / 2) * mm, Y(y + 6.3), ch)
        c.drawCentredString((gx + LABEL_W / 2) * mm, Y(y + 12.8), upper(ch))
        bx = gx + LABEL_W
        for k in range(5):
            box(c, bx, y, BOX, BOX)
            case = "small" if k < 3 else "capital"
            page["boxes"].append(dict(kind="letter", script=p["script"], letter=ch if k < 3 else upper(ch),
                                      base=ch, case=case, rep=(k if k < 3 else k - 3) + 1,
                                      x=round(bx, 3), y=round(y, 3), w=BOX, h=BOX))
            bx += BOX + (GAP_MID if k == 2 else GAP)
    y += ROW_PITCH
    for title, wscript, words in p["words"]:
        y += 3.5
        text(c, title + " — copy each word in your NORMAL handwriting (joined is fine)", X0, y, 9, "DVB")
        y += 2.5
        for j, w in enumerate(words):
            gx = X0 if j % 2 == 0 else X1
            if j % 2 == 0 and j > 0:
                y += WORD_PITCH
            text(c, w, gx + 1, y + 3.2, 9.5, gray=0.2)
            box(c, gx, y + 4.5, WORD_W, WORD_H)
            page["boxes"].append(dict(kind="word", script=wscript, text=w,
                                      x=round(gx, 3), y=round(y + 4.5, 3), w=WORD_W, h=WORD_H))
        y += WORD_PITCH
    text(c, "QalamAI · keep the four black squares clean and visible", PW / 2, PH - 11, 7, gray=0.5, anchor="c")
    layout["pages"].append(page)
    c.showPage()


# ---- extra word sheets: many DIFFERENT real words, written naturally (for the word reader) ----
SHEETS = ["A", "B", "C"]
SECTIONS = [("Cyrillic", "cyr"), ("current Latin (oʻ gʻ sh ch)", "old"), ("NEW Latin (ö ğ ş ç)", "new")]
WORDS_PER_SECTION = 6

def extra_word_pages():
    """3 sheets x 2 pages x 3 scripts x 6 words = 108 different words.
    Words are picked so that each script section set covers every letter (rare letters first)."""
    from words_vocab import CYR_WORDS, forms
    from train_words import model_label
    skip = {w.lower() for w in WORDS_CYR}
    words = list(dict.fromkeys(w for w in CYR_WORDS if w.lower() not in skip and len(w) <= 10))
    hard = set("ўқғҳшчёюяцжхфэйеъь")
    def text_of(w, scr):
        t = {a: t for a, t, _ in forms(w)}.get(scr)
        if t and scr == "old":                                  # print the CURRENT Latin spelling
            t = t.replace("ö", "oʻ").replace("Ö", "Oʻ").replace("ğ", "gʻ").replace("Ğ", "Gʻ")
        return t
    order = [scr for _ in range(len(SHEETS) * 2) for _, scr in SECTIONS]
    seen = {scr: set() for _, scr in SECTIONS}
    sections, used = [], set()
    for scr in order:
        sec = []
        for _ in range(WORDS_PER_SECTION):
            best = None
            for w in words:
                if w in used or (scr != "cyr" and set(w) & set("ъь")):
                    continue
                t = text_of(w, scr)
                if not t:
                    continue
                lab = set(model_label(t, scr))
                key = (len(lab - seen[scr]), len(set(w.lower()) & hard), -len(w), w)
                if best is None or key > best[0]:
                    best = (key, w, t, lab)
            _, w, t, lab = best
            used.add(w); seen[scr] |= lab; sec.append(t)
        sections.append(sec)
    pages, k = [], 0
    for si, sheet in enumerate(SHEETS):
        for side in range(2):
            n = 5 + si * 2 + side
            ws = []
            for title, scr in SECTIONS:
                ws.append((f"Words — {title}", scr, sections[k])); k += 1
            pages.append(dict(n=n, script="mix", title=f"EXTRA words · sheet {sheet} ({side + 1}/2)",
                              letters=[], words=ws, sheet=sheet))
    return pages

def extra_page(c, p, layout):
    n = p["n"]
    for mid, (mx, my) in marker_corners(n):
        draw_marker(c, mid, mx, my)
    text(c, f"QalamAI handwriting form · page {n} · {p['title']}", 25, 12.5, 10, "DVB")
    text(c, "Writer ID:", 25, 20, 10)
    box(c, 44, 15.5, 28, 6.5, gray=0.3)
    if n % 2 == 1:                                       # first side of each sheet: consent, like form page 1
        box(c, 80, 16.2, 4, 4, gray=0.3)
        text(c, "I agree my anonymous handwriting may be used and shared for research", 85.5, 19.6, 7.5)
    else:
        text(c, "write like you write every day · joined letters are fine · stay inside the box", 80, 20, 8, gray=0.35)
    page = dict(page=n, marker_ids=[m for m, _ in marker_corners(n)],
                marker_tl_mm=[list(pos) for _, pos in marker_corners(n)], marker_size_mm=MK, boxes=[])
    y = GRID_TOP - 6
    for title, wscript, words in p["words"]:
        y += 3.5
        text(c, title + " — your NORMAL handwriting", X0, y, 9, "DVB")
        y += 2.5
        for j, w in enumerate(words):
            gx = X0 if j % 2 == 0 else X1
            if j % 2 == 0 and j > 0:
                y += WORD_PITCH
            text(c, w, gx + 1, y + 3.2, 9.5, gray=0.2)
            box(c, gx, y + 4.5, WORD_W, WORD_H)
            page["boxes"].append(dict(kind="word", script=wscript, text=w,
                                      x=round(gx, 3), y=round(y + 4.5, 3), w=WORD_W, h=WORD_H))
        y += WORD_PITCH
    text(c, "QalamAI · keep the four black squares clean and visible", PW / 2, PH - 11, 7, gray=0.5, anchor="c")
    layout["pages"].append(page)
    c.showPage()

def main():
    layout = dict(page_size_mm=[PW, PH], aruco_dict="DICT_4X4_50", pages=[])
    c = canvas.Canvas("QalamAI_form.pdf", pagesize=A4)
    c.setTitle("QalamAI handwriting form"); c.setAuthor("QalamAI team")
    instructions_page(c)
    for p in PAGES:
        form_page(c, p, layout)
    c.save()
    c2 = canvas.Canvas("QalamAI_extra_words.pdf", pagesize=A4)
    c2.setTitle("QalamAI extra word sheets A, B, C"); c2.setAuthor("QalamAI team")
    for p in extra_word_pages():
        extra_page(c2, p, layout)
    c2.save()
    with open("layout.json", "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=1)
    nb = sum(1 for pg in layout["pages"] for b in pg["boxes"] if b["kind"] == "letter")
    nw = sum(1 for pg in layout["pages"] for b in pg["boxes"] if b["kind"] == "word")
    print("letter boxes:", nb, "word boxes:", nw)
    for pg in layout["pages"]:
        print("page", pg["page"], "last box bottom y =", max(b["y"] + b["h"] for b in pg["boxes"]))

main()

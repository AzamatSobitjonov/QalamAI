"""QalamAI "the other way": printed text -> handwriting picture in the NEW alphabet.

Any Uzbek text (Cyrillic, current Latin or new Latin) is first changed to the new alphabet by
converter.py. Then every letter is taken from ONE volunteer's REAL handwritten letters (the letter
boxes of the form) and the letters are glued into words - the same trick we use to make practice
words for training the word AI (word_data.py).

    python handwrite.py "Тошкент - Ўзбекистон пойтахти" --out hand.png
    python handwrite.py --file my_text.txt --out hand.png
    python handwrite.py --list                      (whose letters can be used)
    python handwrite.py "Salom dunyo" --writer W001 --out hand.png

Honest limits: the letters are glued pictures, not real joined pen strokes; each letter has only
3 small + 2 capital samples per person, so letters repeat; digits and punctuation are not
handwritten by our volunteers, so they are drawn with a simple script font.
"""
import argparse, csv, random
from pathlib import Path
import cv2, numpy as np
from common import imwrite
from converter import to_new_latin
from word_data import WordMaker

FALLBACK = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
ASCII_MARKS = {"—": "-", "–": "-", "ʼ": "'", "‘": "'", "’": "'", "«": '"', "»": '"', "“": '"', "”": '"', "…": "..."}


def letter_writers(raw_dirs, fonts=False):
    """People (and optionally fonts) who have letter pictures in the cut_forms.py folders."""
    out = set()
    for d in map(Path, raw_dirs):
        mf = d / "manifest.csv"
        if mf.exists():
            for r in csv.DictReader(open(mf, encoding="utf-8-sig")):
                if r["kind"] == "letter" and r["empty"] != "1" and (fonts or not r["writer"].startswith("font_")):
                    out.add(r["writer"])
    return sorted(out)


def load_maker(raw_dirs=("dataset_raw",), writers=None):
    writers = writers or letter_writers(raw_dirs)
    return WordMaker([d for d in raw_dirs if (Path(d) / "manifest.csv").exists()], set(writers))


def coverage(maker, writer, text):
    need = {c.lower() for c in text if c.isalpha()}
    have = {k[2] for k in maker.letters if k[0] == writer and k[1] == "lat"}
    return len(need & have) / max(len(need), 1)


def _fallback(ch, box_h):
    """A digit / punctuation mark in a simple script font, same height as the letter boxes."""
    scale = box_h / 75
    th = max(2, int(box_h / 28))
    (w, _), _ = cv2.getTextSize(ch, FALLBACK, scale, th)
    img = np.zeros((box_h, w + 2 * th + 2), np.uint8)
    cv2.putText(img, ch, (th, int(box_h * 0.72)), FALLBACK, scale, 255, th, cv2.LINE_AA)
    return img.astype(np.float32) / 255


def handwrite(text, maker, writer=None, seed=None, width=1800, joined=True):
    """Returns (white-paper picture with dark ink, writer used, letters that had no handwriting)."""
    rng = random.Random(seed)
    maker.rng = rng
    new = to_new_latin(text)
    if writer is None:
        best = max(coverage(maker, w, new) for w in maker.hand)
        writer = rng.choice([w for w in maker.hand if coverage(maker, w, new) == best])
    box_h = int(np.median([g.shape[0] for k, gs in maker.letters.items() if k[0] == writer for g in gs]))
    shear = rng.uniform(-0.12, 0.12)                       # one slant for the whole page, like a person
    missing, lines = set(), []
    for para in new.split("\n"):
        line, line_w = [], 0
        for word in para.split():
            glyphs = []
            for i, ch in enumerate(word):
                ch = ASCII_MARKS.get(ch, ch)
                g = maker._glyph(writer, "new", ch, False) if ch.isalpha() else None
                if g is None:
                    if ch.isalpha():
                        missing.add(ch)
                    g = _fallback(ch, box_h) if ch.isascii() else None
                if g is None:
                    continue
                s = rng.uniform(0.95, 1.05)
                g = cv2.resize(g, (max(2, int(g.shape[1] * s)), box_h))
                glyphs.append(g)
            if not glyphs:
                continue
            ww = sum(g.shape[1] for g in glyphs) + 20
            canvas = np.zeros((box_h + 10, ww), np.float32)
            x = 0
            for k, g in enumerate(glyphs):
                if k > 0:
                    x += -int(rng.uniform(0.04, 0.14) * min(g.shape[1], glyphs[k - 1].shape[1])) if joined \
                        else int(rng.uniform(0.05, 0.12) * box_h)
                x = max(0, x)
                y = 5 + rng.randint(-2, 2)
                reg = canvas[y:y + g.shape[0], x:x + g.shape[1]]
                canvas[y:y + g.shape[0], x:x + g.shape[1]] = np.maximum(reg, g[:reg.shape[0], :reg.shape[1]])
                x += g.shape[1]
            canvas = canvas[:, :x + 4]
            if line and line_w + canvas.shape[1] > width:
                lines.append(line); line, line_w = [], 0
            line.append(canvas); line_w += canvas.shape[1] + int(0.35 * box_h)
        lines.append(line)
    gap, pitch = int(0.35 * box_h), int(0.95 * box_h)
    page_w = max([sum(c.shape[1] for c in l) + gap * (len(l) - 1) for l in lines if l] + [10]) + 80
    page = np.zeros((pitch * len(lines) + box_h // 2 + 60, page_w), np.float32)
    for li, line in enumerate(lines):
        x, y = 40, 30 + li * pitch
        for c in line:
            reg = page[y:y + c.shape[0], x:x + c.shape[1]]
            page[y:y + c.shape[0], x:x + c.shape[1]] = np.maximum(reg, c[:reg.shape[0], :reg.shape[1]])
            x += c.shape[1] + gap
    h, w = page.shape
    page = cv2.warpAffine(page, np.float32([[1, shear, -shear * h / 2], [0, 1, 0]]), (w, h))
    ys, xs = np.nonzero(page > 0.1)
    if len(xs):
        page = page[max(0, ys.min() - 30):ys.max() + 30, max(0, xs.min() - 30):xs.max() + 30]
    return (255 - np.clip(page, 0, 1) * 230).astype(np.uint8), writer, missing


def main():
    ap = argparse.ArgumentParser(description="printed text -> handwriting in the new alphabet")
    ap.add_argument("text", nargs="?", help="the text (or use --file)")
    ap.add_argument("--file", help="a .txt file with the text")
    ap.add_argument("--raw", nargs="+", default=["dataset_raw"], help="cut_forms.py folders with letter boxes")
    ap.add_argument("--writer", help="whose letters to use (default: the person who has the most letters needed)")
    ap.add_argument("--separate", action="store_true", help="small gaps between letters instead of joined")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--width", type=int, default=1800, help="line width in pixels")
    ap.add_argument("--out", default="handwriting.png")
    ap.add_argument("--list", action="store_true", help="show whose letters can be used")
    a = ap.parse_args()
    people = letter_writers(a.raw)
    if a.list or not (a.text or a.file):
        print("People with letters:", ", ".join(people) or "none - run cut_forms.py first")
        return
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    if a.writer and a.writer not in people:
        raise SystemExit(f"Unknown writer {a.writer}. Known: {', '.join(people)}")
    maker = load_maker(a.raw, [a.writer] if a.writer else people)
    img, writer, missing = handwrite(text, maker, a.writer, a.seed, a.width, joined=not a.separate)
    imwrite(a.out, img)
    print(f"New alphabet: {to_new_latin(text)}")
    print(f"Handwriting of: {writer}.  Saved: {a.out}")
    if missing:
        print(f"No handwritten picture for: {' '.join(sorted(missing))} (drawn with a simple font)")


if __name__ == "__main__":
    main()

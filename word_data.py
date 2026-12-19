"""Practice words for the word-reading AI, glued together from people's REAL single letters.

Each word is made from ONE person's letters, so it looks like their handwriting.
60% of the words are glued so the letters touch/overlap (like joined handwriting),
40% with small gaps. The real words people wrote on the form are NOT used here -
they are kept for the honest test.
"""
import csv, random
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from common import imread, imwrite
from words_vocab import sample

H = 48            # every word picture is scaled to this height


def ink_map(gray):
    """Grey picture -> float map, 1 = ink, 0 = paper (lighting evened out, specks removed)."""
    h, w = gray.shape
    k = max(15, (min(h, w) // 3) | 1)
    bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (k, k), 0).astype(np.float32) + 1
    norm = np.clip(gray.astype(np.float32) / bg * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (norm < min(t, 200)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    min_area = max(6, int(0.0002 * h * w))
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        touches = x == 0 or y == 0 or x + bw == w or y + bh == h
        border_line = touches and ((bw > 0.4 * w and bh < 0.1 * h) or (bh > 0.35 * h and bw < 0.08 * w))
        if area >= min_area and not border_line:
            keep[lab == i] = 1
    ink = (255 - norm).astype(np.float32) / 255 * keep
    m = ink.max()
    return ink / m if m > 0 else ink


def to_model_size(ink, max_w=640, pad=4):
    """Crop to the ink, scale to height H, keep the shape. Returns None if empty."""
    ys, xs = np.nonzero(ink > 0.15)
    if len(xs) == 0:
        return None
    ink = ink[max(0, ys.min() - pad):ys.max() + 1 + pad, max(0, xs.min() - pad):xs.max() + 1 + pad]
    h, w = ink.shape
    nw = max(8, min(max_w, int(round(w * H / h))))
    return cv2.resize(ink, (nw, H), interpolation=cv2.INTER_AREA)


class WordMaker:
    def __init__(self, raw_dirs, writers, seed=0):
        """raw_dirs: folders made by cut_forms.py / font_letters.py. writers: whose letters to use."""
        self.rng = random.Random(seed)
        self.letters = defaultdict(list)          # (writer, script, base, case) -> [ink crops]
        for d in map(Path, raw_dirs):
            with open(d / "manifest.csv", newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r["kind"] != "letter" or r["empty"] == "1" or r["writer"] not in writers:
                        continue
                    g = imread(str(d / r["path"]), cv2.IMREAD_GRAYSCALE)
                    if g is None:
                        continue
                    ink = ink_map(g)
                    cols = np.nonzero(ink.max(0) > 0.15)[0]
                    if len(cols) == 0:
                        continue
                    self.letters[(r["writer"], r["script"], r["base"], r["case"])].append(
                        ink[:, cols.min():cols.max() + 1])
        self.hand = sorted({k[0] for k in self.letters if not k[0].startswith("font_")})
        self.fonts = sorted({k[0] for k in self.letters if k[0].startswith("font_")})

    def _glyph(self, writer, style, ch, first):
        script = "cyr" if style == "cyr" else "lat"
        base = ch.lower()
        if style == "old":
            base = {"ö": "oʻ", "ğ": "gʻ"}.get(base, base)
        case = "capital" if (ch.isupper() or (first and self.rng.random() < 0.15)) else "small"
        opts = self.letters.get((writer, script, base, case)) or self.letters.get((writer, script, base, "small"))
        return self.rng.choice(opts) if opts else None

    def make(self, writer=None, word=None):
        """Returns (picture HxW float 0..1, label) or (None, None) if a letter is missing."""
        rng = self.rng
        if writer is None:
            pool = self.hand if (self.hand and (not self.fonts or rng.random() < 0.75)) else self.fonts
            writer = rng.choice(pool)
        style, text, label = word or sample(rng)
        glyphs = []
        for i, ch in enumerate(text):
            g = self._glyph(writer, style, ch, i == 0)
            if g is None:
                return None, None
            s = rng.uniform(0.93, 1.07)
            g = cv2.resize(g, (max(2, int(g.shape[1] * s)), max(2, int(g.shape[0] * s))))
            glyphs.append(g)
        joined = rng.random() < 0.6
        heights = [g.shape[0] for g in glyphs]
        canvas = np.zeros((max(heights) + 20, sum(g.shape[1] for g in glyphs) + len(glyphs) * max(heights) // 6
                           + max(heights) // 2 + 40), np.float32)
        x = 10
        for k, g in enumerate(glyphs):
            y = 10 + (max(heights) - g.shape[0]) // 2 + rng.randint(-3, 3)
            if k > 0:
                if joined:
                    x -= int(rng.uniform(0.0, 0.22) * min(g.shape[1], glyphs[k - 1].shape[1]))
                else:
                    x += int(rng.uniform(0.06, 0.3) * max(heights) * 0.5)
            x = max(0, x)
            region = canvas[y:y + g.shape[0], x:x + g.shape[1]]
            canvas[y:y + g.shape[0], x:x + g.shape[1]] = np.maximum(region, g[:region.shape[0], :region.shape[1]])
            x += g.shape[1]
        # slant, pen thickness
        shear = rng.uniform(-0.2, 0.2)
        h, w = canvas.shape
        M = np.float32([[1, shear, -shear * h / 2 + h * 0.1], [0, 1, 0]])
        canvas = cv2.warpAffine(canvas, M, (w, h))
        if rng.random() < 0.3:
            canvas = cv2.dilate(canvas, np.ones((2, 2), np.uint8))
        img = to_model_size(canvas)
        if img is None:
            return None, None
        img = np.clip(img * rng.uniform(0.7, 1.0) + np.abs(np.random.normal(0, 0.03, img.shape)), 0, 1)
        return img.astype(np.float32), label


def real_word(gray):
    """A real word picture (form box or photo) -> same format as the practice words."""
    return to_model_size(ink_map(gray))


class FontWordMaker:
    """Whole words written with free HANDWRITING fonts (Google Fonts, SIL Open Font License, folder
    fonts_hand/). The font draws the whole word, so script fonts really join the letters - unlike our
    glued letters. Synthetic data: it adds handwriting STYLES, it does not replace real people."""

    APOS = ["ʻ", "‘", "'"]                       # oʻ / gʻ: the first apostrophe the font has

    def __init__(self, font_dir="fonts_hand", seed=0):
        from fontTools.ttLib import TTFont
        self.rng = random.Random(seed)
        self.fonts = []
        for f in sorted(Path(font_dir).glob("*.[ot]tf")):
            try:
                self.fonts.append((str(f), {chr(c) for c in TTFont(str(f)).getBestCmap()}))
            except Exception as e:
                print(f"[skip font] {f.name}: {e}")
        self._cache = {}

    def _font(self, path, size):
        from PIL import ImageFont
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size)
        return self._cache[key]

    def make(self, word=None):
        """Returns (picture HxW float 0..1, label) or (None, None)."""
        from PIL import Image, ImageDraw
        rng = self.rng
        if not self.fonts:
            return None, None
        for _ in range(20):
            style, text, label = word or sample(rng)
            path, cmap = rng.choice(self.fonts)
            if style == "old":                       # people write oʻ / gʻ in the current Latin alphabet
                ap = next((a for a in self.APOS if a in cmap), "'")
                text = text.replace("ö", "o" + ap).replace("Ö", "O" + ap).replace("ğ", "g" + ap).replace("Ğ", "G" + ap)
            if rng.random() < 0.1:
                text = text[:1].upper() + text[1:]
            if not all(c in cmap for c in text):
                continue
            size = rng.randint(44, 80)
            font = self._font(path, size)
            x0, y0, x1, y1 = font.getbbox(text)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            pad = size // 3
            img = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
            ImageDraw.Draw(img).text((pad - x0, pad - y0), text, fill=255, font=font)
            ink = np.asarray(img, np.float32) / 255
            r = rng.random()                         # pen thickness
            if r < 0.3:
                ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))
            elif r < 0.45 and size > 60:
                ink = cv2.erode(ink, np.ones((2, 2), np.uint8))
            h, w = ink.shape                         # slant + a little rotation + squeeze
            sh, ang, sq = rng.uniform(-0.25, 0.25), rng.uniform(-3, 3), rng.uniform(0.85, 1.15)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            M[0, 1] += sh; M[0, 0] *= sq; M[0, 2] += -sh * h / 2 + (1 - sq) * w / 2
            ink = cv2.warpAffine(ink, M, (int(w * 1.3) + 4, h))
            if rng.random() < 0.3:
                ink = cv2.GaussianBlur(ink, (3, 3), 0)
            im = to_model_size(ink)
            if im is not None and im.shape[1] // 4 >= 2 * len(label) + 1:
                return im, label
        return None, None

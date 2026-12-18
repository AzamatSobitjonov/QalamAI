"""QalamAI printed letters: types every letter in many computer fonts and saves
the pictures in the same format as the cut form boxes (so clean.py works on them).
Extra training data for free + lets the AI read printed text.

    python font_letters.py --out dataset_fonts
    python clean.py --raw dataset_fonts --out dataset_fonts_clean
"""
import argparse, csv, random, re, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

LATIN = ["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t",
         "u","v","x","y","z","oʻ","gʻ","ö","ğ","ş","ç"]
CYR = ["а","б","в","г","д","е","ё","ж","з","и","й","к","л","м","н","о","п","р","с","т",
       "у","ф","х","ц","ч","ш","ъ","ь","э","ю","я","ў","қ","ғ","ҳ"]
FONT_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
             str(Path.home() / ".local/share/fonts"), "C:/Windows/Fonts",
             "/Library/Fonts", "/System/Library/Fonts"]
BOX = 148   # same size as a cut box (15 mm box, 12 px/mm, minus the inset)


def upper(ch):
    return ch[0].upper() + ch[1:]


def covered(font_path, chars):
    from fontTools.ttLib import TTFont
    try:
        cmap = TTFont(font_path, fontNumber=0, lazy=True).getBestCmap() or {}
    except Exception:
        return False
    return all(ord(c) in cmap for s in chars for c in s)


def render(font_path, text, rng):
    img = Image.new("L", (BOX * 2, BOX * 2), 255)
    d = ImageDraw.Draw(img)
    size = int(BOX * rng.uniform(0.45, 0.62))
    f = ImageFont.truetype(font_path, size)
    d.text((BOX, BOX), text, font=f, fill=int(rng.uniform(10, 70)), anchor="mm")
    img = img.rotate(rng.uniform(-6, 6), resample=Image.BICUBIC, fillcolor=255)
    dx, dy = rng.uniform(-8, 8), rng.uniform(-8, 8)
    img = img.crop((BOX // 2 + dx, BOX // 2 + dy, BOX // 2 + dx + BOX, BOX // 2 + dy + BOX))
    a = np.array(img, np.float32)
    paper = rng.uniform(195, 240)
    a = paper - (255 - a) * (paper / 255)                      # ink on greyish paper
    a += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 4, a.shape)
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return out.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.8)))


def safe(s):
    return re.sub(r'[\\/:*?"<>|\s]', "_", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset_fonts")
    ap.add_argument("--fonts", nargs="*", help="font files or folders (default: system fonts)")
    ap.add_argument("--max-fonts", type=int, default=30)
    ap.add_argument("--variants", type=int, default=1, help="pictures per letter per font")
    a = ap.parse_args()
    rng = random.Random(42)
    paths = []
    for d in (a.fonts or FONT_DIRS):
        p = Path(d)
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            paths += [q for q in p.rglob("*") if q.suffix.lower() in (".ttf", ".otf")]
    fonts = {}
    paths = [q for q in paths if "unifont" not in q.name.lower()]   # pixel font, not realistic
    for p in sorted(set(paths)):
        scripts = [s for s, letters in (("lat", LATIN), ("cyr", CYR))
                   if covered(str(p), letters + [upper(x) for x in letters])]
        if scripts:
            fonts[p] = scripts
    # variety: take fonts from as many different families as possible (round-robin)
    families = {}
    for fp, sc in fonts.items():
        families.setdefault(re.split(r"[-_ ]", fp.stem)[0].lower(), []).append((fp, sc))
    picked = []
    while len(picked) < a.max_fonts and any(families.values()):
        for fam in list(families):
            if families[fam] and len(picked) < a.max_fonts:
                picked.append(families[fam].pop(0))
    fonts = dict(picked)
    if not fonts:
        sys.exit("No fonts with Uzbek letters found. Pass --fonts <folder>.")
    out = Path(a.out)
    rows = []
    for p, scripts in fonts.items():
        writer = "font_" + safe(p.stem)
        for script in scripts:
            for base in (LATIN if script == "lat" else CYR):
                for case, text in (("small", base), ("capital", upper(base))):
                    for k in range(1, a.variants + 1):
                        img = render(str(p), text, rng)
                        rel = Path("letters") / f"{script}_{safe(base)}_{case}" / f"{writer}_{k}.png"
                        (out / rel.parent).mkdir(parents=True, exist_ok=True)
                        img.save(out / rel)
                        rows.append([str(rel), "letter", script, text, base, case, k, writer, 0, "", 0])
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "kind", "script", "label", "base", "case", "rep", "writer", "page", "ink", "empty"])
        w.writerows(rows)
    print(f"Done: {len(fonts)} fonts, {len(rows)} printed letter pictures -> {out}")
    for p, s in fonts.items():
        print(f"  {p.name}: {', '.join(s)}")


if __name__ == "__main__":
    main()

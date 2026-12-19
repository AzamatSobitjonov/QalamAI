"""QalamAI word reader (CRNN + CTC): reads a whole word, joined or not, without cutting it into letters.
Trained from scratch ONLY on practice words glued from people's single letters (word_data.py).
The real words people wrote on the form are the test - the model never trains on them.

    python train_words.py --raw dataset_raw dataset_fonts --split split --steps 6000
    -> models/words.pt
The people split (train / val / test) comes from make_split.py, so it matches the letter model.
"""
import argparse, csv, random, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn
from common import imread, imwrite
from converter import to_new_latin
from word_data import WordMaker, real_word, H
from words_vocab import LAT_CHARS, CYR_CHARS

CHARSET = sorted(set(LAT_CHARS + CYR_CHARS))           # index 0 is the CTC "blank"


class CRNN(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        def cbr(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        self.cnn = nn.Sequential(*cbr(1, 32), nn.MaxPool2d(2),            # 48 -> 24, width /2
                                 *cbr(32, 64), nn.MaxPool2d(2),           # 24 -> 12, width /4
                                 *cbr(64, 128), *cbr(128, 128), nn.MaxPool2d((2, 1)),   # 12 -> 6
                                 *cbr(128, 256), *cbr(256, 256), nn.MaxPool2d((2, 1)),  # 6 -> 3
                                 nn.Conv2d(256, 256, (3, 1)), nn.BatchNorm2d(256), nn.ReLU())  # 3 -> 1
        self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(256, n_out)

    def forward(self, x):                      # x: B x 1 x 48 x W
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)   # T x B x 256 (T = W/4)
        return self.fc(self.rnn(f)[0])                # T x B x classes


def batchify(imgs):
    w = max(i.shape[1] for i in imgs)
    w = (w + 3) // 4 * 4
    x = np.zeros((len(imgs), 1, H, w), np.float32)
    for k, i in enumerate(imgs):
        x[k, 0, :, :i.shape[1]] = i
    return torch.from_numpy(x), torch.tensor([i.shape[1] // 4 for i in imgs])


def decode(logits, lengths):
    out = []
    for b in range(logits.shape[1]):
        seq = logits[:lengths[b], b].argmax(-1).tolist()
        s, prev = [], 0
        for c in seq:
            if c != prev and c != 0:
                s.append(CHARSET[c - 1])
            prev = c
        out.append("".join(s))
    return out


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def model_label(text, script):
    """Form label -> what the AI should output (lowercase; oʻ/gʻ written as ö/ğ; sh/ch stay 2 letters)."""
    t = text.lower()
    for ap in "ʻʼ'`’‘":
        t = t.replace("o" + ap, "ö").replace("g" + ap, "ğ")
    return t


def load_bad_words(path="bad_words.txt"):
    """Label check: boxes whose writing does not match the printed word (e.g. a Latin box written in
    Cyrillic). One line = writer label. They are left out of TRAINING only - the test stays untouched."""
    bad = set()
    if path and Path(path).exists():
        for line in open(path, encoding="utf-8"):
            parts = line.split("#")[0].split()
            if len(parts) >= 2:
                bad.add((parts[0], parts[1]))
    return bad


def load_real_words(raw_dirs, people, bad=frozenset()):
    items = []
    for d in map(Path, raw_dirs):
        mf = d / "manifest.csv"
        if not mf.exists():
            continue
        for r in csv.DictReader(open(mf, encoding="utf-8-sig")):
            if r["kind"] == "word" and r["writer"] in people and r.get("empty", "0") != "1" \
                    and (r["writer"], r["label"]) not in bad:
                img = real_word(imread(str(d / r["path"]), cv2.IMREAD_GRAYSCALE))
                if img is not None:
                    items.append((img, r["label"], r["writer"]))
    return items


def score(model, items, device, show=0):
    model.eval(); exact = chars = total = 0
    with torch.no_grad():
        for k in range(0, len(items), 32):
            chunk = items[k:k + 32]
            x, lens = batchify([i for i, _, _ in chunk])
            preds = decode(model(x.to(device)).cpu(), lens)
            for (_, label, wr), p in zip(chunk, preds):
                want, got = to_new_latin(label).lower(), to_new_latin(p).lower()
                exact += got == want
                chars += max(0, len(want) - edit_distance(got, want)); total += len(want)
                if show > 0:
                    print(f"    {wr[:12]:12} {want:12} -> {got}"); show -= 1
    model.train()
    return exact / max(len(items), 1), chars / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", default=["dataset_raw", "dataset_fonts"])
    ap.add_argument("--split", default="split", help="folder from make_split.py (who is train/val/test)")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", default="words")
    ap.add_argument("--real-share", type=float, default=0.3, help="share of each batch taken from REAL train-people words")
    ap.add_argument("--check-people", nargs="*", help="whose REAL words to check during training (default: val people)")
    ap.add_argument("--bad-words", default="bad_words.txt", help="label check: boxes to leave out of training")
    ap.add_argument("--hand-fonts", default="fonts_hand",
                    help="folder with free handwriting fonts (whole words drawn by the font); '' = do not use")
    ap.add_argument("--hfont-share", type=float, default=0.15, help="share of each batch from handwriting fonts")
    ap.add_argument("--pages", default="", help="folder from pages_to_words.py (outside data, disclosed): word pictures "
                                                 "cut from handwritten pages - TRAINING only, never val / test")
    ap.add_argument("--page-share", type=float, default=0.3, help="share of each batch from --pages words")
    ap.add_argument("--all-people", action="store_true",
                    help="FINAL demo model: learn from ALL people (train + val + test). Report the test numbers of the "
                         "normal model; this one cannot be tested honestly. Saved as models/words_final.pt")
    a = ap.parse_args()
    if a.all_people and a.name == "words":
        a.name = "words_final"
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    who = {}
    people_csv = Path(a.split) / "people.csv"           # has the words-only people too
    for r in csv.DictReader(open(people_csv if people_csv.exists() else Path(a.split) / "split.csv",
                                 encoding="utf-8")):
        who[r["writer"]] = r["split"]
    train_people = {w for w, s in who.items() if s == "train"}
    val_people = {w for w, s in who.items() if s == "val"}
    if a.all_people:
        train_people, val_people = set(who), set()
        print("ALL people are used for learning (final demo model) - do not use it for the test numbers.")
    maker = WordMaker(a.raw, train_people)
    if a.check_people and not a.all_people:
        val_people = set(a.check_people)
    val = load_real_words(a.raw, val_people)
    real_train = []                       # real (joined!) words written by the TRAIN people
    bad = load_bad_words(a.bad_words)
    if bad:
        print(f"Label check: {len(bad)} boxes left out of training ({a.bad_words})")
    for img, label, wr in load_real_words(a.raw, train_people, bad):
        lab = model_label(label, "")
        if all(c in CHARSET for c in lab) and img.shape[1] // 4 >= 2 * len(lab) + 1:
            real_train.append((img, lab))
    print(f"Train people: {len(train_people)} ({len(maker.hand)} wrote letters). "
          f"Practice words from {len(maker.hand)} people + {len(maker.fonts)} fonts, "
          f"+ {len(real_train)} REAL words of the train people. "
          f"Checking on {len(val)} REAL words of {len(val_people)} val people.")

    page_words = []                       # outside data: words cut from handwritten pages (pages_to_words.py)
    if a.pages and (Path(a.pages) / "manifest.csv").exists():
        for r in csv.DictReader(open(Path(a.pages) / "manifest.csv", encoding="utf-8")):
            im = imread(str(Path(a.pages) / r["path"]), cv2.IMREAD_GRAYSCALE)
            lab = r["label"]
            if im is not None and all(c in CHARSET for c in lab) and im.shape[1] // 4 >= 2 * len(lab) + 1:
                page_words.append((255 - im, lab))                  # kept as 0-255 ink to save memory
        print(f"+ {len(page_words)} words cut from handwritten pages ({a.pages}, {a.page_share:.0%} of each batch, "
              f"training only)")
    hmaker = None
    if a.hand_fonts and a.hfont_share > 0 and Path(a.hand_fonts).is_dir():
        from word_data import FontWordMaker
        hmaker = FontWordMaker(a.hand_fonts, seed=1)
        print(f"+ words drawn with {len(hmaker.fonts)} handwriting fonts ({a.hfont_share:.0%} of each batch)")
    model = CRNN(len(CHARSET) + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    ci = {c: i + 1 for i, c in enumerate(CHARSET)}
    Path("models").mkdir(exist_ok=True)
    best, t0, run = (-1, -1), time.time(), 0.0
    for step in range(1, a.steps + 1):
        imgs, labels = [], []
        while len(imgs) < a.batch:
            r = random.random()
            if page_words and r >= 1 - a.page_share:          # outside pages (the last part of the range)
                ink, lab = random.choice(page_words)
                img = ink.astype(np.float32) / 255
                h, w = img.shape
                M = np.float32([[random.uniform(0.9, 1.1), random.uniform(-0.15, 0.15), 0], [0, 1, 0]])
                img = cv2.warpAffine(img, M, (int(w * 1.15) + 2, h))
            elif real_train and r < a.real_share:
                img, lab = random.choice(real_train)
                h, w = img.shape                       # small random slant / squeeze
                M = np.float32([[random.uniform(0.9, 1.1), random.uniform(-0.15, 0.15), 0], [0, 1, 0]])
                img = cv2.warpAffine(img, M, (int(w * 1.15) + 2, h))
            elif hmaker is not None and r < a.real_share + a.hfont_share:
                img, lab = hmaker.make()
            else:
                img, lab = maker.make()
            if img is not None and img.shape[1] // 4 >= 2 * len(lab) + 1 and all(c in ci for c in lab):
                imgs.append(img); labels.append(lab)
        x, lens = batchify(imgs)
        tgt = torch.tensor([ci[c] for l in labels for c in l])
        tlen = torch.tensor([len(l) for l in labels])
        out = model(x.to(device)).log_softmax(-1)
        loss = ctc(out, tgt, lens, tlen)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 250 == 0 or step == a.steps:
            msg = f"step {step}/{a.steps}  loss {run:.3f}  {time.time() - t0:.0f}s"
            if val and (step % 500 == 0 or step == a.steps):
                acc, cacc = score(model, val, device)
                msg += f"  REAL val words: {acc:.0%} exactly right, {cacc:.0%} letters right"
                if (acc, cacc) > best:
                    best = (acc, cacc)
                    torch.save({"state": model.state_dict(), "charset": CHARSET, "H": H}, f"models/{a.name}.pt")
                    msg += "  <- saved"
            print(msg, flush=True)
    if not val:
        torch.save({"state": model.state_dict(), "charset": CHARSET, "H": H}, f"models/{a.name}.pt")
    print(f"Done. Model: models/{a.name}.pt. Test it: python word_test.py --word-model models/{a.name}.pt")


if __name__ == "__main__":
    main()

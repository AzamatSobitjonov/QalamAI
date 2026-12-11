"""Copy the letter pictures of chosen writers into a small folder, for the ONLINE website (part 3).

Volunteers' handwriting is personal: publish only letters of people who agreed (for example a team member's own).

    python handwrite.py --list                                   (see the writer names)
    python export_hand.py --writers azamat --out hand_letters
Then upload the hand_letters folder together with the website files; the online server uses --raw hand_letters.
"""
import argparse, csv, shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="dataset_raw", help="folder made by cut_forms.py")
    ap.add_argument("--writers", nargs="+", required=True, help="writer names (see: python handwrite.py --list)")
    ap.add_argument("--out", default="hand_letters")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    rows = list(csv.DictReader(open(raw / "manifest.csv", encoding="utf-8-sig")))
    keep = [r for r in rows if r.get("kind") == "letter" and r.get("writer") in set(a.writers) and r.get("empty") != "1"]
    if not keep:
        print("No letters found for these writers. Check the names with: python handwrite.py --list")
        return
    for r in keep:
        (out / r["path"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(raw / r["path"], out / r["path"])
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(keep)
    print(f"{len(keep)} letter pictures of {', '.join(a.writers)} -> {out}")


if __name__ == "__main__":
    main()

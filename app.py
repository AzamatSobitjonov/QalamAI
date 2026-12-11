"""QalamAI website (runs on your own laptop).

    python app.py                       -> open http://127.0.0.1:5000
    python app.py --model models/cnn_aug.pt
Paste text -> new alphabet (works even without a trained model).
Upload a photo or draw a word -> AI reads the letters -> new alphabet.
Type text -> handwriting in the new alphabet, glued from a volunteer's real letters (handwrite.py).
Upload a typed Word / Excel / PowerPoint / PDF / .txt file -> the same file in the new alphabet (file_convert.py).
"""
import argparse, base64, glob, os, re, tempfile, uuid
import cv2, numpy as np
from flask import Flask, abort, render_template, request, send_file
from converter import to_new_latin

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
FILES_DIR = os.path.join(tempfile.gettempdir(), "qalamai_files")
FILES = {}                                   # download token -> (path, file name)
MODEL = {"path": None, "net": None, "words_path": None, "words_net": None, "raw": ["dataset_raw"], "hand": None}
NEW_LETTERS = re.compile(r"([öğşçÖĞŞÇʼ])")


def get_model():
    if MODEL["net"] is None and MODEL["path"] and os.path.exists(MODEL["path"]):
        from recognize import load_model
        try:
            MODEL["net"] = load_model(MODEL["path"])
        except Exception as e:                   # e.g. a word model given as the letter model
            print(f"Could not load the letter model {MODEL['path']}: {e!r}")
            MODEL["path"] = None
    return MODEL["net"]


def get_word_model():
    if MODEL["words_net"] is None and MODEL["words_path"] and os.path.exists(MODEL["words_path"]):
        from recognize import load_word_model
        MODEL["words_net"] = load_word_model(MODEL["words_path"])
    return MODEL["words_net"]


def get_hand():
    """Volunteers' real letters for the text -> handwriting direction (loaded once)."""
    if MODEL["hand"] is None:
        from handwrite import letter_writers, load_maker
        people = letter_writers(MODEL["raw"])
        MODEL["hand"] = (load_maker(MODEL["raw"], people), people) if people else (None, [])
    return MODEL["hand"]


def highlight(text):
    from markupsafe import escape
    return NEW_LETTERS.sub(r"<mark>\1</mark>", str(escape(text)))


def decode_upload(page_img=None):
    """Returns a BGR image from the uploaded file or the drawing, or (None, error message)."""
    f = request.files.get("photo")
    if page_img is not None:                     # first page of a scanned PDF
        img = page_img
        if (img < 200).mean() < 0.0005:
            return None, "The picture looks empty. Write or draw a word and try again."
        return img, None
    if f and f.filename:
        data = np.frombuffer(f.read(), np.uint8)
    else:
        drawing = request.form.get("drawing", "")
        if not drawing.startswith("data:image"):
            return None, "Please upload a photo or draw a word first."
        data = np.frombuffer(base64.b64decode(drawing.split(",", 1)[1]), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None, "This file is not a picture. Please upload a JPG or PNG photo."
    if (img < 200).mean() < 0.0005:
        return None, "The picture looks empty. Write or draw a word and try again."
    return img, None


def cut(s, n=160):
    return s if len(s) <= n else s[:n].rstrip() + " …"


DOC_EXT = (".docx", ".xlsx", ".pptx", ".pdf", ".txt", ".doc")


def convert_upload(data, filename):
    """A typed file -> the same file in the new alphabet. Returns a dict for the page.
    A scanned PDF (no text inside) returns {"file_scan": True}."""
    from file_convert import SUPPORTED, ScanPDF, convert_file
    name = os.path.basename(filename)
    stem, ext = os.path.splitext(name)
    if ext.lower() not in DOC_EXT:
        return dict(file_error=f"QalamAI converts {', '.join(SUPPORTED)} files and photos (JPG, PNG).")
    os.makedirs(FILES_DIR, exist_ok=True)
    token = uuid.uuid4().hex
    src = os.path.join(FILES_DIR, token + "_in" + ext.lower())
    dst = os.path.join(FILES_DIR, token + "_out" + ext.lower())
    with open(src, "wb") as fh:
        fh.write(data)
    try:
        _, st = convert_file(src, dst)
    except ScanPDF:
        return dict(file_scan=True)
    except ValueError as e:
        return dict(file_error=str(e))
    except Exception as e:                       # never crash the page
        return dict(file_error=f"Could not convert this file ({e.__class__.__name__}: {e}).")
    finally:
        if os.path.exists(src):
            os.remove(src)
    out_name = f"{stem}_new{ext.lower()}"
    FILES[token] = (dst, out_name)
    return dict(file_token=token, file_name=name, file_out=out_name, file_kind=st["kind"],
                file_changed=st["changed"],
                file_samples=[(cut(a), highlight(cut(b))) for a, b in st["samples"]])


def pdf_page_image(data):
    """First page of a scanned PDF as a picture (BGR), for the handwriting reader."""
    import pymupdf
    page = pymupdf.open(stream=data, filetype="pdf")[0]
    pix = page.get_pixmap(dpi=200)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
    return cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2BGR)


@app.route("/download/<token>")
def download(token):
    if token not in FILES or not os.path.exists(FILES[token][0]):
        abort(404)
    path, name = FILES[token]
    return send_file(path, as_attachment=True, download_name=name)


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = dict(model_ready=get_model() is not None, model_name=os.path.basename(MODEL["path"] or "-"),
               words_ready=get_word_model() is not None)
    ctx["reader"] = request.form.get("reader") or ("words" if ctx["words_ready"] else "letters")
    if request.method == "POST" and request.form.get("mode") == "text":
        src = request.form.get("text", "")
        out = to_new_latin(src)
        ctx.update(text=src, text_out=out, text_out_html=highlight(out))
    elif request.method == "POST" and request.form.get("mode") == "file":
        f = request.files.get("doc")
        if not f or not f.filename:
            ctx.update(file_error="Please choose a file first.")
        else:
            res = convert_upload(f.read(), f.filename)
            if res.get("file_scan"):
                res = dict(file_error="This PDF has no text inside - it is a scan. "
                                      "If it is handwriting, upload it in part 2 (photo / scan).")
            ctx.update(res)
        ctx["file_from"] = "doc"
    elif request.method == "POST" and request.form.get("mode") == "hand":
        src = request.form.get("htext", "")
        maker, people = get_hand()
        ctx["htext"] = src
        if not src.strip():
            ctx["hand_error"] = "Type or paste some text first."
        elif maker is None:
            ctx["hand_error"] = ("No volunteers' letters found. Locally: run cut_forms.py first (dataset_raw). "
                                 "Online: volunteers' handwriting is only published with their permission (export_hand.py).")
        else:
            from handwrite import handwrite
            img, writer, missing = handwrite(src[:600], maker)
            _, png = cv2.imencode(".png", img)
            ctx.update(hand_img=base64.b64encode(png).decode(), hand_new=to_new_latin(src[:600]),
                       hand_who=people.index(writer) + 1, hand_n=len(people),
                       hand_missing=" ".join(sorted(missing)))
    elif (request.method == "POST" and request.form.get("mode") == "image"
          and os.path.splitext(request.files.get("photo").filename if request.files.get("photo") else "")[1].lower() in DOC_EXT):
        # a typed file uploaded in part 2: convert the file itself (no AI needed);
        # a scanned PDF (no text inside) is read as handwriting - first page
        f = request.files["photo"]
        data = f.read()
        res = convert_upload(data, f.filename)
        ctx["file_from"] = "photo"
        if not res.get("file_scan"):
            ctx.update(res)
        else:
            ctx["scan_page"] = True
            read_handwriting(ctx, pdf_page_image(data))
    elif request.method == "POST" and request.form.get("mode") == "image":
        read_handwriting(ctx)
    return render_template("index.html", **ctx)


def read_handwriting(ctx, page_img=None):
    """Part 2: photo / drawing / scanned page -> AI reads the words -> new alphabet."""
    use_words = ctx["reader"] == "words" and ctx["words_ready"]
    model = get_word_model() if use_words else get_model()
    if model is None:
        ctx["error"] = "No trained model yet - run train.py / train_words.py first (pasting text works without it)."
    else:
        img, err = decode_upload(page_img)
        if err:
            ctx["error"] = err
        else:
            if use_words:
                from recognize import read_words
                from words_vocab import lexicon
                import recognize
                use_dict = "on" in request.form.getlist("dictionary")  # checkbox ticked = dictionary on
                script = request.form.get("script", "auto")
                ctx["script"] = script
                recognize.SCRIPT = script if script in ("lat", "cyr") else None
                try:
                    r = read_words(img, model, lexicon=lexicon() if use_dict else None)
                finally:
                    recognize.SCRIPT = None
                chips = [dict(char=w["read"], unsure=w["unsure"], conf=w["conf"]) for w in r["words"]]
                joined = False
                ctx["rotated"] = r.get("rotated", False)
            else:
                from recognize import read_image
                net, classes, size = model
                r = read_image(img, net, classes, size)
                chips = [l for w in r["words"] for l in w["letters"]]
                joined = r["joined"]
            if not r["words"]:
                ctx["error"] = "No writing found. Use a clearer photo with dark ink on light paper."
            else:
                _, png = cv2.imencode(".png", r["vis"])
                ctx.update(img_out=r["new"], img_out_html=highlight(r["new"]).replace("\n", "<br>"),
                           vis=base64.b64encode(png).decode(), chips=chips, joined=joined,
                           unsure=not r["ok"] or any(c["unsure"] for c in chips))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="trained model (.pt); default: models/final.pt or the newest in models/")
    ap.add_argument("--word-model", help="whole-word model (default: models/words_final.pt if it exists, else models/words.pt)")
    ap.add_argument("--raw", nargs="+", default=["dataset_raw"], help="cut_forms.py folders (for text -> handwriting)")
    ap.add_argument("--tta", action="store_true", help="read each word 5 times and vote (slower, often more accurate)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)))
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from other computers (online server)")
    a = ap.parse_args()
    found = sorted((f for f in glob.glob("models/*.pt") if not os.path.basename(f).startswith("words")),
                   key=os.path.getmtime)                       # letter models only (words*.pt = word reader)
    MODEL["path"] = a.model or ("models/final.pt" if os.path.exists("models/final.pt") else (found[-1] if found else None))
    MODEL["words_path"] = a.word_model or ("models/words_final.pt" if os.path.exists("models/words_final.pt")
                                           else "models/words.pt")
    MODEL["raw"] = a.raw
    if a.tta:
        import recognize
        recognize.TTA = True
        print("Test-time augmentation: ON")
    print(f"Letter model: {MODEL['path'] or 'none yet'}")
    print(f"Word model:   {MODEL['words_path'] if os.path.exists(MODEL['words_path']) else 'none yet'}")
    app.run(host=a.host, port=a.port, debug=False)

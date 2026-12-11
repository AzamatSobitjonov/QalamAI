# QalamAI — Uzbek handwriting → new Latin alphabet

QalamAI reads Uzbek written in **Cyrillic** or the **current Latin** alphabet (handwritten or printed)
and converts it to the **new Latin alphabet** adopted on 21 October 2026 (oʻ→ö, gʻ→ğ, sh→ş, ch→ç).

Two readers, both **trained from scratch** on a dataset the team collected with its own paper form:
- **Letter reader** (CNN): recognises single letters; reads words written with separate letters.
- **Word reader** (CRNN + CTC): reads whole words, **joined or separate**, without cutting them into letters.
  It learns from real words written by the training people, from **practice words glued from each person's
  own letters** (touching, like joined handwriting) and, in the final experiment, from 12,427 words cut from
  528 public handwritten pages. The test people (8 people, 408 words) are never used for training.

**Online demo:** _(link added after deployment)_ · **Run locally:** see "Install" below.

## Team (who did what)

| Member | Part | Main files |
|---|---|---|
| Bobur | Forms, data collection, scanning, font letters | make_form.py, layout.json, cut_forms.py, font_letters.py |
| Ollobergan | Cleaning, photo cleaning, finding words, public pages → words | clean.py, recognize.py, pages_to_words.py |
| Dilsora | Alphabet rules, label checks, split by person | converter.py, common.py, make_split.py, same_person.txt, bad_words.txt |
| Diyora | Letter CNN and word CRNN, training | train.py, train_words.py, word_data.py, words_vocab.py |
| Sabina | Experiments, tests, comparison tables, error analysis | evaluate.py, word_test.py, run_experiments.*, results/ |
| Azamat | Website, file conversion, text → handwriting, README, running the training | app.py, templates/, file_convert.py, handwrite.py, models/ |

**Data:** the volunteers' handwriting (dataset_raw) is not published, to protect their privacy; it is available
to the instructor on request. The public pages come from Hugging Face (abduazizovanozima7/uzbek-ocr-dataset).

SOC4040 Artificial Intelligence · IUT · Fall 2026 · Team: Bobur, Ollobergan, Azamat, Dilsora, Diyora, Sabina

## Install (Kali / Ubuntu)
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
Windows: same, but `venv\Scripts\activate`.

## Run the whole pipeline
| Step | Command | Owner |
|---|---|---|
| 1. Cut scanned forms into one picture per box | `python cut_forms.py scans --out dataset_raw` | Bobur |
| 2. Clean the pictures (64×64, centred) | `python clean.py --raw dataset_raw --out dataset_clean` | Ollobergan |
| 3. Printed letters from computer fonts | `python font_letters.py --out dataset_fonts` then `python clean.py --raw dataset_fonts --out dataset_fonts_clean` | Bobur |
| 4. Split by person (train / val / test) | `python make_split.py --data dataset_clean dataset_fonts_clean` | Dilsora |
| 5. Train | `python train.py --model cnn --aug --name cnn_aug` | Diyora |
| 6. Test on the hidden people | `python evaluate.py --model models/cnn_aug.pt` | Sabina |
| 7. All experiments → comparison table | `./run_experiments.sh` | Sabina, Diyora |
| 8. Converter only (no AI) | `python converter.py "Тошкент шаҳри"` / `python converter.py --test` | Dilsora |
| 9. Read a photo of a word | `python recognize.py photo.jpg --model models/final.pt` | Ollobergan |
| 9b. Whole-word test on the form words | `python word_test.py --words dataset_raw --model models/final.pt --people <test people>` | Sabina, Ollobergan |
| 9c. Word reader (joined words) | `python train_words.py --raw dataset_raw dataset_fonts --split split` (about 45 min on a laptop) → `models/words.pt` | Diyora, Ollobergan |
| 9d. Test it on the real form words | `python word_test.py --words dataset_raw --word-model models/words.pt --people <test people>` | Sabina |
| 9d. Final demo word model (learns from ALL people; test numbers come from 9c) | `python train_words.py --raw dataset_raw dataset_fonts --split split --all-people --steps 20000 --real-share 0.5` → `models/words_final.pt` | Diyora |
| 10. Website | `python app.py` → http://127.0.0.1:5000 | Azamat |
| 11. Printed text → handwriting (new alphabet) | `python handwrite.py "Тошкент шаҳри" --out hand.png` (also part 3 of the website) | Azamat |
| 13. Outside data experiment: handwritten pages → labelled words | `python pages_to_words.py --csv uzbek_ocr/final_dataset.csv --word-model models/words.pt --out dataset_pages` then `python train_words.py --raw dataset_raw dataset_fonts --split split --steps 20000 --real-share 0.35 --hand-fonts "" --pages dataset_pages --page-share 0.35 --name words_pages` | Sabina / Azamat |
| 12. Typed file → new alphabet (Word, PDF, Excel, PowerPoint, .txt) | `python file_convert.py document.docx` → `document_new.docx` (also part 4 of the website) | Dilsora |

To review bad boxes: open `dataset_clean/review/` (one sheet per letter, everyone's versions side by side),
delete wrong/crossed-out pictures from `dataset_clean/letters/...`, and run step 4 again.

## Files
- `make_form.py`, `QalamAI_form.pdf`, `layout.json` — the data-collection form (ArUco corner markers)
- `QalamAI_extra_words.pdf` — 3 extra word sheets (A, B, C; 36 different words each, all three scripts),
  written in normal joined handwriting. Each new writer fills one sheet; `cut_forms.py` cuts them automatically.
  Many people's sheets in ONE PDF (one paper = one person, front and back next to each other):
  `python cut_forms.py scans_batch --out dataset_raw --many-people` → people batch1_P01, batch1_P02, ...
  If ONE person filled several papers, list their names on one line of `same_person.txt`
  (e.g. `batch1_P01 batch1_P02 batch1_P03`): `make_split.py` keeps them together (never in train AND test).
  Writers who filled **only** a word sheet (no letters) are split by person too: `make_split.py` writes
  `split/people.csv`, `train_words.py` uses it, and `python word_test.py --word-model models/words.pt --split split`
  tests on all test people (letter writers + words-only writers).
- `cut_forms.py` — finds the page by its corner markers, straightens it, cuts every box
- `clean.py` — lighting correction, Otsu threshold, speck removal, crop, centre, resize
- `font_letters.py` — printed letters from system fonts (train only)
- `make_split.py` — split **by person**; font letters only in train; gʻ+ğ and oʻ+ö are one class each
- `train.py` — MLP baseline, small CNN, CNN; augmentation (rotation, shift, scale, shear, pen thickness)
- `evaluate.py` — accuracy, macro-F1, output accuracy (new-alphabet result), confusions, mistake pictures
- `recognize.py` — word reader: segmentation (marks kept with their letter, touching letters cut), per-word alphabet choice for look-alikes (р/p, с/c, у/y), converter
- `converter.py` — rule-based Cyrillic / current Latin → new Latin
- `words_vocab.py` — ~300 Uzbek words (Cyrillic; Latin forms made automatically) + random letter strings
- `word_data.py` — makes practice words from one person's real letters (touching or with gaps, slant, pen thickness)
- `train_words.py` — CRNN (CNN + 2-layer BiLSTM) + CTC loss; checks on REAL words of the val people
- `word_test.py` — runs the word reader on the words people wrote on the form (whole-word accuracy)
- `fonts_hand/` — 20 free handwriting fonts from Google Fonts (SIL Open Font License, see `fonts_hand/OFL.txt`):
  Bad Script, Caveat, Caveat Brush, Comforter, Comforter Brush, Great Vibes, Indie Flower, Kalam, Lobster,
  Marck Script, Marmelad, Merienda, Neucha, Pacifico, Pangolin, Patrick Hand, Playwrite CZ, Playwrite PL,
  Shantell Sans, Underdog. `word_data.FontWordMaker` draws WHOLE words with them (letters really joined);
  `train_words.py` mixes them in (`--hfont-share 0.15`, off with `--hand-fonts ""`). Reused, not collected by us.
- `handwrite.py` — the other direction: any text → new alphabet → a handwriting picture glued from ONE volunteer's
  real letters (same method as the practice words). An experiment: glued letters, not real pen strokes;
  digits and punctuation use a simple script font. Volunteers are shown as numbers, not names.
- `file_convert.py` — typed files (.docx, .pdf with text, .xlsx, .pptx, .txt) → the same file in the new alphabet.
  No AI: the text is already inside the file, so it is taken out, converted with `converter.py` and put back
  in the same place; tables, charts, shapes, headers/footers and formatting stay. A word split over two
  formatting pieces (e.g. "o" + "ʻ") is still converted. PDFs: the old text is removed and the new text is
  written in the same position (Arial/Times or Liberation fonts). Not for scans (pictures of pages) or old .doc.
- `pages_to_words.py` — OUTSIDE DATA (experiment, disclosed): 528 handwritten pages with the text of each page
  (Hugging Face `abduazizovanozima7/uzbek-ocr-dataset`, by Nozima Abduazizova; no license is stated, so we credit
  the author). The text does not say where each word is, so the page is cleaned and straightened (ruled lines
  removed), cut into lines and words; our held-out word AI (models/words.pt, never saw the test people) scores how
  well each word picture fits each nearby word of the text (CTC), pictures and words are lined up in order, and a
  picture is kept only if it fits its word well, clearly better than other nearby words, and its neighbours line up
  too. On 6 checked pages: 251 of 683 word pictures kept, nearly all labels right by eye; a few pages have text
  that does not match the picture, which gives some wrong labels. Used for TRAINING only — the val and test
  people are our own, unchanged.
- `app.py`, `templates/index.html` — local website. Part 2 takes a photo, a drawing **or a file**: a typed file
  (.docx, .pdf with text, .xlsx, .pptx, .txt) is converted directly; a scanned PDF (no text inside) has its
  first page read as handwriting. Part 4 does the same file conversion on its own.

## Limitations
- The word reader learned joined writing only from glued single letters; real joins change letter shapes,
  so it is weaker on strongly joined cursive than on separate letters (see word_test results).
  Next step: collect real sentences (people copy given text) and fine-tune.
- Output is lowercase (small and capital letters are one class).
- File converter: English words that contain sh/ch are converted too (the rules are for Uzbek); text inside
  pictures is not text and stays unchanged; in PDFs the replaced text uses a standard font, so it can look
  slightly different from the original font.
- Uzbek typed with Russian letters only (у for ў, к for қ) is ambiguous without a dictionary.

## Use of AI assistance
The software was developed with substantial help from an AI coding assistant (Claude, by Anthropic),
which wrote much of the code from the team's requirements and suggested methods. The team defined the
problem, organised and carried out the data collection (40 writers), checked the data, ran all training
and tests on a team laptop, compared the options and chose the final models. No pretrained models were
used; all models are trained from scratch. The main dataset is our own; one experiment adds outside data
(528 handwritten pages from Hugging Face, see pages_to_words.py) for training only. Reused libraries and fonts are
listed above (PyTorch, OpenCV, NumPy, Pillow, Flask, PyMuPDF, fontTools; 30 computer fonts; 20 Google
handwriting fonts under the SIL Open Font License, used in one experiment).

## Final word-reader results (8 hidden people, 408 words)

| Word reader | Words right | Letters right |
|---|---|---|
| Our data only (`models/words.pt`) | 23% | 64% |
| + 12,427 words from 528 public pages (`models/words_pages.pt`) | 28% | 69% |
| Our data only, with vote (`--tta`) | 27% | 67% |
| + public pages, with vote (`--tta`) | 34% | 72% |

The public pages are used for training only; the val and test people are our own and unchanged.

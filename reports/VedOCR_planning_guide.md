# Planning Guide: VedOCR — Vedic Sanskrit Manuscript Line Recognition

**Dataset snapshot** (from the archive you uploaded):
- **Data type:** paired image + text — 681 line-level manuscript image crops (RGB PNG, ~1463–1659 px wide × 115–229 px tall) with expert transcriptions. This is a classic **handwritten/printed text recognition (HTR/OCR) sequence-labeling task**, not tabular ML.
- **Scale:** 57 pages → 681 lines → 41,286 character instances. **87 unique grapheme classes** (Devanagari base letters, conjuncts, and Vedic accent/tone marks), of which **9 classes have ≤1 example** — a serious rare-class problem.
- **Splits already fixed, page-level:** train 539 lines (45 pages) / val 59 lines (5 pages) / test 83 lines (7 pages). No page appears in more than one split, so there's no leakage risk from the split itself — but it does mean you must not silently re-split by line.
- **Target:** the `transcription`/`text` string per line image (space-separated Devanagari morphemes, includes combining marks like `॒` for accent).
- **Likely task framing:** sequence-to-sequence OCR (CRNN+CTC or transformer encoder-decoder), evaluated with **Character Error Rate (CER)** and **Word/segment Error Rate (WER)** — standard HTR metrics, not accuracy/F1.
- **You have a genuine held-out test set** (`hf_format/test`, `splits/test.tsv`, `jsonl/test.jsonl`), so this project ends with predictions on that set, not just CV numbers.
- **Special context:** multi-modal (image→text), extremely small dataset for a sequence task, rare/singleton character classes, degraded/handwritten manuscript imagery, and license is CC BY-NC-SA (non-commercial) — relevant if you planned to use externally pretrained weights or redistribute outputs.

---

## 1. Data Understanding & Structure

- **Confirm the format story first, don't assume:** you have four parallel views of the same 681 lines — `master.tsv` (full table with bounding boxes and source page), `splits/*.tsv`, `jsonl/*.jsonl`, and `hf_format/*/metadata.csv` + images. Before doing anything, verify all four agree on line count and pick **one canonical source of truth** (I'd use `hf_format` + `metadata.csv` if fine-tuning a HuggingFace-style model, or `master.tsv` if you need the bounding boxes/source page for anything).
- **Image inspection:**
  - Check resolution variability per line (width ~1463–1659 px, height ~115–229 px in the sample I checked) — this variance means you'll need a resizing/padding strategy, not a fixed crop.
  - Confirm color mode (RGB here) and whether the manuscript background has ink bleed-through, stains, or fading — inspect a random sample of ~30–50 crops visually, not just programmatically.
  - Look at the 3 full-page scans in `sample_pages/` to understand line spacing, skew, and how bounding boxes were drawn — this tells you what kinds of augmentation are realistic later.
- **Text/label inspection:**
  - Transcription length distribution (I measured ~39–93 characters per line, mean ~60) — this bounds your maximum output sequence length for any decoder.
  - **Vocabulary size = 87 classes.** Cross-reference `vocab/char_freq.tsv` against the singleton note in the README — identify *which* 9 classes are singletons and where they appear (train/val/test). If a singleton grapheme is in test but never in train, your model has zero chance of producing it correctly — this is a finding to report, not a bug to hide.
  - Check whether transcriptions include the space-segmented morpheme structure described in the README (Pada-pāṭha decomposes compounds into space-separated units) — spaces are meaningful tokens here, not just word boundaries, which affects tokenization choices.
- **Structural/metadata fields:** `page_id`, `page_num`, `line_num`, bounding boxes, and `source_page_image` in `master.tsv` are useful for grouping, but not model inputs — flag them clearly as "metadata, not features" so they don't accidentally leak in as text.
- **Page-level grouping is the most important structural fact.** Because splits are enforced per page, any additional validation you create (e.g., for early stopping tuning) must also respect page boundaries.

---

## 2. Data Preprocessing & Cleaning

- **Missing values:** with 681 rows, do a full manual/scripted check for blank transcriptions, zero-byte images, or corrupt PNGs — at this scale, spot-checking all of them once is cheap and worth it.
- **Image preprocessing (HTR-specific):**
  - Normalize each line image to a fixed height (a common convention for CRNN pipelines) while preserving aspect ratio, then pad width to a batch-friendly maximum rather than distorting the aspect ratio — for transformer-based OCR that accepts fixed patch grids, resize to the model's expected input size instead.
  - Consider grayscale conversion and contrast normalization/binarization if the manuscript has uneven lighting or staining — but keep an un-binarized version around too, since binarization can destroy faint ink strokes that carry accent marks.
  - Deskew only if your visual inspection of `sample_pages/` shows line-level skew; don't apply it blindly since the crops are already close-cropped rectangles.
- **Outlier images:** flag crops with extreme aspect ratios or unusually small/large pixel dimensions vs. the rest of the batch — these may indicate cropping errors and deserve a manual look rather than automatic removal (you can't afford to lose data at this scale).
- **Text-side "cleaning":** be very conservative. Do **not** strip diacritics/accent marks or normalize Unicode representations without understanding the linguistic significance first — the Vedic accent marks are part of the task, not noise. If you do any Unicode normalization (e.g., NFC vs NFD), apply it identically and deterministically to train/val/test, and document the choice.
- **Augmentation (train only, never on val/test):**
  - Appropriate: mild elastic/affine distortion, small rotation (±2–3°), erosion/dilation to simulate ink thickness variation, brightness/contrast jitter, synthetic noise/stains, random light blurring.
  - Avoid: horizontal flips (destroys script directionality), heavy cropping that could cut off combining marks (accents in this script can sit above/below the base character — cropping must preserve full vertical extent), color augmentation that changes ink/background contrast beyond realistic manuscript variation.
  - Because the dataset is tiny (539 train lines), augmentation is not optional polish — it's close to mandatory to get a model that generalizes at all.
- **Text encoding for modeling:** decide tokenization granularity now — **character-level** tokenization (using the 87-class vocab plus a blank/CTC token or start/end tokens) is the natural choice given the vocab file provided; word-level tokenization is not viable at this vocabulary size and corpus size.
- **Leakage checks specific to this dataset:** any per-image normalization statistic (mean/std for pixel normalization) must be computed on **train only** and applied to val/test — don't compute global stats over all 681 images combined.

---

## 3. Feature Engineering

For image-to-text OCR, "feature engineering" mostly means **representation choices**, not hand-crafted tabular features:

- **Pixel-level input**: raw (normalized) pixel grids for a CNN/transformer backbone — this is standard and sufficient; hand-crafted CV features (HOG, color histograms) are largely obsolete for this task and not worth the effort here.
- **Positional/structural signals**: if you use a transformer-style encoder, standard 2D positional encodings on patches are the "feature engineering" equivalent.
- **Line-height normalization** counts as a feature-engineering decision, not just cleaning — the height you standardize to affects how much detail is preserved on small conjuncts and accent marks.
- **Text-side "features":** none needed beyond the tokenizer/vocab; do not engineer n-gram or TF-IDF style features — this is a generative sequence task, not classification.
- **Leakage check:** none of the above use future or held-out information, since each image/label pair is processed independently — the only leakage risk in this project is pixel-normalization statistics (see Section 2) and any character-frequency-based reweighting computed on the wrong split (see Section 7 on class imbalance — compute frequencies from train only).

---

## 4. Validation Strategy

- **You already have a fixed, page-level train/val/test split — use it as given.** Don't re-shuffle at the line level; that would let lines from the same page (same handwriting, ink, lighting) appear in both train and val, which is a subtle but real leakage risk for HTR.
- **The val set is very small (59 lines, 5 pages).** Treat any single validation-CER number with caution — it will be noisy. Two ways to get a more stable read on model quality during development:
  - Track validation CER/WER across multiple checkpoints/epochs rather than a single snapshot, and prefer the epoch with best *smoothed* trend rather than a single lucky minimum.
  - If you need more robust model-selection signal before touching test, consider a **grouped (page-level) k-fold** *within the current train+val pool* purely for hyperparameter exploration — never for final reporting, and never touching the official test pages.
- **Reserve the official test set for a single, final evaluation** after all tuning is done on train/val — this matches the "Scenario A" case in Section 6 below.
- **No stratification needed by class** in the usual sense (this isn't classification), but do check that rare graphemes are not wildly concentrated in one split — if a singleton grapheme happens to fall only in test, note it explicitly as an unavoidable, un-learnable case rather than a model failure.
- **Metric for validation:** CER as primary (character-level edit distance normalized by reference length), WER/segment-error-rate as secondary — CER is more forgiving and appropriate given how small the dataset is and how much of the difficulty is in fine conjuncts and accents rather than whole-word errors.

---

## 5. Model Selection & Candidate Shortlist

- **Baseline (must build first):** a simple CRNN (CNN feature extractor + BiLSTM + CTC loss) trained from scratch, or even a nearest-neighbor/template-matching sanity check, just to get a non-trivial CER number to beat and confirm the pipeline (data loading, decoding, metric computation) is correct end-to-end.
- **Realistic candidates given ~539 training lines:**
  - **CRNN + CTC** — well-established for line-level HTR, relatively data-efficient, a reasonable first "real" model.
  - **Transformer encoder-decoder OCR (e.g., TrOCR-style)** fine-tuned from a checkpoint pretrained on other scripts/handwriting — the README's reference to a "Transformer OCR Baseline" suggests this is the direction the dataset's authors validated; transfer learning here is not optional, it's close to necessary at this data scale.
  - **Attention-based seq2seq CRNN variants** (CNN encoder + attention decoder) as a middle ground between CTC and full transformers.
- **What to avoid initially:** training a large transformer OCR model from random initialization — 539 lines is far too little data for that; any transformer approach should start from pretrained weights (ideally pretrained on Devanagari or at least Indic-script handwriting/print, if such checkpoints exist) and fine-tune.
- **Selection criteria given your constraints:** prioritize (a) availability of a pretrained checkpoint compatible with Devanagari or at least a related script/alphabet, (b) ability to handle variable-length outputs cleanly (CTC or seq2seq, not fixed classification), (c) reasonable compute — a small CRNN can train on modest hardware, a transformer fine-tune needs more but is still tractable for a 681-line dataset if starting from pretrained weights.

---

## 6. Handling Unseen Data / Final Predictions

**You're in Scenario A — a real test set exists (`hf_format/test`, `jsonl/test.jsonl`).**

- Apply the **exact same preprocessing pipeline** to test as to train/val: same height normalization, same pixel-normalization statistics (computed from train only, never recomputed on test), same tokenizer/character vocab (do not add characters seen only in test to the vocab — if the model can't represent them, that's a real limitation to report, not something to patch after the fact).
- **Schema check:** confirm the 87-class vocab from `vocab/char_vocab.txt` actually covers all characters appearing in val and test transcriptions. If it doesn't, that's a critical, report-worthy finding — it directly affects the CER ceiling for that split, not something you can fix in preprocessing.
- **Bounding-box / source-page fields are not needed for test-time inference** on line crops themselves — you're only feeding the cropped line image forward.
- **Report expected generalization honestly:** given 83 test lines only, the test CER will itself have real sampling noise. Report the point estimate but be explicit that it's based on a small sample (83 lines / 7 pages) — consider bootstrapped confidence intervals over test lines if you want a more defensible number.
- **Save the full pipeline** (preprocessing config: target height, normalization stats, tokenizer/vocab mapping, model weights, decoding strategy) as one unit, since it's the only way a future new manuscript page could be run through the same system reproducibly.

---

## 7. Potential Pitfalls & Special Considerations

- **The 9 singleton grapheme classes are the single biggest risk in this project.** A model literally cannot learn to reliably produce a character it has seen 0–1 times in training. Identify them explicitly, report CER *with and without* lines containing singleton classes, and don't let a single unlearnable rare character dominate your narrative about "model quality."
- **Very small dataset overall (539 train lines).** This pushes you strongly toward transfer learning, heavy but realistic augmentation, and simple/regularized architectures over large capacity models. Watch for overfitting via a widening train/val CER gap.
- **Class imbalance among common vs. rare graphemes** (character frequency will follow something like a long-tailed distribution — check `vocab/char_freq.tsv` directly) — consider whether your loss function needs any per-character weighting, though for CTC/seq2seq this is less standard than for classification; more often the fix is augmentation and transfer learning rather than reweighting.
- **Label/annotation quality:** transcriptions are described as expert-annotated, which is reassuring, but manuscript OCR ground truth can still have small inconsistencies (e.g., inconsistent spacing conventions for the Pada-pāṭha morpheme breaks) — spot-check a sample of transcriptions against the source page images in `sample_pages/` before trusting the labels fully.
- **Non-commercial license (CC BY-NC-SA 4.0):** if your plan involves any pretrained model with commercial licensing implications, or you intend to use outputs commercially, that's a real constraint to resolve early, not an afterthought.
- **Interpretability is low-stakes here** — for OCR the main "interpretability" need is qualitative error inspection (which lines/characters are misread) rather than feature attribution, so this shouldn't drive model choice.

---

## 8. Suggested Experiment Order & Iteration Plan

1. **Phase 1 — Pipeline correctness:** load images + transcriptions from your chosen canonical source, build a minimal CRNN+CTC baseline, confirm you can compute CER/WER correctly on val, and get *any* non-trivial number end-to-end. Goal: trust the plumbing, not performance.
2. **Phase 2 — Quick model comparisons:** try 2–3 candidate architectures (CRNN+CTC from scratch, CRNN+CTC with a pretrained CNN backbone, a fine-tuned transformer OCR checkpoint if one is available for Devanagari/Indic scripts) with default hyperparameters, using the same preprocessing, to see which family is most promising before investing further.
3. **Phase 3 — Preprocessing/augmentation ablations:** systematically test line-height normalization choices, augmentation strength, and whether binarization helps or hurts, always evaluating on the same fixed val set for fair comparison.
4. **Phase 4 — Hyperparameter tuning and light ensembling:** tune learning rate, sequence-length handling, decoding strategy (greedy vs. beam search for CTC/seq2seq); consider simple ensembling of a couple of trained checkpoints if compute allows.
5. **Phase 5 — Advanced techniques, only if time/compute allow:** synthetic data generation (rendering additional Devanagari text in similar fonts/styles to supplement the tiny real training set) is probably the single highest-leverage "advanced" technique here, given how small and singleton-heavy the real dataset is; stacking/pseudo-labeling are lower priority for a dataset this size.

**Rationale for this order:** with only 539 training lines and a genuinely small val/test set, the biggest wins come from getting transfer learning and augmentation right early (Phases 1–3), not from late-stage tuning tricks (Phase 4–5) — squeezing hyperparameters on a dataset this size has a low ceiling compared to giving the model more effective training signal via pretraining and synthetic augmentation.

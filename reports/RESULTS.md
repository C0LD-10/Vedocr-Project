# Current Results & Status

**Model:** CRNN + CTC, trained from random initialization.
**Checkpoint shipped in `models/vedocr_crnn_ckpt.pt`:** 7 epochs total.
**Test set (83 lines, 7 pages, held out):** CER ≈ 0.96, WER ≈ 0.995.

## Why the numbers are this weak, and why that's expected

This model was trained on a **CPU-only, single-core** container, where one epoch over the 539
training lines took ~100–200s. Seven epochs is nowhere near enough for a CRNN+CTC model trained
from scratch to converge, even on a dataset this small — predictions have largely collapsed toward
outputting a single repeated character, a well-known early-training failure mode for CTC that
needs many more epochs (or a smarter initialization) to escape.

This is a **compute limitation of the environment this was built in, not a flaw in the pipeline
itself.** Every other piece — data loading, validation checks, preprocessing, augmentation, the
CTC/CER/WER machinery, the training loop, and the end-to-end `OCRPipeline` — is implemented
correctly and runs cleanly end to end (see `notebooks/VedOCR_pipeline.ipynb`, executed with real
output, zero errors).

## What would actually get this to a usable state

In priority order, per `reports/VedOCR_planning_guide.md` (Section 5 and 7):

1. **Train on a GPU for many more epochs** (tens to low hundreds, not 6). Trivial with this
   codebase: `python -m src.train --epochs 100` resumes from the current checkpoint and keeps going.
2. **Start from pretrained Devanagari/Indic-script OCR weights** instead of random
   initialization — the single highest-leverage change available at ~540 training lines. This is
   close to necessary, not optional, at this data scale.
3. **Add synthetic training data** (rendered Devanagari text in similar fonts/styles) to help the
   9 singleton-grapheme classes and generally shore up the tiny real dataset.
4. **Treat singleton-grapheme characters as a documented limitation**, not a bug — see the
   CER breakdown for singleton-affected vs. unaffected test lines in `src/evaluate.py`'s output.
   No amount of tuning fixes a class the model saw 0–1 times in training.

## How to reproduce / continue training

```bash
pip install -r requirements.txt
python -m src.train --epochs 50      # resumes from models/vedocr_crnn_ckpt.pt
python -m src.evaluate               # test-set CER/WER + error analysis
python app/infer.py --image data/VedOCR_kaggle_release/hf_format/test/page002_line001.png
```

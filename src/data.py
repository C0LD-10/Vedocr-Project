"""Load the fixed, page-level train/val/test splits and run cheap integrity
checks before any modeling.
"""
import os
import pandas as pd
from PIL import Image


def load_split(split, data_root):
    """`hf_format/{split}/metadata.csv` is the single source of truth (over
    master.tsv / splits/*.tsv / jsonl/*.jsonl, which describe the same 681
    lines). Do not re-shuffle at the line level -- the split is fixed at the
    page level to prevent handwriting-style leakage between splits.
    """
    path = os.path.join(data_root, f"hf_format/{split}/metadata.csv")
    df = pd.read_csv(path)
    df["path"] = df["file_name"].apply(lambda x: os.path.join(data_root, f"hf_format/{split}", x))
    df["split"] = split
    return df


def load_all_splits(data_root):
    return {s: load_split(s, data_root) for s in ("train", "val", "test")}


def validate_dataset(splits, tokenizer):
    """Runs the checks called out in the planning guide: unreadable images,
    empty transcriptions, and (most important for this dataset) vocab coverage
    and singleton/rare grapheme classes. Returns a dict report rather than just
    printing, so it can be asserted on in tests or logged.
    """
    report = {}

    bad_images = []
    for df in splits.values():
        for p in df["path"]:
            try:
                Image.open(p).verify()
            except Exception as e:
                bad_images.append((p, str(e)))
    report["unreadable_images"] = bad_images

    report["empty_transcriptions"] = {
        name: int((df["text"].str.strip() == "").sum()) for name, df in splits.items()
    }

    vocab_set = set(tokenizer.chars)
    report["out_of_vocab_chars"] = {
        name: sorted(set("".join(df["text"])) - vocab_set) for name, df in splits.items()
    }

    train_char_counts = pd.Series(list("".join(splits["train"]["text"]))).value_counts()
    singletons = train_char_counts[train_char_counts <= 1].index.tolist()
    report["singleton_chars"] = singletons

    def contains_singleton(text):
        return any(c in singletons for c in text)

    report["lines_with_singleton_char"] = {
        name: int(df["text"].apply(contains_singleton).sum()) for name, df in splits.items()
    }
    return report

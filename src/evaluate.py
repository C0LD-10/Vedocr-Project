"""Final, single evaluation on the held-out test split, run once after all
training/tuning -- plus the singleton-grapheme error breakdown called out in
the planning guide (some characters are close to unlearnable given how few
training examples they had; that's worth reporting separately, not blending
into one averaged number).

    python -m src.evaluate
"""
import argparse

import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.tokenizer import Tokenizer
from src.data import load_split, validate_dataset
from src.dataset import LineDataset, collate_fn
from src.model import CRNN
from src.train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = Tokenizer(cfg["data"]["vocab_path"])
    splits = {s: load_split(s, cfg["data"]["root"]) for s in ("train", "val", "test")}
    report = validate_dataset(splits, tokenizer)
    singletons = report["singleton_chars"]

    target_h, target_w = cfg["preprocessing"]["target_h"], cfg["preprocessing"]["target_w"]
    test_ds = LineDataset(splits["test"], tokenizer, target_h, target_w, augment=False)
    test_loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"],
                              shuffle=False, collate_fn=collate_fn)

    model = CRNN(tokenizer.n_classes, cfg["model"]["rnn_hidden"], cfg["model"]["rnn_layers"]).to(device)
    state = torch.load(cfg["paths"]["checkpoint"], map_location=device)
    model.load_state_dict(state["model"])
    print(f"loaded checkpoint from epoch {state['epoch']}")

    metrics, examples = evaluate(test_loader, model, tokenizer, device,
                                  max_examples=8, return_examples=True)
    print(f"\nTEST  CER = {metrics['CER']:.3f}   WER = {metrics['WER']:.3f}   (n={metrics['n']} lines)")

    print("\nSample predictions vs. references:")
    for ref, pred in examples:
        print(f"  ref : {ref[:60]}")
        print(f"  pred: {pred[:60] if pred else '(empty prediction)'}")

    def contains_singleton(text):
        return any(c in singletons for c in text)

    affected = splits["test"][splits["test"]["text"].apply(contains_singleton)]
    unaffected = splits["test"][~splits["test"]["text"].apply(contains_singleton)]

    def cer_on_subset(df):
        if len(df) == 0:
            return None
        ds = LineDataset(df, tokenizer, target_h, target_w, augment=False)
        loader = DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=False,
                             collate_fn=collate_fn)
        return evaluate(loader, model, tokenizer, device)["CER"]

    print(f"\ntest CER, lines WITH a singleton-class char   : {cer_on_subset(affected)} (n={len(affected)})")
    print(f"test CER, lines WITHOUT a singleton-class char: {cer_on_subset(unaffected)} (n={len(unaffected)})")


if __name__ == "__main__":
    main()

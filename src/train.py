"""Resumable training loop for the CRNN + CTC OCR model, plus a CLI entrypoint:

    python -m src.train --epochs 20

Checkpoints (model + optimizer + epoch + history) are saved after every epoch,
so re-running the same command resumes instead of restarting -- useful in
general, and specifically because this project was iterated on in a
compute-constrained CPU environment where training had to proceed in short,
resumable chunks.
"""
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_config
from src.tokenizer import Tokenizer, BLANK_IDX
from src.data import load_split
from src.dataset import LineDataset, collate_fn
from src.model import CRNN
from src.metrics import char_error_rate, word_error_rate


@torch.no_grad()
def evaluate(loader, model, tokenizer, device, max_examples=None, return_examples=False):
    model.eval()
    total_cer, total_wer, n = 0.0, 0.0, 0
    examples = []
    for imgs, labels_cat, label_lengths, texts in loader:
        imgs = imgs.to(device)
        out = model(imgs).log_softmax(2)
        preds = out.argmax(2).cpu().numpy()
        for i in range(imgs.size(0)):
            pred_text = tokenizer.decode_greedy(preds[i].tolist())
            total_cer += char_error_rate(pred_text, texts[i])
            total_wer += word_error_rate(pred_text, texts[i])
            n += 1
            if return_examples and len(examples) < (max_examples or 5):
                examples.append((texts[i], pred_text))
    result = {"CER": total_cer / n, "WER": total_wer / n, "n": n}
    if return_examples:
        return result, examples
    return result


def train_model(model, train_loader, val_loader, tokenizer, epochs, lr, device,
                 checkpoint_path=None, resume=True):
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start_epoch = 0
    history = {"epoch": [], "train_loss": [], "val_CER": [], "val_WER": []}
    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optim"])
        start_epoch = state["epoch"]
        history = state.get("history", history)
        print(f"resumed from epoch {start_epoch}")
    else:
        # nudge the classifier away from immediately collapsing to
        # "predict blank/space for every timestep" -- a well-known early-training
        # failure mode for CTC on small datasets. Only relevant on a fresh start.
        with torch.no_grad():
            model.fc.bias[BLANK_IDX] -= 2.0

    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        t0 = time.time()
        for imgs, labels_cat, label_lengths, texts in train_loader:
            imgs = imgs.to(device)
            labels_cat = labels_cat.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            out_log = out.log_softmax(2).permute(1, 0, 2)  # (T, B, C) for CTCLoss
            input_lengths = torch.full((imgs.size(0),), out.size(1), dtype=torch.long)
            loss = ctc_loss_fn(out_log, labels_cat, input_lengths, label_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        val_metrics = evaluate(val_loader, model, tokenizer, device)
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(epoch_loss / n_batches)
        history["val_CER"].append(val_metrics["CER"])
        history["val_WER"].append(val_metrics["WER"])
        print(f"epoch {epoch+1:3d}: loss={epoch_loss/n_batches:.3f}  "
              f"val_CER={val_metrics['CER']:.3f}  val_WER={val_metrics['WER']:.3f}  "
              f"({time.time()-t0:.1f}s)")

        if checkpoint_path:
            torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(),
                        "epoch": epoch + 1, "history": history}, checkpoint_path)

    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs")
    parser.add_argument("--no-resume", action="store_true", help="ignore existing checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["training"]["seed"])

    tokenizer = Tokenizer(cfg["data"]["vocab_path"])
    train_df = load_split("train", cfg["data"]["root"])
    val_df = load_split("val", cfg["data"]["root"])

    target_h, target_w = cfg["preprocessing"]["target_h"], cfg["preprocessing"]["target_w"]
    train_ds = LineDataset(train_df, tokenizer, target_h, target_w, augment=True,
                            seed=cfg["training"]["seed"])
    val_ds = LineDataset(val_df, tokenizer, target_h, target_w, augment=False)

    batch_size = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = CRNN(tokenizer.n_classes, cfg["model"]["rnn_hidden"], cfg["model"]["rnn_layers"]).to(device)

    epochs = args.epochs or cfg["training"]["epochs"]
    train_model(
        model, train_loader, val_loader, tokenizer,
        epochs=epochs, lr=cfg["training"]["lr"], device=device,
        checkpoint_path=cfg["paths"]["checkpoint"], resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()

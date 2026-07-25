"""The applied pipeline: one object bundling preprocessing, the trained model,
and CTC decoding behind a single `.predict(image_path)` call, saveable/loadable
as one artifact so preprocessing config and model weights can never drift apart
or get mismatched.
"""
import numpy as np
import torch
from PIL import Image

from src.model import CRNN


class OCRPipeline:
    def __init__(self, model, target_h, target_w, char2idx, idx2char, blank_idx, device="cpu"):
        self.model = model.to(device).eval()
        self.target_h = target_h
        self.target_w = target_w
        self.char2idx = char2idx
        self.idx2char = idx2char
        self.blank_idx = blank_idx
        self.device = device

    def _preprocess(self, path):
        im = Image.open(path).convert("L")
        w, h = im.size
        new_w = min(int(w * self.target_h / h), self.target_w)
        im = im.resize((new_w, self.target_h))
        canvas = Image.new("L", (self.target_w, self.target_h), color=255)
        canvas.paste(im, (0, 0))
        arr = np.array(canvas, dtype=np.float32) / 255.0
        arr = 1.0 - arr
        return torch.tensor(arr[None, None, :, :], dtype=torch.float32)

    def _decode(self, indices):
        out, prev = [], None
        for i in indices:
            if i != self.blank_idx and i != prev:
                out.append(self.idx2char.get(i, ""))
            prev = i
        return "".join(out)

    @torch.no_grad()
    def predict(self, image_path):
        x = self._preprocess(image_path).to(self.device)
        logits = self.model(x).log_softmax(2)
        pred_idx = logits.argmax(2)[0].cpu().tolist()
        return self._decode(pred_idx)

    def save(self, path):
        torch.save({
            "model_state": self.model.state_dict(),
            "target_h": self.target_h,
            "target_w": self.target_w,
            "char2idx": self.char2idx,
            "idx2char": self.idx2char,
            "blank_idx": self.blank_idx,
        }, path)

    @classmethod
    def load(cls, path, n_classes, rnn_hidden, rnn_layers, device="cpu"):
        state = torch.load(path, map_location=device)
        model = CRNN(n_classes, rnn_hidden, rnn_layers)
        model.load_state_dict(state["model_state"])
        return cls(model, state["target_h"], state["target_w"],
                    state["char2idx"], state["idx2char"], state["blank_idx"], device)

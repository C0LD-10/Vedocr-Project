"""PyTorch Dataset wrapping preprocessing/augmentation/tokenization, plus a
collate function matching what nn.CTCLoss expects (flat concatenated targets +
per-sample lengths, not padded labels).
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing import preprocess_image, augment_array


class LineDataset(Dataset):
    def __init__(self, df, tokenizer, target_h, target_w, augment=False, seed=42):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.target_h = target_h
        self.target_w = target_w
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        arr = preprocess_image(row["path"], self.target_h, self.target_w)
        if self.augment:
            arr = augment_array(arr, self.rng)
        label = self.tokenizer.encode(row["text"])
        return (
            torch.tensor(arr, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
            row["text"],
        )


def collate_fn(batch):
    imgs, labels, texts = zip(*batch)
    imgs = torch.stack(imgs)
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    labels_cat = torch.cat(labels)
    return imgs, labels_cat, label_lengths, texts

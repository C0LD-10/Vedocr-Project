"""CRNN: CNN encoder (asymmetric pooling to collapse height while preserving
width) + bidirectional LSTM + linear classifier per timestep, trained with CTC.

Chosen over a from-scratch transformer given the dataset size (~540 training
lines) -- see reports/VedOCR_planning_guide.md, Section 5.
"""
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, n_classes, rnn_hidden=256, rnn_layers=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),          # H32->16, W->W/2
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),        # H16->8,  W->W/4
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2, 1)),     # H8->4,   W unchanged
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2, 1)),     # H4->2,   W unchanged
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(),                          # H2->1
        )
        self.rnn = nn.LSTM(512, rnn_hidden, num_layers=rnn_layers,
                            bidirectional=True, batch_first=True)
        self.fc = nn.Linear(rnn_hidden * 2, n_classes)

    def forward(self, x):
        f = self.cnn(x)                    # (B, C, 1, W')
        f = f.squeeze(2).permute(0, 2, 1)  # (B, W', C)
        r, _ = self.rnn(f)
        return self.fc(r)                   # (B, W', n_classes) raw logits

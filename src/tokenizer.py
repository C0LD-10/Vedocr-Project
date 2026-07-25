"""Character-level tokenizer for VedOCR.

Index 0 is reserved for the CTC blank symbol. Everything else is loaded from
`vocab/char_vocab.txt` in the dataset, so the vocabulary is a property of the
data, not something guessed at in code.
"""

BLANK_IDX = 0


class Tokenizer:
    def __init__(self, vocab_path):
        with open(vocab_path, encoding="utf-8") as f:
            self.chars = [c for c in f.read().split("\n") if c != ""]
        self.char2idx = {c: i + 1 for i, c in enumerate(self.chars)}
        self.idx2char = {i + 1: c for i, c in enumerate(self.chars)}
        self.n_classes = len(self.chars) + 1  # + blank

    def encode(self, text):
        """String -> list[int]. Silently drops characters missing from the vocab
        (run the validation checks in src/data.py to confirm this never actually
        happens on your split before trusting a model trained this way)."""
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def decode_greedy(self, indices):
        """CTC greedy decode: collapse repeats, drop blanks."""
        out, prev = [], None
        for i in indices:
            if i != BLANK_IDX and i != prev:
                out.append(self.idx2char.get(i, ""))
            prev = i
        return "".join(out)

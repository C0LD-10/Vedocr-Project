"""Image preprocessing (deterministic, used at train/val/test/inference time)
and augmentation (train-only).
"""
import numpy as np
from PIL import Image


def preprocess_image(path, target_h, target_w):
    """Grayscale -> resize to fixed height (aspect-ratio preserved) -> pad/crop to
    fixed width -> normalize to [0,1] -> invert so ink is high-signal and the
    (white) manuscript background is near zero. All choices here are fixed
    constants, not fit on the data, so this step carries no train/test leakage risk.
    """
    im = Image.open(path).convert("L")
    w, h = im.size
    new_w = int(w * target_h / h)
    if new_w > target_w:
        new_w = target_w
    im = im.resize((new_w, target_h))
    canvas = Image.new("L", (target_w, target_h), color=255)
    canvas.paste(im, (0, 0))
    arr = np.array(canvas, dtype=np.float32) / 255.0
    arr = 1.0 - arr
    return arr[None, :, :]  # shape (1, H, W)


def augment_array(arr, rng=None):
    """Light, manuscript-appropriate augmentation on a preprocessed (1,H,W) array
    in [0,1] inverted-ink space. Train split only -- never apply to val/test.

    Deliberately avoided: horizontal flips (destroys script directionality),
    aggressive cropping (risks cutting off accent marks above/below the base
    glyph), and color augmentation beyond mild contrast/brightness jitter.
    """
    rng = rng or np.random.default_rng()
    out = arr.copy()

    scale = rng.uniform(0.85, 1.15)
    out = np.clip(out * scale, 0.0, 1.0)

    shift = rng.integers(-6, 7)
    if shift != 0:
        out = np.roll(out, shift, axis=2)
        if shift > 0:
            out[:, :, :shift] = 0.0
        else:
            out[:, :, shift:] = 0.0

    noise = rng.normal(0, 0.02, size=out.shape).astype(np.float32)
    out = np.clip(out + noise, 0.0, 1.0)
    return out

"""Character Error Rate (CER) and Word Error Rate (WER) -- the standard HTR/OCR
metrics, computed via normalized Levenshtein edit distance. Not accuracy/F1,
which don't apply to variable-length sequence output.
"""


def edit_distance(a, b):
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            tmp = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = tmp
    return dp[m]


def char_error_rate(pred, ref):
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(pred, ref) / len(ref)


def word_error_rate(pred, ref):
    pred_w, ref_w = pred.split(), ref.split()
    if len(ref_w) == 0:
        return 0.0 if len(pred_w) == 0 else 1.0
    return edit_distance(pred_w, ref_w) / len(ref_w)

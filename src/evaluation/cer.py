from __future__ import annotations

from src.postprocess.vietnamese_text import normalize_vietnamese_text


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    m, n = len(reference), len(hypothesis)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            old = dp[j]
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = old
    return dp[n]


def cer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    if normalize:
        reference = normalize_vietnamese_text(reference)
        hypothesis = normalize_vietnamese_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(list(reference), list(hypothesis)) / len(reference)

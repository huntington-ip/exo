# DeepSeek V4.1 Flash 1017 on six M3 Ultras

The [prose profile](README.md#single-stream-dspark-tuning) reached **78.77 tokens/s** for one stream across 24 requests. The earlier baseline at `8e910ebd` measured 72.55 tokens/s on a separate run. That is an observed 8.6% increase. Hardware load and run order can affect comparisons across runs.

## Paired cutoff test

The optimized build used two proposals, adaptive DSpark, GPU Engram, no prompt lookup and a first cutoff of −0.8. Seven policies were screened on four greedy prompts at 112 tokens. The fastest alternative with matching text used −0.45 for the second cumulative score. For validation, requests alternated the two settings on the same loaded model with draft tracing off. Slots were reset before each request. The trial harness capped the proposal length on the leader. The deployed profile sets the maximum to two at initialization.

The table pools generated tokens after the first over elapsed decode time after first emission. All 24 sequences at both thresholds matched the earlier baseline token for token. The held-out prompts were absent from the policy screen and also appear in the overall and temperature groups.

| Requests | Count | Second cutoff −0.8 (tok/s) | Second cutoff −0.45 (tok/s) |
|---|---:|---:|---:|
| All | 24 | 78.36 | 78.77 |
| Greedy | 12 | 79.10 | 79.85 |
| Temperature 0.7 | 12 | 77.64 | 77.73 |
| Held out | 8 | 78.06 | 78.47 |

The tighter cutoff was faster on 16 of 24 requests and reduced mean time per step from 22.13 to 21.62 ms. Output per step fell from 1.73 to 1.70 tokens. The pooled improvement from the cutoff alone was 0.53%. A single paired pass cannot establish how consistently this small difference will repeat.

An additional 868-token synthetic prompt took about 4.83 seconds to first token with either setting. With the optimized kernels and −0.8 at both positions, the output first differed from the earlier baseline at token 87 of 96. With −0.45 at position two, all 96 tokens matched on this run. Verification width can change output even with greedy sampling.

## Production check

One 128-token streaming prose request measured 72.92 tokens/s before deployment and 79.15 afterward. Response text was identical. A separate 454-token prompt returned the expected answer in 2.42 seconds. These are individual API smoke checks. The paired measurements above use native per-step timings.

# Comparison

Two definitions were left loose in the proposal. Both are fixed here, and the bounds below are the ones from the cited papers.

**Strong lookahead of length ℓ** (Albers 1997), while serving request \(p_t\). The algorithm sees \(p_{t+1}, \ldots, p_{t'}\), where \(t'\) is the smallest index \(s > t\) such that \(\{p_t, p_{t+1}, \ldots, p_s\}\) contains \(\ell + 1\) distinct pages. This is not “the next ℓ requests.” Repeating each request ℓ times kills that weaker window, and the competitive ratio stays \(k\). Breslauer’s positive lookahead bound is for a different measure again (natural lookahead) and is not the ratio in this table.

**Next-arrival error**, for true next arrival \(y_t\) and prediction \(h_t\):

- \(\eta^+ = \sum_t \max(h_t - y_t, 0)\): predicted later than the truth, so the page looks safe to evict.
- \(\eta^- = \sum_t \max(y_t - h_t, 0)\): predicted sooner than the truth, so the algorithm may keep a useless page.
- \(\eta = \eta^+ + \eta^- = \sum_t |h_t - y_t|\): the absolute error used by Lykouris and Vassilvitskii. Their proof does not separate the two sides.

The \(k\)-competitive bound for LRU and FIFO is Sleator and Tarjan 1985, not Breslauer.

| Algorithm | Information | Error measure | Consistency | Robustness |
| --- | --- | --- | --- | --- |
| LRU (FIFO is the same ratio) | Past requests only | None | \(k\) | \(k\) |
| Marker | Past requests, random unmarked eviction | None | \(2H_k\) | \(2H_k\) |
| OPT (Belady) | The whole trace | None | 1 | 1 |
| LRU-LA(ℓ) | Strong lookahead of length ℓ | Exact, so no error | \(k - \ell\) for \(0 \le \ell \le k - 2\) | \(k - \ell\) (the window is exact) |
| Blind oracle | Predicted next-arrival time of each cached page | \(\eta = \eta^+ + \eta^-\) | 1 (matches OPT when \(\eta = 0\)) | Unbounded |
| Predictive Marker | Predicted next-arrival time, used only to choose an unmarked page. A blame chain longer than \(H_k\) switches to random eviction | \(\eta = \eta^+ + \eta^-\). \(\eta^+\) and \(\eta^-\) are recorded separately; the proof uses their sum | 2 when \(\eta = 0\) | \(4H_k\) |
| Hybrid(ℓ) | Predictive Marker, and it will not evict a page that appears in a strong-lookahead window of length ℓ while another unmarked page sits outside that window | Same \(\eta^+, \eta^-\) as Predictive Marker, plus an exact window | Same as Predictive Marker when the window is empty. No tighter bound is claimed | Same \(4H_k\) cap, because a long blame chain still falls back to random eviction |

Predictive Marker’s full absolute-loss bound (Lykouris and Vassilvitskii, ICML 2018, Corollary 1) is

\[
\min\left(2 + 2\sqrt{4\eta/\mathrm{OPT} + 1},\; 4H_k\right).
\]

The square-root term is loose at \(\eta = 0\); the direct argument gives 2 there. Rohatgi (SODA 2020) improves the dependence on \(\eta\). Antoniadis et al. (ICML 2023) replace the next-arrival time by one bit per request. Neither is implemented here.

Code: `LRULookahead`, `BlindOracle`, `PredictiveMarker`, and `HybridMarker`. The window is `strong_lookahead`. The two errors are `arrival_error`.

## Measured

`python -m caching.experiments --out results` (run from `src/`) writes one CSV per experiment. Traces are 10,000 requests over \(4k\) pages, \(k = 10\) unless stated. Every number is faults divided by OPT on the same trace.

- **No future information.** On the cycle over \(k+1\) pages, LRU and FIFO are at \(k\) (3.995, 7.955, 15.625 for \(k = 4, 8, 16\)), the lower bound. Marker is at about \(H_k\) there (2.07, 2.69, 3.31), within \(2H_k\).
- **Strong lookahead.** LRU-LA(ℓ) stays within \(k - \ell\) for every ℓ from 0 to 8 on every trace. On the cycle it falls from 9.91 at \(\ell = 0\) to 1.11 at \(\ell = 8\).
- **Weak lookahead.** With every request repeated \(\ell + 1\) times, the weak window gives exactly LRU’s faults (9.653) for every ℓ. The strong window on the same trace gives 4.85 at \(\ell = 1\) and 1.11 at \(\ell = 8\).
- **Prediction error.** With no error the blind oracle equals OPT and Predictive Marker is under 2 (1.39 to 1.47). As error grows, the blind oracle gets worse than LRU (up to 4.24 on the working-set trace), while Predictive Marker levels off at Marker’s ratio (about 2.13) and stays far below its bound.
- **Error asymmetry.** Predicting too early (\(\eta^-\)) hurts the blind oracle much more than predicting too late (\(\eta^+\)). On the working-set trace, \(\eta^-/\mathrm{OPT} = 219\) gives ratio 4.24, while \(\eta^+/\mathrm{OPT} = 24{,}113\) gives 3.14. A page predicted to return soon is kept, the same failure as Lykouris and Vassilvitskii’s counterexample. Their bound counts both directions equally.
- **Hybrid.** With no error, Hybrid(ℓ) equals Predictive Marker. With error it is always better than Predictive Marker. Against LRU-LA(ℓ) it wins at low error and loses at high error: on the working-set trace with \(\ell = 3\), 1.53 vs 1.76 at \(\sigma = 10\), and 1.85 vs 1.76 at \(\sigma = 5000\). That crossover is the proposal’s question of a short exact window versus a long noisy prediction.

Noise is independent per request, of scale \(\sigma\). Adding the same delay to every prediction would raise \(\eta\) without changing which page looks furthest, so it would not affect any algorithm. Early predictions are clipped at the next step, which is why \(\eta^-\) stays small at large \(\sigma\).

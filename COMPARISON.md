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

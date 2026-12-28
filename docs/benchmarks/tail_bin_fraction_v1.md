# Tail-Aware 8-Bit Quantile Binning (`tail_bin_fraction`) Benchmark

This report measures `tail_bin_fraction=0.0` (default) vs `tail_bin_fraction=0.2` on two tail-signal workloads and one bulk-signal counterexample.

> **Semantics:** Tail mass is fixed at 2% on each extreme (`[0%, 2%]` and `[98%, 100%]`). `tail_bin_fraction` controls the fraction of the 8-bit **data-bin budget** allocated to those extreme tails, not the fraction of rows considered tail. Setting `tail_bin_fraction > 0` coarsens the central bulk bins and can hurt accuracy when the signal lies in the bulk.

## Reproduce

```bash
.venv/bin/python benchmarks/tail_bin_fraction.py
```

## Results

| Workload | Metric | `tail_bin_fraction=0.0` | `tail_bin_fraction=0.2` | Delta | Fit Time (0.0 / 0.2) |
| --- | --- | ---: | ---: | ---: | ---: |
| Imbalanced tail-signal binary (`n_train=50000`, `pos_rate=0.0130`) | PR-AUC ↑ | `0.78618` | `0.79246` | `+0.00628` (`+0.8%`) | `0.486s` / `0.498s` |
| Heavy-tailed regression (`n_train=50000`, `tail_eval_frac=0.0158`) | RMSE ↓ | `0.85403` | `0.58039` | `-0.27364` (`-32.0%`) | `0.315s` / `0.337s` |
| Heavy-tailed regression (tail slice) | tail RMSE ↓ | `6.16361` | `3.91300` | `-2.25061` (`-36.5%`) | — |
| Bulk-signal counterexample (Student-t `df=3`, `sin(x0) + x1*x2/5`) | RMSE ↓ | `0.46496` | `0.52525` | `+0.06029` (`+13.0%`) | `0.396s` / `0.388s` |

## Takeaway

- Keep `tail_bin_fraction=0.0` as the default for general tabular datasets where signal sits in the central bulk (as shown by the Student-t `df=3` counterexample above, where reserving 20% of the bin budget for the extreme 2% tails raises RMSE by 13.0%).
- Consider `tail_bin_fraction` in `[0.1, 0.3]` when the target depends strongly on extreme feature values (e.g., anomaly/tail-risk events or heavy-tailed regression outliers) where finer cut resolution in the top/bottom 2% tails outweighs coarser bulk resolution.

# train slice: 16 documents

## attention_reconstruction_50pct (budget 512 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.07754 | 0.00 | 50.00 | -13.73 ± 1.00 (t=-13.8) | 0/16 |
| streaming | 0.13229 | -70.62 | 50.00 | -88.53 ± 8.06 (t=-11.0) | 0/16 |
| zsmerge | 0.06725 | 13.27 | 50.00 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.06100 | 21.32 | 50.00 | +8.22 ± 0.44 (t=18.6) | 16/16 |
| weaker_alpha0 | 0.07861 | -1.38 | 50.00 | -15.13 ± 1.01 (t=-15.0) | 0/16 |

## attention_reconstruction_20pct (budget 205 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.18703 | 0.00 | 20.02 | -12.59 ± 0.71 (t=-17.7) | 0/16 |
| streaming | 0.23775 | -27.12 | 20.02 | -40.62 ± 2.36 (t=-17.2) | 0/16 |
| zsmerge | 0.16364 | 12.51 | 20.02 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.14820 | 20.76 | 20.02 | +8.40 ± 0.43 (t=19.3) | 16/16 |
| weaker_alpha0 | 0.18814 | -0.59 | 20.02 | -13.18 ± 0.69 (t=-19.2) | 0/16 |

## attention_reconstruction_10pct (budget 102 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.27096 | 0.00 | 9.96 | -12.57 ± 0.67 (t=-18.7) | 0/16 |
| streaming | 0.31471 | -16.15 | 9.96 | -29.02 ± 1.03 (t=-28.3) | 0/16 |
| zsmerge | 0.23697 | 12.54 | 9.96 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.21398 | 21.03 | 9.96 | +8.68 ± 0.55 (t=15.8) | 16/16 |
| weaker_alpha0 | 0.27343 | -0.91 | 9.96 | -13.49 ± 0.65 (t=-20.8) | 0/16 |

## attention_reconstruction_5pct (budget 51 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.35056 | 0.00 | 4.98 | -12.86 ± 0.68 (t=-18.9) | 0/16 |
| streaming | 0.39205 | -11.84 | 4.98 | -24.89 ± 0.80 (t=-31.0) | 0/16 |
| zsmerge | 0.30547 | 12.86 | 4.98 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.27881 | 20.47 | 4.98 | +7.81 ± 0.66 (t=11.9) | 16/16 |
| weaker_alpha0 | 0.35541 | -1.38 | 4.98 | -14.25 ± 0.63 (t=-22.7) | 0/16 |

## Raw rank delta vs zsmerge (sum over experiments of weight x |coef| x improvement)

| method | delta |
|---|---|
| better_vfit | +4.026 |
| zsmerge | +0.000 |
| eviction | -6.384 |
| weaker_alpha0 | -6.920 |
| streaming | -17.714 |

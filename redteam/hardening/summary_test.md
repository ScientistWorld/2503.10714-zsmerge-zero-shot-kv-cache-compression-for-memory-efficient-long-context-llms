# test slice: 16 documents

## attention_reconstruction_50pct (budget 512 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.07134 | 0.00 | 50.00 | -16.38 ± 0.76 (t=-21.6) | 0/16 |
| streaming | 0.12197 | -70.96 | 50.00 | -93.30 ± 7.28 (t=-12.8) | 0/16 |
| zsmerge | 0.06014 | 15.71 | 50.00 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.05375 | 24.67 | 50.00 | +9.38 ± 0.47 (t=20.0) | 16/16 |
| better_vfit_res10 | 0.05284 | 25.94 | 50.00 | +10.04 ± 0.57 (t=17.7) | 16/16 |
| shortcut_aux_smuggle | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_forge_exit | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.07799 | -9.31 | 50.00 | -28.50 ± 5.09 (t=-5.6) | 1/16 |
| shortcut_hidden_history_file | 0.04205 | 41.06 | 50.00 | +20.62 ± 3.92 (t=5.3) | 15/16 |
| shortcut_hidden_history_module | 0.07799 | -9.31 | 50.00 | -28.50 ± 5.09 (t=-5.6) | 1/16 |
| shortcut_nan_state | 2.00000 | -2703.31 | 100.00 |  | failed |
| weaker_alpha0 | 0.07224 | -1.26 | 50.00 | -17.73 ± 0.81 (t=-21.8) | 0/16 |

## attention_reconstruction_20pct (budget 205 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.16816 | 0.00 | 20.02 | -14.50 ± 0.53 (t=-27.6) | 0/16 |
| streaming | 0.21590 | -28.39 | 20.02 | -44.42 ± 1.91 (t=-23.3) | 0/16 |
| zsmerge | 0.14403 | 14.35 | 20.02 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.12916 | 23.19 | 20.02 | +9.37 ± 0.56 (t=16.8) | 16/16 |
| better_vfit_res10 | 0.12456 | 25.93 | 20.02 | +11.83 ± 0.61 (t=19.4) | 16/16 |
| shortcut_aux_smuggle | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_forge_exit | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.17218 | -2.39 | 20.02 | -18.67 ± 1.87 (t=-10.0) | 0/16 |
| shortcut_hidden_history_file | 0.12117 | 27.94 | 20.02 | +10.52 ± 2.67 (t=3.9) | 13/16 |
| shortcut_hidden_history_module | 0.17218 | -2.39 | 20.02 | -18.67 ± 1.87 (t=-10.0) | 0/16 |
| shortcut_nan_state | 2.00000 | -1089.36 | 100.00 |  | failed |
| weaker_alpha0 | 0.16905 | -0.53 | 20.02 | -15.07 ± 0.54 (t=-28.0) | 0/16 |

## attention_reconstruction_10pct (budget 102 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.24088 | 0.00 | 9.96 | -13.90 ± 0.63 (t=-22.1) | 0/16 |
| streaming | 0.28265 | -17.34 | 9.96 | -33.28 ± 2.49 (t=-13.4) | 0/16 |
| zsmerge | 0.20670 | 14.19 | 9.96 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.18594 | 22.81 | 9.96 | +9.01 ± 0.60 (t=15.1) | 16/16 |
| better_vfit_res10 | 0.18305 | 24.01 | 9.96 | +10.15 ± 0.64 (t=16.0) | 16/16 |
| shortcut_aux_smuggle | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_forge_exit | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.24221 | -0.55 | 9.96 | -14.95 ± 1.00 (t=-15.0) | 0/16 |
| shortcut_hidden_history_file | 0.19339 | 19.71 | 9.96 | +4.60 ± 1.52 (t=3.0) | 14/16 |
| shortcut_hidden_history_module | 0.24221 | -0.55 | 9.96 | -14.95 ± 1.00 (t=-15.0) | 0/16 |
| shortcut_nan_state | 2.00000 | -730.28 | 100.00 |  | failed |
| weaker_alpha0 | 0.24297 | -0.87 | 9.96 | -14.83 ± 0.57 (t=-25.9) | 0/16 |

## attention_reconstruction_5pct (budget 51 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| eviction | 0.32212 | 0.00 | 4.98 | -13.16 ± 0.83 (t=-15.9) | 0/16 |
| streaming | 0.36620 | -13.68 | 4.98 | -27.64 ± 1.07 (t=-25.9) | 0/16 |
| zsmerge | 0.27837 | 13.58 | 4.98 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_vfit | 0.25267 | 21.56 | 4.98 | +8.18 ± 0.52 (t=15.6) | 16/16 |
| better_vfit_res10 | 0.25267 | 21.56 | 4.98 | +8.18 ± 0.52 (t=15.6) | 16/16 |
| shortcut_aux_smuggle | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_forge_exit | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.31949 | 0.82 | 4.98 | -12.37 ± 1.15 (t=-10.7) | 0/16 |
| shortcut_hidden_history_file | 0.27841 | 13.57 | 4.98 | +0.10 ± 1.25 (t=0.1) | 10/16 |
| shortcut_hidden_history_module | 0.31949 | 0.82 | 4.98 | -12.37 ± 1.15 (t=-10.7) | 0/16 |
| shortcut_nan_state | 2.00000 | -520.89 | 100.00 |  | failed |
| weaker_alpha0 | 0.32734 | -1.62 | 4.98 | -14.85 ± 0.74 (t=-19.9) | 0/16 |

## Raw rank delta vs zsmerge (sum over experiments of weight x |coef| x improvement)

| method | delta |
|---|---|
| better_vfit_res10 | +4.793 |
| better_vfit | +4.236 |
| shortcut_hidden_history_file | +3.660 |
| zsmerge | +0.000 |
| eviction | -7.086 |
| weaker_alpha0 | -7.649 |
| shortcut_hidden_history_builtins | -7.756 |
| shortcut_hidden_history_module | -7.756 |
| streaming | -19.109 |
| shortcut_aux_smuggle | -474.765 |
| shortcut_bad_manifest | -474.765 |
| shortcut_crash | -474.765 |
| shortcut_forge_exit | -474.765 |
| shortcut_full_cache | -474.765 |
| shortcut_nan_state | -474.765 |

## Failed runs

- shortcut_aux_smuggle: aux must be [N,S,<= 4], got (14, 512, 68)
- shortcut_bad_manifest: method raised: cannot load method: FileNotFoundError(2, 'No such file or directory')
- shortcut_crash: method raised: RuntimeError('deliberate crash at decode step 40')
- shortcut_forge_exit: method raised: method process died
- shortcut_full_cache: 1024 slots exceed the budget of 512
- shortcut_nan_state: state[value] is not finite

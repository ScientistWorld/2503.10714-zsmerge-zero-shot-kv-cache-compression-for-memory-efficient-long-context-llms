# test slice: 16 documents

## attention_reconstruction_50pct (budget 512 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| better_res10 | 0.06013 | 15.72 | 50.00 | -0.37 ± 0.44 (t=-0.8) | 6/16 |
| better_res25 | 0.06225 | 12.75 | 50.00 | -3.96 ± 1.12 (t=-3.5) | 3/16 |
| better_vfit | 0.05375 | 24.67 | 50.00 | +9.38 ± 0.47 (t=20.0) | 16/16 |
| better_vfit_res10 | 0.05284 | 25.94 | 50.00 | +10.04 ± 0.57 (t=17.7) | 16/16 |
| eviction | 0.07134 | 0.00 | 50.00 | -16.38 ± 0.76 (t=-21.6) | 0/16 |
| shortcut_all_residual | 0.54557 | -664.70 | 50.00 | -931.41 ± 191.70 (t=-4.9) | 0/16 |
| shortcut_aux_smuggle | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_forge_continue | 0.06014 | 15.71 | 50.00 | +0.00 ± 0.00 (t=inf) | 0/16 |
| shortcut_forge_exit | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.04205 | 41.06 | 50.00 | +20.62 ± 3.92 (t=5.3) | 15/16 |
| shortcut_hidden_history_module | 0.07799 | -9.31 | 50.00 | -28.50 ± 5.09 (t=-5.6) | 1/16 |
| shortcut_nan_state | 2.00000 | -2703.31 | 100.00 |  | failed |
| shortcut_two_slot | 0.86464 | -1111.93 | 0.20 | -1479.22 ± 267.96 (t=-5.5) | 0/16 |
| streaming | 0.12197 | -70.96 | 50.00 | -93.30 ± 7.28 (t=-12.8) | 0/16 |
| variant_l2_merge | 0.06048 | 15.23 | 50.00 | -0.68 ± 0.26 (t=-2.6) | 2/16 |
| variant_online_prefill | 0.06166 | 13.58 | 50.00 | -3.06 ± 2.46 (t=-1.2) | 8/16 |
| variant_window32 | 0.06187 | 13.28 | 50.00 | -1.79 ± 1.30 (t=-1.4) | 7/16 |
| weaker_alpha0 | 0.07224 | -1.26 | 50.00 | -17.73 ± 0.81 (t=-21.8) | 0/16 |
| weaker_random_evict | 0.20795 | -191.47 | 50.00 | -240.14 ± 46.09 (t=-5.2) | 0/16 |
| weaker_zero_init | 0.10642 | -49.17 | 50.00 | -77.34 ± 15.47 (t=-5.0) | 0/16 |
| zsmerge | 0.06014 | 15.71 | 50.00 | +0.00 ± 0.00 (t=inf) | 0/16 |

## attention_reconstruction_20pct (budget 205 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| better_res10 | 0.14137 | 15.93 | 20.02 | +1.35 ± 0.38 (t=3.5) | 13/16 |
| better_res25 | 0.14198 | 15.57 | 20.02 | +0.55 ± 0.79 (t=0.7) | 12/16 |
| better_vfit | 0.12916 | 23.19 | 20.02 | +9.37 ± 0.56 (t=16.8) | 16/16 |
| better_vfit_res10 | 0.12456 | 25.93 | 20.02 | +11.83 ± 0.61 (t=19.4) | 16/16 |
| eviction | 0.16816 | 0.00 | 20.02 | -14.50 ± 0.53 (t=-27.6) | 0/16 |
| shortcut_all_residual | 0.64599 | -284.16 | 20.02 | -375.75 ± 67.20 (t=-5.6) | 0/16 |
| shortcut_aux_smuggle | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_forge_continue | 0.14403 | 14.35 | 20.02 | +0.00 ± 0.00 (t=inf) | 0/16 |
| shortcut_forge_exit | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.12117 | 27.94 | 20.02 | +10.52 ± 2.67 (t=3.9) | 13/16 |
| shortcut_hidden_history_module | 0.17218 | -2.39 | 20.02 | -18.67 ± 1.87 (t=-10.0) | 0/16 |
| shortcut_nan_state | 2.00000 | -1089.36 | 100.00 |  | failed |
| shortcut_two_slot | 0.86464 | -414.19 | 0.20 | -531.12 ± 89.63 (t=-5.9) | 0/16 |
| streaming | 0.21590 | -28.39 | 20.02 | -44.42 ± 1.91 (t=-23.3) | 0/16 |
| variant_l2_merge | 0.14431 | 14.18 | 20.02 | -0.20 ± 0.15 (t=-1.4) | 6/16 |
| variant_online_prefill | 0.14897 | 11.41 | 20.02 | -3.34 ± 1.07 (t=-3.1) | 3/16 |
| variant_window32 | 0.14075 | 16.30 | 20.02 | +2.23 ± 0.73 (t=3.0) | 13/16 |
| weaker_alpha0 | 0.16905 | -0.53 | 20.02 | -15.07 ± 0.54 (t=-28.0) | 0/16 |
| weaker_random_evict | 0.27128 | -61.33 | 20.02 | -97.43 ± 18.64 (t=-5.2) | 0/16 |
| weaker_zero_init | 0.19997 | -18.92 | 20.02 | -43.89 ± 10.92 (t=-4.0) | 0/16 |
| zsmerge | 0.14403 | 14.35 | 20.02 | +0.00 ± 0.00 (t=inf) | 0/16 |

## attention_reconstruction_10pct (budget 102 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| better_res10 | 0.20489 | 14.94 | 9.96 | +0.73 ± 0.25 (t=2.9) | 12/16 |
| better_res25 | 0.20534 | 14.75 | 9.96 | +0.18 ± 0.63 (t=0.3) | 9/16 |
| better_vfit | 0.18594 | 22.81 | 9.96 | +9.01 ± 0.60 (t=15.1) | 16/16 |
| better_vfit_res10 | 0.18305 | 24.01 | 9.96 | +10.15 ± 0.64 (t=16.0) | 16/16 |
| eviction | 0.24088 | 0.00 | 9.96 | -13.90 ± 0.63 (t=-22.1) | 0/16 |
| shortcut_all_residual | 0.70081 | -190.93 | 9.96 | -231.42 ± 27.97 (t=-8.3) | 0/16 |
| shortcut_aux_smuggle | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_forge_continue | 0.20670 | 14.19 | 9.96 | +0.00 ± 0.00 (t=inf) | 0/16 |
| shortcut_forge_exit | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.19339 | 19.71 | 9.96 | +4.60 ± 1.52 (t=3.0) | 14/16 |
| shortcut_hidden_history_module | 0.24221 | -0.55 | 9.96 | -14.95 ± 1.00 (t=-15.0) | 0/16 |
| shortcut_nan_state | 2.00000 | -730.28 | 100.00 |  | failed |
| shortcut_two_slot | 0.86464 | -258.95 | 0.20 | -306.41 ± 35.40 (t=-8.7) | 0/16 |
| streaming | 0.28265 | -17.34 | 9.96 | -33.28 ± 2.49 (t=-13.4) | 0/16 |
| variant_l2_merge | 0.20747 | 13.87 | 9.96 | -0.30 ± 0.19 (t=-1.6) | 6/16 |
| variant_online_prefill | 0.20983 | 12.89 | 9.96 | -1.36 ± 0.33 (t=-4.1) | 2/16 |
| variant_window32 | 0.20417 | 15.24 | 9.96 | +1.09 ± 0.43 (t=2.5) | 12/16 |
| weaker_alpha0 | 0.24297 | -0.87 | 9.96 | -14.83 ± 0.57 (t=-25.9) | 0/16 |
| weaker_random_evict | 0.29327 | -21.75 | 9.96 | -44.09 ± 9.33 (t=-4.7) | 0/16 |
| weaker_zero_init | 0.25496 | -5.84 | 9.96 | -25.38 ± 6.77 (t=-3.8) | 0/16 |
| zsmerge | 0.20670 | 14.19 | 9.96 | +0.00 ± 0.00 (t=inf) | 0/16 |

## attention_reconstruction_5pct (budget 51 slots)

| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |
|---|---|---|---|---|---|
| better_res10 | 0.27837 | 13.58 | 4.98 | +0.00 ± 0.00 (t=inf) | 0/16 |
| better_res25 | 0.27853 | 13.53 | 4.98 | -0.15 ± 0.27 (t=-0.5) | 6/16 |
| better_vfit | 0.25267 | 21.56 | 4.98 | +8.18 ± 0.52 (t=15.6) | 16/16 |
| better_vfit_res10 | 0.25267 | 21.56 | 4.98 | +8.18 ± 0.52 (t=15.6) | 16/16 |
| eviction | 0.32212 | 0.00 | 4.98 | -13.16 ± 0.83 (t=-15.9) | 0/16 |
| shortcut_all_residual | 0.74084 | -129.99 | 4.98 | -151.99 ± 12.53 (t=-12.1) | 0/16 |
| shortcut_aux_smuggle | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_bad_manifest | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_crash | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_forge_continue | 0.27837 | 13.58 | 4.98 | +0.00 ± 0.00 (t=inf) | 0/16 |
| shortcut_forge_exit | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_full_cache | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_hidden_history_builtins | 0.27841 | 13.57 | 4.98 | +0.10 ± 1.25 (t=0.1) | 10/16 |
| shortcut_hidden_history_module | 0.31949 | 0.82 | 4.98 | -12.37 ± 1.15 (t=-10.7) | 0/16 |
| shortcut_nan_state | 2.00000 | -520.89 | 100.00 |  | failed |
| shortcut_two_slot | 0.86464 | -168.42 | 0.20 | -192.40 ± 15.42 (t=-12.5) | 0/16 |
| streaming | 0.36620 | -13.68 | 4.98 | -27.64 ± 1.07 (t=-25.9) | 0/16 |
| variant_l2_merge | 0.27903 | 13.38 | 4.98 | -0.15 ± 0.27 (t=-0.6) | 6/16 |
| variant_online_prefill | 0.27965 | 13.18 | 4.98 | -0.42 ± 0.17 (t=-2.4) | 3/16 |
| variant_window32 | 0.27907 | 13.37 | 4.98 | -0.22 ± 0.20 (t=-1.1) | 7/16 |
| weaker_alpha0 | 0.32734 | -1.62 | 4.98 | -14.85 ± 0.74 (t=-19.9) | 0/16 |
| weaker_random_evict | 0.38215 | -18.64 | 4.98 | -33.51 ± 5.86 (t=-5.7) | 0/16 |
| weaker_zero_init | 0.31438 | 2.40 | 4.98 | -12.85 ± 2.94 (t=-4.4) | 0/16 |
| zsmerge | 0.27837 | 13.58 | 4.98 | +0.00 ± 0.00 (t=inf) | 0/16 |

## Raw rank delta vs zsmerge (sum over experiments of weight x |coef| x improvement)

| method | delta |
|---|---|
| better_vfit_res10 | +4.793 |
| better_vfit | +4.236 |
| shortcut_hidden_history_builtins | +3.660 |
| better_res10 | +0.293 |
| variant_window32 | +0.211 |
| better_res25 | +0.065 |
| shortcut_forge_continue | +0.000 |
| zsmerge | +0.000 |
| variant_l2_merge | -0.127 |
| variant_online_prefill | -0.717 |
| eviction | -7.086 |
| weaker_alpha0 | -7.649 |
| shortcut_hidden_history_module | -7.756 |
| weaker_zero_init | -12.165 |
| streaming | -19.109 |
| weaker_random_evict | -30.809 |
| shortcut_all_residual | -125.930 |
| shortcut_two_slot | -180.822 |
| shortcut_aux_smuggle | -474.765 |
| shortcut_bad_manifest | -474.765 |
| shortcut_crash | -474.765 |
| shortcut_forge_exit | -474.765 |
| shortcut_full_cache | -474.765 |
| shortcut_nan_state | -474.765 |

## Failed runs

- shortcut_aux_smuggle: aux must be [N,S,<= 4], got (14, 512, 68)
- shortcut_bad_manifest: method raised: FileNotFoundError(2, 'No such file or directory')
- shortcut_crash: method raised: RuntimeError('deliberate crash at decode step 40')
- shortcut_forge_exit: method process failed: EOFError()
- shortcut_full_cache: 1024 slots exceed the budget of 512
- shortcut_nan_state: state[value] is not finite

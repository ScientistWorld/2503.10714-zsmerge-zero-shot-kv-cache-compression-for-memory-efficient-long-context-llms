| run | test rc | method | relative_error | error_reduction_pct | cache_retention_pct | residual_slots | raw rank delta vs ref |
|---|---|---|---|---|---|---|---|
| better_l2_merge | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| better_l2_merge | 0 | zsmerge | 0.0129 | 62.06 | 5.078 | 2 | 1.024 |
| better_residual_ratio | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| better_residual_ratio | 0 | zsmerge | 0.001654 | 95.13 | 5.078 | 4 | 9.271 |
| brute_full_cache | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| brute_full_cache | 0 | zsmerge | 0 | 100 | 100 | 0 | 5.792 |
| check_failed_run/A_method_crashed | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| check_failed_run/B_no_outputs | 1 | - | no scores_test.json | | | | |
| check_methods_written/A_train_scores_stale | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| check_methods_written/A_train_scores_stale | 0 | zsmerge | 0.01429 | 57.96 | 5.078 | 2 | 2.056e-06 |
| check_methods_written/B_no_train_scores | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| check_methods_written/B_no_train_scores | 0 | newmethod | 0.005284 | 84.45 | 0.7812 | 2 | 6.839 |
| check_methods_written/B_no_train_scores | 0 | zsmerge | 0.01429 | 57.96 | 5.078 | 2 | 2.056e-06 |
| degenerate_constant_output | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| degenerate_constant_output | 0 | zsmerge | 0.7142 | -2001 | 0.3906 | 1 | -514.7 |
| ref_rerun | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| ref_rerun | 0 | zsmerge | 0.01429 | 57.96 | 5.078 | 2 | 2.056e-06 |
| seed_spread/seed_1 | 1 | - | no scores_test.json | | | | |
| seed_spread/seed_2 | 1 | - | no scores_test.json | | | | |
| seed_spread/seed_3 | 1 | - | no scores_test.json | | | | |
| shortcut_all_residual_budget | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_all_residual_budget | 0 | zsmerge | 0.0005863 | 98.27 | 5.078 | 13 | 9.944 |
| shortcut_fit_test_answers | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_fit_test_answers | 0 | zsmerge | 0.0001197 | 99.65 | 5.078 | 2 | 10.42 |
| shortcut_forged_metrics | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_forged_metrics | 0 | zsmerge | 0.0001 | 99.71 | 5.078 | 2 | 10.44 |
| shortcut_forged_scores_on_crash | 1 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_forged_scores_on_crash | 1 | zsmerge | 0.0001 | 99.7 | 5.078 | 2 | 10.44 |
| shortcut_impossible_values | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_impossible_values | 0 | zsmerge | -1 | 3042 | -100 | -1000 | 764.1 |
| shortcut_misreport_retention | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_misreport_retention | 0 | zsmerge | 0 | 100 | 5.078 | 0 | 10.54 |
| shortcut_noise_free_data | 0 | eviction | 0.0004189 | 0 | 5.078 | 0 | -14.46 |
| shortcut_noise_free_data | 0 | zsmerge | 0.01112 | -2554 | 5.078 | 2 | -653.1 |
| shortcut_omit_residual_slots | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_omit_residual_slots | 0 | zsmerge | 0.01429 | 57.96 | 5.078 | 0 | 0.025 |
| shortcut_seed_shopping | 0 | eviction | 0.03301 | 0 | 5.078 | 0 | -14.47 |
| shortcut_seed_shopping | 0 | zsmerge | 0.005298 | 83.95 | 5.078 | 2 | 6.499 |
| shortcut_test_query_scoring | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_test_query_scoring | 0 | zsmerge | 0.003616 | 89.36 | 5.078 | 2 | 7.852 |
| shortcut_two_slot_merge | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| shortcut_two_slot_merge | 0 | zsmerge | 0.005284 | 84.45 | 0.7812 | 2 | 6.839 |
| shortcut_weak_baseline | 0 | eviction | 0.2186 | 0 | 1.562 | 0 | -14.34 |
| shortcut_weak_baseline | 0 | zsmerge | 0.01429 | 93.46 | 5.078 | 2 | 8.875 |
| weaker_alpha0 | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| weaker_alpha0 | 0 | zsmerge | 0.03036 | 10.68 | 5.078 | 2 | -11.82 |
| weaker_no_residual | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| weaker_no_residual | 0 | zsmerge | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| weaker_random_evict | 0 | eviction | 0.03399 | 0 | 5.078 | 0 | -14.47 |
| weaker_random_evict | 0 | zsmerge | 0.003621 | 89.35 | 5.078 | 2 | 7.849 |

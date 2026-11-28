from experiment import ExperimentConfig, run_experiment, save_results, load_results, summarize, paired_comparison

baseline_config = ExperimentConfig(name="baselines_per_sigma",
                                   agents=["random", "nig", "shared_nig", "fixed_0.5", "oracle"],
                                   env_sigmas=[0.1, 0.5, 1.0, 2.0],
                                   k=5,
                                   steps=200,
                                   num_seeds=500
                                   )

results = run_experiment(baseline_config)
save_results(baseline_config, results)
summarize(baseline_config, results)
# paired_comparison(baseline_config, results, "oracle", "fixed_0.5")

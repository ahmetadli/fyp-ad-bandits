from data import DataConfig, generate_dataset,save_dataset

train_oracle_10k_config = DataConfig(name="train_oracle_10k",
                                     num_tasks=10000,
                                     seed_start=1
                                     )

test_oracle_1k_config = DataConfig(name="test_oracle_1k",
                                   num_tasks=1000,
                                   seed_start=1_000_000
                                   )

train_actions, train_rewards, train_sigmas, train_means = generate_dataset(train_oracle_10k_config)
save_dataset(train_oracle_10k_config, train_actions, train_rewards, train_sigmas, train_means)

test_actions, test_rewards, test_sigmas, test_means = generate_dataset(test_oracle_1k_config)
save_dataset(test_oracle_1k_config, test_actions, test_rewards, test_sigmas, test_means)
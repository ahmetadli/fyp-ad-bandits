from dataclasses import dataclass, asdict
import json
import os
import numpy as np
import torch
import torch.nn as nn
from ad import ADModel, make_inputs
from data import load_dataset, DataConfig


@dataclass
class TrainConfig:
    name: str
    train_data: str
    test_data: str
    d_model: int = 64
    n_heads: int =  4
    n_layers: int = 2
    max_len: int  = 200
    lr: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 64
    epochs: int = 50
    seed: int = 0


def train(config):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(config.seed)
    config_train, actions_train, rewards_train, sigmas_train, means_train = load_dataset(config.train_data)
    config_test, actions_test, rewards_test, sigmas_test, means_test = load_dataset(config.test_data)
    k = config_train.k

    train_inputs, train_actions = make_inputs(actions_train, rewards_train, k)
    test_inputs, test_actions = make_inputs(actions_test, rewards_test, k)

    train_inputs = torch.tensor(train_inputs, dtype=torch.float32).to(device)
    train_targets = torch.tensor(train_actions, dtype=torch.long).to(device)
    test_inputs = torch.tensor(test_inputs, dtype=torch.float32).to(device)
    test_targets = torch.tensor(test_actions, dtype=torch.long).to(device)

    model = ADModel(k, config.max_len, config.d_model, config.n_heads, config.n_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(train_inputs.shape[0], device=device)
        total = 0.0
        for start in range(0, order.shape[0], config.batch_size):
            idx = order[start:start + config.batch_size]
            logits = model(train_inputs[idx])
            loss = loss_fn(logits.reshape(-1, k), train_targets[idx].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)

        with torch.no_grad():
            model.eval()
            test_logits = model(test_inputs)
            test_loss = loss_fn(test_logits.reshape(-1, k), test_targets.reshape(-1)).item()
        history.append({"epoch": epoch, "train_loss": total / order.shape[0], "test_loss": test_loss})
        print(history[-1])
    return  model, history


def save_model(config, model, history):
    folder = f"models/{config.name}"
    if os.path.exists(folder):
        raise FileExistsError(f"{folder} already exists")
    os.makedirs(folder)
    torch.save(model.state_dict(), f"{folder}/model.pt")
    with open(f"{folder}/config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)

    with open(f"{folder}/history.json", "w") as f:
        json.dump(history, f, indent=2)

def load_model(name, device):
    folder = f"models/{name}"
    with open(folder + "/config.json", "r") as f:
        config = json.load(f)
        config = TrainConfig(**config)
    with open(f"data/{config.train_data}/config.json", "r") as f:
        data = DataConfig(**json.load(f))
        k = data.k
    model = ADModel(k, config.max_len, config.d_model, config.n_heads, config.n_layers).to(device)
    model.load_state_dict(torch.load(folder + "/model.pt", map_location=device))
    model.eval()
    return model, config


if __name__ == "__main__":
    config = TrainConfig(name="ad_mixed_v2_repro",
                         train_data="train_oracle_10k",
                         test_data="test_oracle_1k")

    if os.path.exists(f"models/{config.name}"):
        raise FileExistsError(f"models/{config.name} already exists")

    model, history = train(config)
    save_model(config, model, history)
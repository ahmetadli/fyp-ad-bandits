import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def make_inputs(actions, rewards, k):
    one_hot_actions = np.eye(k)[actions]    # one hot encodes the actions
    rewards_col = rewards[..., None]
    steps = np.concatenate([one_hot_actions, rewards_col], axis=-1)
    num_tasks = rewards.shape[0]
    start_step = np.zeros((num_tasks, 1, k + 1))
    inputs = np.concatenate([start_step, steps[:,:-1]], axis=1)
    return inputs, actions

class ADModel(nn.Module):
    def __init__(self, k, max_len, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        self.embed = nn.Linear(k + 1, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layers, num_layers=n_layers)
        self.head = nn.Linear(d_model, k)

    def forward(self, x):
        length = x.shape[1]
        positions = torch.arange(length, device=x.device)
        h = self.embed(x) + self.pos_embed(positions)
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=x.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.head(h)

class ADAgent:
    def __init__(self, k, rng, model):
        self.k = k
        self.rng = rng
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device
        self.history = [np.zeros(k + 1)]

    def update(self, action, reward):
        step = np.zeros(self.k + 1)
        step[action] = 1.0
        step[self.k] = reward
        self.history.append(step)

    def select_action(self):
        x = torch.tensor(np.array(self.history), dtype=torch.float32 ,device=self.device)
        x = x.unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)
        last_action = logits[0, -1]
        probs = torch.softmax(last_action, dim=0).cpu().numpy().astype(np.float64)
        probs = probs / probs.sum()
        return self.rng.choice(self.k, p=probs)
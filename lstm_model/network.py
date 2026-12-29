"""The trained LSTM in plain NumPy, so that predictions do not need PyTorch.

PyTorch trains the networks (model.py, train.py). Afterwards a network is only a set of
numbers, and using it takes a few lines of maths. The answers are the same as PyTorch's.
"""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from lstm_model.preprocessing import scale

BLOCK = 2048          # windows calculated at the same time


def save_networks(state_dicts: list[dict], path: Path) -> None:
    """Write PyTorch's trained numbers as a NumPy file. Called by train.py."""
    np.savez(path, **{f"network{i}.{name}": values.cpu().numpy()
                      for i, state in enumerate(state_dicts) for name, values in state.items()})


def load_networks(path: Path) -> list[dict]:
    """One dictionary of arrays for each network."""
    networks = {}
    with np.load(path, allow_pickle=False) as file:
        for key in file.files:
            network, name = key.split(".", 1)
            networks.setdefault(network, {})[name] = file[key]
    if any("lstm.weight_ih_l1" in n for n in networks.values()):
        raise ValueError("network.py can only use networks with one LSTM layer.")
    return list(networks.values())


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(np.clip(-x, -60, 60)))      # the limits only avoid numbers that are too large


def run_network(weights: dict, x: np.ndarray) -> np.ndarray:
    """Read the windows one second at a time.

    Input   (window, 2, batch)   scaled temperature channels
    Output  (2, batch)           chance of ignition within 180 s and within 60 s
    """
    from_input, from_output = weights["lstm.weight_ih_l0"], weights["lstm.weight_hh_l0"]
    bias = (weights["lstm.bias_ih_l0"] + weights["lstm.bias_hh_l0"])[:, None]
    memory = output = np.zeros((from_output.shape[1], x.shape[2]), dtype=np.float32)
    for reading in x:
        store, keep, new, show = np.split(from_input @ reading + from_output @ output + bias, 4)
        memory = sigmoid(keep) * memory + sigmoid(store) * np.tanh(new)      # forget a part, then add a part
        output = sigmoid(show) * np.tanh(memory)                             # the part that is passed on
    return sigmoid(weights["output.weight"] @ output + weights["output.bias"][:, None])


def predict_windows(networks: list[dict], windows: np.ndarray, scaler: dict) -> np.ndarray:
    """Average probability from all networks, one row per window: [within 180 s, within 60 s]."""
    parts = []
    with threadpool_limits(1, user_api="blas"):        # for steps this small, more threads are slower
        for start in range(0, len(windows), BLOCK):
            x = np.ascontiguousarray(scale(windows[start:start + BLOCK], scaler).transpose(1, 2, 0))
            parts.append(np.mean([run_network(n, x) for n in networks], axis=0).T)
    return np.concatenate(parts).astype(float)

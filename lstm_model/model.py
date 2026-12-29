"""The LSTM network, and how several of them are averaged."""
import numpy as np
import torch
from torch import nn

from lstm_model import network
from lstm_model.preprocessing import scale


class ThermalLSTM(nn.Module):
    """Reads a window one second at a time, then gives two answers.

    Input   (batch, window, 2)   scaled temperature channels
    Output  (batch, 2)           scores for ignition within 180 s and within 60 s
    """

    def __init__(self, hidden: int, layers: int, dropout: float):
        super().__init__()
        # nn.LSTM applies its own dropout only between layers, so it needs two or more.
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps, _ = self.lstm(x)
        summary = steps[:, -1]                  # the LSTM's memory after the latest reading
        return self.output(self.dropout(summary))


def predict_windows(models: list[ThermalLSTM], windows: np.ndarray, scaler: dict) -> np.ndarray:
    """Average probability from all networks, one row per window: [within 180 s, within 60 s]."""
    if isinstance(models[0], dict):             # the saved networks, from predict.load_model()
        return network.predict_windows(models, windows, scaler)
    device = next(models[0].parameters()).device
    parts = []
    with torch.no_grad():
        for start in range(0, len(windows), 4096):
            x = torch.from_numpy(scale(windows[start:start + 4096], scaler)).to(device)
            parts.append(torch.stack([torch.sigmoid(m.eval()(x)) for m in models]).mean(dim=0).cpu().numpy())
    return np.concatenate(parts).astype(float)

"""Four PyTorch deep-learning baselines: ANN, 1D-CNN, LSTM and GRU."""
import torch
from torch import nn

class ANN(nn.Module):
    def __init__(self, input_shape):
        super().__init__(); seq, feat = input_shape
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(seq * feat, 96), nn.ReLU(), nn.Dropout(0.20),
                                 nn.Linear(96, 48), nn.ReLU(), nn.Dropout(0.10), nn.Linear(48, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class CNN(nn.Module):
    def __init__(self, input_shape):
        super().__init__(); _, feat = input_shape
        self.features = nn.Sequential(nn.Conv1d(feat, 48, 3, padding=1), nn.BatchNorm1d(48), nn.ReLU(),
                                      nn.MaxPool1d(2), nn.Conv1d(48, 32, 3, padding=1), nn.ReLU(),
                                      nn.AdaptiveMaxPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32, 24), nn.ReLU(), nn.Dropout(0.15), nn.Linear(24, 1))
    def forward(self, x): return self.head(self.features(x.transpose(1, 2))).squeeze(-1)

class LSTM(nn.Module):
    def __init__(self, input_shape):
        super().__init__(); _, feat = input_shape
        self.rnn = nn.LSTM(feat, 48, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.20), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)

class GRU(nn.Module):
    def __init__(self, input_shape):
        super().__init__(); _, feat = input_shape
        self.rnn = nn.GRU(feat, 48, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.20), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)

BUILDERS = {"ANN": ANN, "CNN": CNN, "LSTM": LSTM, "GRU": GRU}

def build_model(name, input_shape):
    if name not in BUILDERS: raise KeyError(f"Unknown model: {name}")
    return BUILDERS[name](input_shape)

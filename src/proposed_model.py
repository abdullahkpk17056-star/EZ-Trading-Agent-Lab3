"""Custom EZ-Hybrid Attention Network for 30x9 OHLCV feature sequences."""
import torch
from torch import nn

class MultiScaleBlock(nn.Module):
    def __init__(self, in_features=9, channels=24, enabled=True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.branch3 = nn.Sequential(nn.Conv1d(in_features, channels, 3, padding=1), nn.BatchNorm1d(channels), nn.GELU())
            self.branch5d2 = nn.Sequential(nn.Conv1d(in_features, channels, 5, padding=4, dilation=2), nn.BatchNorm1d(channels), nn.GELU())
            self.fuse = nn.Conv1d(channels * 2, channels * 2, 1)
        else:
            self.single = nn.Sequential(nn.Conv1d(in_features, channels * 2, 3, padding=1), nn.BatchNorm1d(channels * 2), nn.GELU())
        self.skip = nn.Conv1d(in_features, channels * 2, 1)
        self.norm = nn.BatchNorm1d(channels * 2)
        self.act = nn.GELU()

    def forward(self, x):
        if self.enabled:
            y = self.fuse(torch.cat([self.branch3(x), self.branch5d2(x)], dim=1))
        else:
            y = self.single(x)
        return self.act(self.norm(y + self.skip(x)))

class EZHybridAttention(nn.Module):
    """Input (B,30,9); parallel multi-scale CNN -> residual fusion -> BiGRU -> temporal attention."""
    def __init__(self, input_features=9, cnn_channels=24, gru_hidden=24,
                 use_attention=True, use_multiscale=True):
        super().__init__()
        self.use_attention = use_attention
        self.cnn = MultiScaleBlock(input_features, cnn_channels, use_multiscale)
        self.bigru = nn.GRU(cnn_channels * 2, gru_hidden, batch_first=True,
                            bidirectional=True, dropout=0.0)
        self.attention = (nn.Sequential(nn.Linear(gru_hidden * 2, 32), nn.Tanh(), nn.Linear(32, 1))
                          if use_attention else None)
        self.head = nn.Sequential(nn.Linear(gru_hidden * 4, 64), nn.GELU(),
                                  nn.Dropout(0.25), nn.Linear(64, 24), nn.GELU(),
                                  nn.Dropout(0.10), nn.Linear(24, 1))

    def forward(self, x, return_attention=False):
        # x: (B,T,F)
        z = self.cnn(x.transpose(1, 2)).transpose(1, 2)  # (B,T,48)
        seq, _ = self.bigru(z)                         # (B,T,48)
        if self.use_attention:
            weights = torch.softmax(self.attention(seq).squeeze(-1), dim=1)
            context = torch.sum(seq * weights.unsqueeze(-1), dim=1)
        else:
            weights = torch.full(seq.shape[:2], 1.0 / seq.shape[1], device=seq.device, dtype=seq.dtype)
            context = seq.mean(dim=1)
        last = seq[:, -1, :]
        logits = self.head(torch.cat([context, last], dim=1)).squeeze(-1)
        if return_attention:
            return logits, weights
        return logits

def build_proposed(input_features=9, variant="full"):
    return EZHybridAttention(
        input_features=input_features,
        use_attention=(variant != "no_attention"),
        use_multiscale=(variant != "no_multiscale")
    )

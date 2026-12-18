"""small 1D CNN over sequences of feature vectors (NOT raw emg).

input: (batch, n_feat, seq_len) where each time step is one 200ms window's
feature vector (4 per channel). 200ms of raw emg is too little for a small net
to learn its own filters from scratch, the hand-made features are a much
better starting point.
"""
import numpy as np
import torch
from torch import nn


class FeatCNN(nn.Module):
    def __init__(self, n_feat, n_cls, width=32, dropout=0.2):
        super().__init__()
        self.c1 = nn.Conv1d(n_feat, width, 3, padding=1)
        self.c2 = nn.Conv1d(width, width, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(width, n_cls)

    def forward(self, x):
        x = torch.relu(self.c1(x))
        x = torch.relu(self.c2(x))
        x = x.mean(dim=2)        # global average over time
        return self.fc(self.drop(x))


def seq_index(end_idx, gseg, L):
    """rows of window indices for sequences ending at end_idx.
    refuses (raises) if any sequence would run across a segment, which would mean
    across a repetition / recording / person"""
    end_idx = np.asarray(end_idx)
    I = end_idx[:, None] - np.arange(L - 1, -1, -1)[None, :]
    if I.min() < 0 or np.any(gseg[I] != gseg[end_idx][:, None]):
        raise ValueError("sequence crosses a segment boundary")
    return I


def fit_predict(Xs, y_idx, gseg, tr, va, te, n_cls, p, seed, log=None, max_per_epoch=60000):
    """Xs: all windows, already scaled with a scaler fitted on train windows.
    tr/va/te: index arrays of sequence END windows. returns test predictions (class idx)"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    L = p["seq_len"]
    Xt = torch.from_numpy(Xs.astype(np.float32))
    yt = torch.from_numpy(y_idx.astype(np.int64))
    Itr, Iva, Ite = (torch.from_numpy(seq_index(a, gseg, L)) for a in (tr, va, te))

    def batch(I):   # (B, L) -> (B, F, L)
        return Xt[I].permute(0, 2, 1)

    model = FeatCNN(Xs.shape[1], n_cls, p["width"], p["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    lossf = nn.CrossEntropyLoss()
    best, best_state, bad = -1.0, None, 0

    for ep in range(p["epochs"]):
        model.train()
        order = rng.permutation(len(Itr))[:max_per_epoch]
        tot = 0.0
        for k in range(0, len(order), p["batch"]):
            b = Itr[order[k:k + p["batch"]]]
            opt.zero_grad()
            loss = lossf(model(batch(b)), yt[b[:, -1]])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        vacc = (predict(model, batch, Iva) == yt[Iva[:, -1]].numpy()).mean()
        if log:
            log(f"    ep {ep:2d} loss {tot / len(order):.3f} val {vacc:.3f}")
        if vacc > best + 1e-4:
            best, bad = vacc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    model.load_state_dict(best_state)
    return predict(model, batch, Ite), model


@torch.no_grad()
def predict(model, batch, I, bs=4096):
    model.eval()
    out = []
    for k in range(0, len(I), bs):
        out.append(model(batch(I[k:k + bs])).argmax(1).numpy())
    return np.concatenate(out) if out else np.zeros(0, int)


def predict_idx(model, Xs, gseg, ends, L):
    # reuse a trained model on another test set (across-day: one training
    # recording, nine test recordings)
    Xt = torch.from_numpy(Xs.astype(np.float32))
    I = torch.from_numpy(seq_index(ends, gseg, L))
    return predict(model, lambda b: Xt[b].permute(0, 2, 1), I)

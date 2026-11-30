"""The model: the classifier that gets deployed and that D3M watches.

What a normal classifier does: for each dot it gives one score per class
(these scores are called "logits").  The class with the higher score wins.

Here the last layer is Bayesian (VBLL = Variational Bayesian
Last Layer).  Instead of ONE score per class, it gives a range for each score:
  * a mean:     the best guess of the score;
  * a variance: how unsure the model is about that score.
Far from the line the two class scores are clearly apart, so the model is
sure.  Near the line they are close together, so the model is unsure.

  * The deployed model uses only the mean (higher mean score wins).
  * D3M uses the mean AND the variance (see logit_dist).

The network has two parts:
  1. Feature extractor: a small neural network that turns each dot (2 numbers)
     into 32 numbers that describe it ("features").
  2. Head: the VBLL layer that turns those 32 numbers into the two scores,
     each with a mean and a variance.

Technical details (copied from the official D3M code, https://github.com/teivng/d3m/blob/main/d3m/models/mlp_model.py):
  * feature extractor: Linear -> ELU, then 3 residual blocks
    x <- ELU(Linear(x) + x), dropout 0.2 after every activation;
  * head: vbll.DiscClassification with a DIAGONAL Gaussian over the last-layer
    weights, regularization weight = reg_factor / n_train (reg_factor = 100);
  * training: AdamW, lr 1e-3, weight decay 1e-4, batch 64, 50 epochs.
  * The variance has two parts: uncertainty about the weights, plus a learned
    noise term that is the same for every dot.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import vbll


class VBLLNet(nn.Module):
    """The classifier: feature extractor (inp, mid) + VBLL head."""

    def __init__(self, n_train, in_dim=2, hidden=32, n_mid=3, n_classes=2,
                 dropout=0.2, reg_factor=100.0, prior_scale=1.0, wishart_scale=1.0):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden) # take the 2 numbers of a dot and turn them into 32 new numbers. 
                                             # Each new number is a weighted mix of x1 and x2 example: new_number_1 = 0.5·x1 − 1.2·x2 + 0.1
        self.mid = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_mid)]) # 
        self.drop = nn.Dropout(dropout)
        self.head = vbll.DiscClassification( # the special last layer. Take the 32 numbers and produce 2 scores, each with a mean and a variance.
            hidden, n_classes, reg_factor / n_train, parameterization="diagonal",
            prior_scale=prior_scale, wishart_scale=wishart_scale)

    def features(self, x):
        """Turn each dot (2 numbers) into 32 numbers that describe it."""
        h = self.drop(F.elu(self.inp(x)))   #ELU: like ReLU, but softer for negative numbers. In words: keep positive numbers; squash negative numbers smoothly toward −1.
        for layer in self.mid:
            h = self.drop(F.elu(layer(h) + h))   # residual (skip) connection
        return h

    def forward(self, x):
        """Used during training only."""
        return self.head(self.features(x))      # VBLLReturn (has train_loss_fn)

    @torch.no_grad()
    def logit_dist(self, X):
        """For each dot: its two class scores (logits) as a mean (best guess)
        and a variance (how unsure the model is about that score).
        This is the ONLY thing D3M needs from the model.
        Returns (mean, variance), each of shape [number of dots, 2]."""
        self.eval()
        x = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        d = self.head.logit_predictive(self.features(x))
        return d.mean.clone(), d.covariance_diagonal.clone()

    @torch.no_grad()
    def predict_proba(self, X):
        """The deployed model's probability for each class: the mean scores turned
        into probabilities that add up to 1 (softmax)."""
        mu, _ = self.logit_dist(X)
        return torch.softmax(mu, -1).numpy()

    def predict(self, X):
        """The deployed model's guess for each dot: the class with the higher mean
        score.  D3M calls this guess the "pseudo-label"."""
        return self.predict_proba(X).argmax(1)


def train_vbll(X, y, seed, epochs=50, batch_size=64, lr=1e-3, wd=1e-4, **model_kw):
    """Train the model on the labelled training dots (50 passes over the data).
    Returns (model, seconds it took)."""
    torch.manual_seed(seed)
    model = VBLLNet(n_train=len(X), **model_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            loss = model(Xt[idx]).train_loss_fn(yt[idx])   # negative ELBO
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model, time.perf_counter() - t0

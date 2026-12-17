"""
Lightweight 1D-CNN forecasting model, implemented directly in NumPy (forward pass
+ manual backpropagation) to keep the reference implementation fully transparent
and dependency-free, mirroring the architecture described in Section 3.6.1:

    Conv1D(1 -> 8, k=3, pad=1) + ReLU
    Conv1D(8 -> 4, k=3, pad=1) + ReLU
    Flatten
    Dense(T*4 -> 16) + ReLU
    Dense(16 -> 1)                      # forecast of GHI_{t+1}

Input: sliding window X_t = [GHI_{t-T+1}, ..., GHI_t]  (T = 16 steps, univariate)
"""
import numpy as np

T_WINDOW = 16


def conv1d_forward(x, W, b):
    """x: (N,T,Cin), W: (K,Cin,Cout), b: (Cout,) -> out: (N,T,Cout). 'same' padding."""
    N, T, Cin = x.shape
    K, _, Cout = W.shape
    pad = (K - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    out = np.zeros((N, T, Cout))
    for k in range(K):
        out += xp[:, k:k + T, :] @ W[k]
    out += b
    return out, xp


def conv1d_backward(dout, xp, W, T):
    """Returns dW (K,Cin,Cout), db (Cout,), dx (N,T,Cin)."""
    K, Cin, Cout = W.shape
    N = dout.shape[0]
    dW = np.zeros_like(W)
    db = dout.sum(axis=(0, 1))
    dxp = np.zeros_like(xp)
    for k in range(K):
        seg = xp[:, k:k + T, :]                       # (N,T,Cin)
        dW[k] = np.einsum("ntc,nto->co", seg, dout)    # (Cin,Cout)
        dxp[:, k:k + T, :] += dout @ W[k].T
    pad = (K - 1) // 2
    dx = dxp[:, pad:pad + T, :] if pad > 0 else dxp
    return dW, db, dx


def relu(x):
    return np.maximum(x, 0.0)


class TinyCNNForecaster:
    """Matches the architecture described in Section 3.6.1 of the dissertation."""

    def __init__(self, T=T_WINDOW, seed=0):
        rng = np.random.default_rng(seed)
        self.T = T
        # He-style small initialization for stable training on normalized inputs
        self.W1 = rng.normal(0, np.sqrt(2 / (3 * 1)), size=(3, 1, 8))
        self.b1 = np.zeros(8)
        self.W2 = rng.normal(0, np.sqrt(2 / (3 * 8)), size=(3, 8, 4))
        self.b2 = np.zeros(4)
        flat = T * 4
        self.W3 = rng.normal(0, np.sqrt(2 / flat), size=(flat, 16))
        self.b3 = np.zeros(16)
        self.W4 = rng.normal(0, np.sqrt(2 / 16), size=(16, 1))
        self.b4 = np.zeros(1)

    def param_count(self):
        return (self.W1.size + self.b1.size + self.W2.size + self.b2.size +
                self.W3.size + self.b3.size + self.W4.size + self.b4.size)

    def forward(self, x, cache=False):
        """x: (N, T, 1) -> y: (N, 1)"""
        N = x.shape[0]
        z1, xp1 = conv1d_forward(x, self.W1, self.b1)
        a1 = relu(z1)
        z2, xp2 = conv1d_forward(a1, self.W2, self.b2)
        a2 = relu(z2)
        flat = a2.reshape(N, -1)
        z3 = flat @ self.W3 + self.b3
        a3 = relu(z3)
        z4 = a3 @ self.W4 + self.b4
        if cache:
            return z4, dict(x=x, z1=z1, a1=a1, xp1=xp1, z2=z2, a2=a2, xp2=xp2,
                             flat=flat, z3=z3, a3=a3)
        return z4

    def backward(self, dz4, c):
        N = dz4.shape[0]
        dW4 = c["a3"].T @ dz4
        db4 = dz4.sum(axis=0)
        da3 = dz4 @ self.W4.T
        dz3 = da3 * (c["z3"] > 0)
        dW3 = c["flat"].T @ dz3
        db3 = dz3.sum(axis=0)
        dflat = dz3 @ self.W3.T
        da2 = dflat.reshape(c["a2"].shape)
        dz2 = da2 * (c["z2"] > 0)
        dW2, db2, da1 = conv1d_backward(dz2, c["xp2"], self.W2, self.T)
        dz1 = da1 * (c["z1"] > 0)
        dW1, db1, _ = conv1d_backward(dz1, c["xp1"], self.W1, self.T)
        return dict(W1=dW1 / N, b1=db1 / N, W2=dW2 / N, b2=db2 / N,
                    W3=dW3 / N, b3=db3 / N, W4=dW4 / N, b4=db4 / N)

    def params(self):
        return dict(W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                    W3=self.W3, b3=self.b3, W4=self.W4, b4=self.b4)

    def set_params(self, p):
        self.W1, self.b1 = p["W1"], p["b1"]
        self.W2, self.b2 = p["W2"], p["b2"]
        self.W3, self.b3 = p["W3"], p["b3"]
        self.W4, self.b4 = p["W4"], p["b4"]


class AdamOptimizer:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (grads[k] ** 2)
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] = params[k] - self.lr * mhat / (np.sqrt(vhat) + self.eps)
        return params


def make_windows(series, T):
    N = len(series) - T
    X = np.zeros((N, T, 1))
    y = np.zeros((N, 1))
    for i in range(N):
        X[i, :, 0] = series[i:i + T]
        y[i, 0] = series[i + T]
    return X, y


def train(model, Xtr, ytr, Xval, yval, epochs=60, batch_size=128, lr=0.01, verbose=True):
    opt = AdamOptimizer(model.params(), lr=lr)
    n = Xtr.shape[0]
    history = []
    for ep in range(epochs):
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            xb, yb = Xtr[b], ytr[b]
            yhat, cache = model.forward(xb, cache=True)
            dz4 = 2 * (yhat - yb) / yb.shape[0]
            grads = model.backward(dz4, cache)
            new_params = opt.step(model.params(), grads)
            model.set_params(new_params)
        train_rmse = float(np.sqrt(np.mean((model.forward(Xtr) - ytr) ** 2)))
        val_rmse = float(np.sqrt(np.mean((model.forward(Xval) - yval) ** 2)))
        history.append((ep, train_rmse, val_rmse))
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"epoch {ep:3d}  train_rmse={train_rmse:7.3f}  val_rmse={val_rmse:7.3f}")
    return history

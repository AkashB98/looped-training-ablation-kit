"""Small NumPy model with a SHARED middle block, manual backprop.

Architecture:
    x (one-hot chain encoding)
      -> input projection  h0 = tanh(x @ Win + bin)
      -> middle: the shared block applied K times (looped), OR
                 K distinct blocks applied once each (deeper model)
         block(h) = h + gate * ( tanh(h @ W1 + b1) @ W2 + b2 )
      -> head  logits = h @ Wout + bout   (MOD classes)

The shared block is the same parameter set at every loop iteration;
gradients for it accumulate over all iterations (unrolled backprop).
The gate is a per-dimension scale between passes, initialised to 1.

All gradients are hand-written; tests verify them against central
finite differences in float64, including through 3 loop iterations.
"""
import numpy as np


class Block:
    def __init__(self, d, rng, dtype=np.float64):
        s = 1.0 / np.sqrt(d)
        self.W1 = rng.normal(0, s, (d, d)).astype(dtype)
        self.b1 = np.zeros(d, dtype=dtype)
        self.W2 = rng.normal(0, s, (d, d)).astype(dtype)
        self.b2 = np.zeros(d, dtype=dtype)
        self.gate = np.ones(d, dtype=dtype)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.gate]


class Model:
    """loops = number of block applications.

    If distinct_blocks is False, one shared Block is applied `loops` times.
    If True, `loops` distinct Blocks are each applied once (deeper model,
    approximately equal FLOPs per forward pass, more parameters).
    """

    def __init__(self, d_in, d_model=32, n_classes=13, loops=1,
                 distinct_blocks=False, seed=42, dtype=np.float64):
        self.d_in, self.d_model, self.n_classes = d_in, d_model, n_classes
        self.loops, self.distinct_blocks = loops, distinct_blocks
        rng = np.random.default_rng(seed)
        self.Win = rng.normal(0, 1.0 / np.sqrt(d_in), (d_in, d_model)).astype(dtype)
        self.bin = np.zeros(d_model, dtype=dtype)
        n_blocks = loops if distinct_blocks else 1
        self.blocks = [Block(d_model, rng, dtype) for _ in range(n_blocks)]
        self.Wout = rng.normal(0, 1.0 / np.sqrt(d_model), (d_model, n_classes)).astype(dtype)
        self.bout = np.zeros(n_classes, dtype=dtype)

    # -- parameter bookkeeping -------------------------------------------
    def param_groups(self):
        """Named groups: 'input', 'blocks', 'head'."""
        groups = {"input": [self.Win, self.bin],
                  "blocks": [p for b in self.blocks for p in b.params()],
                  "head": [self.Wout, self.bout]}
        return groups

    def params(self):
        g = self.param_groups()
        return g["input"] + g["blocks"] + g["head"]

    def param_count(self):
        return int(sum(p.size for p in self.params()))

    def trainable_param_count(self, trainable_groups):
        g = self.param_groups()
        return int(sum(p.size for name in trainable_groups for p in g[name]))

    def clone(self):
        m = Model.__new__(Model)
        m.d_in, m.d_model, m.n_classes = self.d_in, self.d_model, self.n_classes
        m.loops, m.distinct_blocks = self.loops, self.distinct_blocks
        m.Win, m.bin = self.Win.copy(), self.bin.copy()
        m.blocks = []
        for b in self.blocks:
            nb = Block.__new__(Block)
            nb.W1, nb.b1, nb.W2, nb.b2, nb.gate = (b.W1.copy(), b.b1.copy(),
                                                  b.W2.copy(), b.b2.copy(), b.gate.copy())
            m.blocks.append(nb)
        m.Wout, m.bout = self.Wout.copy(), self.bout.copy()
        return m

    def with_loops(self, loops):
        """Copy of this model evaluated with a different loop count.

        Only valid for the shared-block model: the same block is reused.
        """
        m = self.clone()
        m.loops = loops
        return m

    # -- forward / backward ----------------------------------------------
    def _block_forward(self, block, h):
        z = h @ block.W1 + block.b1
        u = np.tanh(z)
        v = u @ block.W2 + block.b2
        out = h + block.gate * v
        return out, (h, u, v)

    def forward(self, X):
        z0 = X @ self.Win + self.bin
        h = np.tanh(z0)
        caches = []
        for i in range(self.loops):
            block = self.blocks[i] if self.distinct_blocks else self.blocks[0]
            h, cache = self._block_forward(block, h)
            caches.append(cache)
        logits = h @ self.Wout + self.bout
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        probs = e / e.sum(axis=1, keepdims=True)
        return probs, (X, z0, caches, h, probs)

    def loss(self, X, y):
        probs, _ = self.forward(X)
        n = len(y)
        return float(-np.log(np.maximum(probs[np.arange(n), y], 1e-12)).mean())

    def loss_and_grads(self, X, y):
        probs, (Xc, z0, caches, h_final, _) = self.forward(X)
        n = len(y)
        loss = float(-np.log(np.maximum(probs[np.arange(n), y], 1e-12)).mean())

        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        dWout = h_final.T @ dlogits
        dbout = dlogits.sum(axis=0)
        dh = dlogits @ self.Wout.T

        # grad accumulators per block
        block_grads = [[np.zeros_like(p) for p in b.params()] for b in self.blocks]
        for i in reversed(range(self.loops)):
            bi = i if self.distinct_blocks else 0
            block = self.blocks[bi]
            h_in, u, v = caches[i]
            # out = h_in + gate * v ; dh is dL/d(out)
            dgate = (dh * v).sum(axis=0)
            dv = dh * block.gate
            dz = (dv @ block.W2.T) * (1.0 - u ** 2)  # tanh'(z)
            dW1 = h_in.T @ dz
            db1 = dz.sum(axis=0)
            dW2 = u.T @ dv
            db2 = dv.sum(axis=0)
            dh = dh + dz @ block.W1.T  # residual path + block path
            g = block_grads[bi]
            g[0] += dW1; g[1] += db1; g[2] += dW2; g[3] += db2; g[4] += dgate

        dz0 = dh * (1.0 - np.tanh(z0) ** 2)
        dWin = Xc.T @ dz0
        dbin = dz0.sum(axis=0)
        grads = [dWin, dbin] + [g for bg in block_grads for g in bg] + [dWout, dbout]
        return loss, grads

    def accuracy(self, X, y):
        probs, _ = self.forward(X)
        return float((probs.argmax(axis=1) == y).mean())

    # -- accounting --------------------------------------------------------
    def flops_proxy(self):
        """Multiply-accumulate based FLOPs proxy for ONE forward example.

        Counts 2 FLOPs per multiply-accumulate for each matmul.
        Reported separately from the sequential-step (loop) budget.
        """
        macs_in = self.d_in * self.d_model
        macs_block = 2 * self.d_model * self.d_model
        macs_head = self.d_model * self.n_classes
        return int(2 * (macs_in + self.loops * macs_block + macs_head))

    def sequential_steps(self):
        """Sequential block applications ('thinking-token budget' analogue):
        how many block passes a prediction goes through, in order."""
        return int(self.loops)


class Adam:
    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads, trainable_mask):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if not trainable_mask[i]:
                continue
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g ** 2
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def train_model(model, X, y, epochs=120, lr=0.01, seed=0,
                trainable_groups=("input", "blocks", "head"), batch_size=256):
    """Mini-batch Adam. Only params in trainable_groups move. Deterministic."""
    groups = model.param_groups()
    # build mask aligned with model.params() ordering
    order = []
    for name in ("input", "blocks", "head"):
        order += [name] * len(groups[name])
    mask = [name in trainable_groups for name in order]
    opt = Adam(model.params(), lr=lr)
    rng = np.random.default_rng(seed + 777)
    n = len(y)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            _, grads = model.loss_and_grads(X[idx], y[idx])
            opt.step(grads, mask)
    return model

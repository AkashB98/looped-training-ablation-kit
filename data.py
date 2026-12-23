"""Multi-step synthetic modular-arithmetic sequence task.

An example is a chain: start value a0, then L steps, each step is
(op, operand) with op in {add, mul}. The label is the value after
applying every step modulo MOD:

    x <- (x + b) mod MOD   if op == add
    x <- (x * b) mod MOD   if op == mul

This is a multi-step synthetic task (a computation chain), generated
entirely from a seeded RNG. No real data, no personal data.

Encoding (fixed, no learned embeddings, to keep backprop simple):
one-hot(start) ++ for each step [one-hot(op, 2), one-hot(operand, MOD)]
Input dim = MOD + L * (2 + MOD).
"""
import numpy as np

MOD = 13
ADD, MUL = 0, 1
PRETRAIN_STEPS = 2
TARGET_STEPS = 4


def apply_chain(start, ops, operands, mod=MOD):
    x = int(start) % mod
    for op, b in zip(ops, operands):
        if int(op) == ADD:
            x = (x + int(b)) % mod
        else:
            x = (x * int(b)) % mod
    return x


def generate(n, steps, seed, mod=MOD):
    """Return (X float64 one-hot, y int labels, raw dict). Deterministic."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, mod, size=n)
    ops = rng.integers(0, 2, size=(n, steps))
    operands = rng.integers(0, mod, size=(n, steps))
    y = np.array([apply_chain(starts[i], ops[i], operands[i], mod)
                  for i in range(n)], dtype=np.int64)
    dim = mod + steps * (2 + mod)
    X = np.zeros((n, dim), dtype=np.float64)
    X[np.arange(n), starts] = 1.0
    off = mod
    for t in range(steps):
        X[np.arange(n), off + ops[:, t]] = 1.0
        off += 2
        X[np.arange(n), off + operands[:, t]] = 1.0
        off += mod
    raw = {"starts": starts, "ops": ops, "operands": operands}
    return X, y, raw


def input_dim(steps, mod=MOD):
    return mod + steps * (2 + mod)


def chance_accuracy(mod=MOD):
    return 1.0 / mod

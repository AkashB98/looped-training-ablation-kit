"""Five-arm looped-training ablation.

Two training stages, mirroring pretrain -> post-train at toy scale:
  stage A ("pretraining"):    chains of PRETRAIN_STEPS (2) steps
  stage B ("post-training"):  chains of TARGET_STEPS (4) steps (the target)

Stage A uses the 2-step encoding and stage B the 4-step encoding, so the
input projection differs between stages. To keep one model across both
stages, all training uses the TARGET_STEPS encoding, with the last
(TARGET_STEPS - PRETRAIN_STEPS) steps set to identity steps during
stage A: op=add, operand=0 (adding 0 never changes the value). The
chain semantics are identical; only the effective chain length differs.

Arms (all evaluated on held-out 4-step chains):
  1 base_single_pass            stage A only, 1 loop
  2 single_pass_post_trained    stage A + stage B (all params), 1 loop
  3 looped_no_extra_training    stage A only, evaluated at 3 loops
  4 looped_post_trained         stage A, then stage B at 3 loops training
                                ONLY the shared block + gate (input/head frozen)
  5 deeper_single_pass          3 DISTINCT blocks (approx. equal FLOPs to
                                the 3-loop arm), stage A + stage B (all params)

Thinking-token budget (sequential block applications) and compute
(FLOPs proxy) are reported SEPARATELY for every arm. Looping is never
described as "matched compute": arm 5 is the approx.-equal-FLOPs control.
"""
import numpy as np

import data
import model as model_mod

SEEDS = [11, 22, 33, 44, 55]
D_MODEL = 32
LOOPS = 3
PRE_EPOCHS = 100
POST_EPOCHS = 100
LR = 0.01
N_PRE, N_POST, N_TEST = 800, 800, 400


def _stage_data(n, effective_steps, seed):
    """TARGET_STEPS encoding; steps beyond effective_steps are identity."""
    X, y, raw = data.generate(n, data.TARGET_STEPS, seed)
    if effective_steps < data.TARGET_STEPS:
        # overwrite trailing steps with add-0 identity steps and recompute
        # (add-0 is identity, so labels are unchanged by construction;
        #  verify against a fresh reference computation)
        mod = data.MOD
        off = mod + effective_steps * (2 + mod)
        X[:, off:] = 0.0
        for t in range(effective_steps, data.TARGET_STEPS):
            o = mod + t * (2 + mod)
            X[:, o + data.ADD] = 1.0        # op = add
            X[:, o + 2 + 0] = 1.0           # operand = 0
        # label = result of the effective prefix chain (identity steps
        # after it cannot change the value)
        y = np.array([
            data.apply_chain(raw["starts"][i],
                             list(raw["ops"][i][:effective_steps]),
                             list(raw["operands"][i][:effective_steps]))
            for i in range(n)], dtype=np.int64)
    return X, y


def run_one_seed(seed):
    d_in = data.input_dim(data.TARGET_STEPS)
    Xpre, ypre = _stage_data(N_PRE, data.PRETRAIN_STEPS, seed * 100 + 1)
    Xpost, ypost = _stage_data(N_POST, data.TARGET_STEPS, seed * 100 + 2)
    Xtest, ytest = _stage_data(N_TEST, data.TARGET_STEPS, seed * 100 + 3)

    # shared pretraining for arms 1-4
    base = model_mod.Model(d_in, D_MODEL, data.MOD, loops=1, seed=seed)
    model_mod.train_model(base, Xpre, ypre, epochs=PRE_EPOCHS, lr=LR, seed=seed)

    arms = {}
    arms["base_single_pass"] = (base, 1)

    sp = base.clone()
    model_mod.train_model(sp, Xpost, ypost, epochs=POST_EPOCHS, lr=LR, seed=seed)
    arms["single_pass_post_trained"] = (sp, 1)

    arms["looped_no_extra_training"] = (base, LOOPS)

    lp = base.with_loops(LOOPS)
    model_mod.train_model(lp, Xpost, ypost, epochs=POST_EPOCHS, lr=LR, seed=seed,
                          trainable_groups=("blocks",))
    arms["looped_post_trained"] = (lp, LOOPS)

    deep = model_mod.Model(d_in, D_MODEL, data.MOD, loops=LOOPS,
                           distinct_blocks=True, seed=seed)
    model_mod.train_model(deep, Xpre, ypre, epochs=PRE_EPOCHS, lr=LR, seed=seed)
    model_mod.train_model(deep, Xpost, ypost, epochs=POST_EPOCHS, lr=LR, seed=seed)
    arms["deeper_single_pass"] = (deep, LOOPS)

    out = {}
    for name, (m, loops) in arms.items():
        ev = m if m.loops == loops else m.with_loops(loops)
        out[name] = {
            "accuracy": round(float(ev.accuracy(Xtest, ytest)), 4),
            "sequential_steps": int(ev.sequential_steps()),
            "flops_proxy_per_example": int(ev.flops_proxy()),
            "param_count": int(ev.param_count()),
        }
    return out


def run_experiment(seeds=SEEDS):
    per_seed = {s: run_one_seed(s) for s in seeds}
    arm_names = list(next(iter(per_seed.values())).keys())
    arms = {}
    for name in arm_names:
        accs = [per_seed[s][name]["accuracy"] for s in seeds]
        ref = per_seed[seeds[0]][name]
        arms[name] = {
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "std_accuracy": round(float(np.std(accs)), 4),
            "per_seed_accuracy": [round(float(a), 4) for a in accs],
            "sequential_steps": ref["sequential_steps"],
            "flops_proxy_per_example": ref["flops_proxy_per_example"],
            "param_count": ref["param_count"],
        }
    looped = arms["looped_post_trained"]
    deeper = arms["deeper_single_pass"]
    return {
        "task": "multi-step synthetic modular-arithmetic sequence task",
        "mod": data.MOD,
        "pretrain_steps": data.PRETRAIN_STEPS,
        "target_steps": data.TARGET_STEPS,
        "chance_accuracy": round(data.chance_accuracy(), 4),
        "seeds": list(seeds),
        "n_seeds": len(seeds),
        "arms": arms,
        "checks": {
            "all_arms_above_chance": bool(all(
                a["mean_accuracy"] > data.chance_accuracy() for a in arms.values())),
            "deeper_flops_approx_looped": bool(
                deeper["flops_proxy_per_example"] == looped["flops_proxy_per_example"]),
            "looped_flops_gt_single_pass": bool(
                looped["flops_proxy_per_example"] >
                arms["base_single_pass"]["flops_proxy_per_example"]),
            "looped_steps_gt_single_pass": bool(
                looped["sequential_steps"] > arms["base_single_pass"]["sequential_steps"]),
        },
        "notes": ("Sequential steps and FLOPs proxy are reported separately; "
                  "looping is not matched compute. Results are reported as "
                  "measured, including if looping does not help at this scale."),
    }

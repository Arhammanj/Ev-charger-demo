"""
Train and compare the controllers from the paper (simplified demo).

    python train.py --episodes 600

Outputs:
    * a console table of departure shortfall / success / shaped return
    * results.png : learning curve + shortfall comparison + one-day SOC

Controllers:
    * Rule     - service-first reference that always charges EVs to the max
    * FC-PPO   - one joint policy, one blended reward/advantage (baseline)
    * MH-PPO   - shared encoder + one head per EV/BESS, per-head reward/GAE
"""

import argparse
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from microgrid_env import MicrogridEnv
from mhppo import MHPPO, FCPPO, Rollout


# ----------------------------------------------------------------------
def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect_episode(env, agent, rollout):
    obs = env.reset()
    rollout.clear()
    team_return = 0.0
    while True:
        a, z, logp, v = agent.act(obs, deterministic=False)
        nobs, rew, team, mask, done, _ = env.step(a)
        rollout.add(obs, z, logp, rew, mask, v, float(done))
        team_return += team
        obs = nobs
        if done:
            break
    return team_return, env.total_shortfall, env.success, env.n_sessions_done


def rollout_and_update(env, agent, rollout, epochs):
    collect_episode(env, agent, rollout)
    return agent.update(rollout, epochs=epochs)


@torch.no_grad()
def evaluate(agent, seed, deterministic=True, keep_traj=False):
    env = MicrogridEnv(seed=seed)
    obs = env.reset()
    team_return = 0.0
    traj = {"ev_soc": [env.ev_soc.copy()], "bess_soc": [env.bess_soc],
            "import": [], "price": [], "load": [], "pv": [],
            "connected": [env.connected.copy()]}
    while True:
        if agent is None:                     # rule controller
            a = env.rule_action()
        else:
            a, _, _, _ = agent.act(obs, deterministic=deterministic)
        obs, rew, team, mask, done, info = env.step(a)
        team_return += team
        if keep_traj:
            traj["ev_soc"].append(env.ev_soc.copy())
            traj["bess_soc"].append(env.bess_soc)
            traj["import"].append(info["import"])
            traj["price"].append(info["price"])
            traj["load"].append(info["load"])
            traj["pv"].append(info["pv"])
            traj["connected"].append(env.connected.copy())
        if done:
            break
    return {
        "return": team_return,
        "shortfall": env.total_shortfall,
        "success": env.success,
        "n": env.n_sessions_done,
        "traj": traj if keep_traj else None,
    }


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="results.png")
    args = p.parse_args()

    seed_all(args.seed)
    probe = MicrogridEnv(seed=0)
    obs_dim = probe.obs_dim
    n_heads = probe.n_ev + 1
    print(f"observation dim = {obs_dim}, policy heads = {n_heads} "
          f"({probe.n_ev} EV + 1 BESS), horizon = {probe.T} steps")

    train_env = MicrogridEnv(seed=args.seed)
    mh = MHPPO(obs_dim, n_heads)
    fc = FCPPO(obs_dim, n_heads)

    n_actor = sum(x.numel() for x in mh.ac.encoder.parameters()) \
        + sum(x.numel() for x in mh.ac.mean_out.parameters()) + n_heads
    print(f"actor parameters (shared by FC and MH) = {n_actor}")

    mh_curve, fc_curve = [], []
    mh_roll, fc_roll = Rollout(), Rollout()

    for ep in range(1, args.episodes + 1):
        r_mh, _, _, _ = collect_episode(train_env, mh, mh_roll)
        mh.update(mh_roll, epochs=args.update_epochs)

        r_fc, _, _, _ = collect_episode(train_env, fc, fc_roll)
        fc.update(fc_roll, epochs=args.update_epochs)

        mh_curve.append(r_mh)
        fc_curve.append(r_fc)
        if ep % 50 == 0:
            ma = np.mean(mh_curve[-50:])
            fa = np.mean(fc_curve[-50:])
            print(f"ep {ep:4d} | MH-PPO return(50) {ma:8.2f} | "
                  f"FC-PPO return(50) {fa:8.2f}")

    # ---- evaluation averaged over several held-out daily profiles ----
    eval_seeds = [args.seed + 1000 + i for i in range(4)]

    def eval_multi(agent):
        runs = [evaluate(agent, seed=s, keep_traj=(i == 0))
                for i, s in enumerate(eval_seeds)]
        return {
            "shortfall": float(np.mean([r["shortfall"] for r in runs])),
            "success": int(np.sum([r["success"] for r in runs])),
            "n": int(np.sum([r["n"] for r in runs])),
            "return": float(np.mean([r["return"] for r in runs])),
            "traj": runs[0]["traj"],
        }

    rule = eval_multi(None)
    fc_eval = eval_multi(fc)
    mh_eval = eval_multi(mh)

    rows = [("Rule", rule), ("FC-PPO", fc_eval), ("MH-PPO", mh_eval)]
    print("\n=== HELD-OUT DAYS (mean of 4 daily profiles, deterministic) ===")
    print(f"{'controller':10s} {'shortfall(pp)':>14s} {'success':>9s} {'return':>10s}")
    for name, r in rows:
        print(f"{name:10s} {r['shortfall']:14.2f} "
              f"{r['success']:>4d}/{r['n']:<4d} {r['return']:10.2f}")

    # ---- plot ----
    def smooth(x, k=30):
        x = np.asarray(x)
        return np.convolve(x, np.ones(k) / k, mode="valid") if len(x) >= k else x

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    ax[0, 0].plot(smooth(mh_curve), label="MH-PPO", color="tab:green")
    ax[0, 0].plot(smooth(fc_curve), label="FC-PPO", color="tab:orange")
    ax[0, 0].set_title("Training: shaped team return (smoothed)")
    ax[0, 0].set_xlabel("episode")
    ax[0, 0].legend()

    names = [n for n, _ in rows]
    vals = [r["shortfall"] for _, r in rows]
    ax[0, 1].bar(names, vals, color=["tab:blue", "tab:orange", "tab:green"])
    ax[0, 1].set_title("Departure shortfall (lower is better)")
    ax[0, 1].set_ylabel("summed SOC percentage points")

    th = np.arange(probe.T + 1) * probe.dt
    for i in range(probe.n_ev):
        soc = np.array([s[i] for s in mh_eval["traj"]["ev_soc"]])
        connected = np.array([c[i] for c in mh_eval["traj"]["connected"]])
        soc = np.where(connected, soc, np.nan)
        ax[1, 0].plot(th, soc, label=f"EV{i+1} ({probe.charger_pmax[i]:.0f} kW)")
    ax[1, 0].plot(th, np.array(mh_eval["traj"]["bess_soc"]),
                  "k--", label="BESS")
    ax[1, 0].axhline(90, color="red", ls=":", label="90% target")
    ax[1, 0].set_title("MH-PPO SOC on the hold-out day")
    ax[1, 0].set_xlabel("hour")
    ax[1, 0].set_ylabel("SOC (%)")
    ax[1, 0].legend(ncol=2, fontsize=8)

    ax[1, 1].plot(th[1:], rule["traj"]["import"], label="Rule", color="tab:blue")
    ax[1, 1].plot(th[1:], mh_eval["traj"]["import"], label="MH-PPO", color="tab:green")
    ax[1, 1].plot(th[1:], mh_eval["traj"]["load"], color="gray", lw=0.8, label="load")
    ax[1, 1].plot(th[1:], mh_eval["traj"]["pv"], color="gold", lw=0.8, label="PV")
    ax[1, 1].axvspan(0.62 * 24, 0.88 * 24, color="red", alpha=0.08,
                     label="demand window")
    ax[1, 1].set_title("Grid import on the hold-out day")
    ax[1, 1].set_xlabel("hour")
    ax[1, 1].set_ylabel("kW")
    ax[1, 1].legend(ncol=2, fontsize=8)

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"\nsaved plot -> {args.out}")


if __name__ == "__main__":
    main()

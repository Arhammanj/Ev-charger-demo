# MH-PPO demo — Cooperative EV + BESS energy management

A **small, runnable version** of the paper
*"Cooperative Energy Management of Electric Vehicles and Battery Storage Using a
Factorized Multi-Head Proximal Policy Optimization"* (IEEE TTE, 2026).

It is **not** a full reproduction of the study (288 five-minute steps, 13 fixed
sessions, real Griffith University profiles). It keeps the *idea and the
mechanics* so you can read the code, run it in a couple of minutes, and see
**what is actually happening** while it learns.

---

## The one idea

The paper asks: *how do you control several very different devices (a fleet of
EV chargers + one stationary battery) with one controller, when each device has
its own objective?*

- **FC-PPO (baseline):** one neural policy outputs every device's action at
  once, and it is trained on **one blended reward** and **one advantage**.
  Every device's learning signal is mixed together, so credit assignment is
  fuzzy and the devices' different priorities get averaged out.

- **MH-PPO (proposed):** keep the **same shared encoder and same single
  critic**, but give **each device its own "head"** — its own action output, its
  own reward stream, its own TD residual and GAE advantage. A **connectivity
  mask** drops heads for EVs that are not plugged in. Same number of actor
  parameters as FC-PPO, but every device now learns from a signal that belongs
  to it.

```
                     joint observation x_t
                              |
                    +---------+---------+
                    |  shared encoder   |   (two 64-unit ReLU layers)
                    +---------+---------+
                              |  h_t
        +-------+-------+-----+-----+-------+
        | head1 | head2 | ...       | headN |   one Gaussian head per resource
        | EV1   | EV2   |           | BESS  |
        +---+---+---+---+-----------+---+---+
            |       |                   |
       per-head reward / TD / GAE   +---------+
            |                       | scalar  |  centralized critic V(s)
       masked PPO loss  <-----------+ critic  |
```

---

## Files

| file | what it contains |
|---|---|
| `microgrid_env.py` | The station: PV, load, import price, 5 EV chargers + 1 BESS. Power balance, SOC dynamics, tariffs, demand peak, departure service. Returns a **reward vector** (one per resource) + a connectivity **mask**. |
| `mhppo.py` | The networks and the two learners: `MHPPO` (per-head reward, per-head GAE, mask) and `FCPPO` (one blended reward/advantage). Both share the identical `ActorCritic` network. |
| `train.py` | Trains MH-PPO and FC-PPO side by side, evaluates a **rule** controller, prints a table, saves `results.png`. |
| `results.png` | Learning curve, shortfall comparison, one-day SOC and grid-import plots. |

## Run it

```bash
pip install torch numpy matplotlib
python train.py --episodes 700
```

Useful flags: `--episodes N`, `--update-epochs E`, `--seed S`, `--out file.png`.

---

## What you should see

A representative run on the 4 held-out daily profiles (`seed=42`):

```
=== HELD-OUT DAYS (mean of 4 daily profiles, deterministic) ===
controller  shortfall(pp)   success     return
Rule                 0.00   40/40        -4.09
FC-PPO             230.57   16/40         5.95
MH-PPO             200.00   24/40         6.23
```

How to read this — and how it mirrors the paper:

1. **Rule wins on service.** It always requests maximum EV charging, so it
   reaches every 90% departure target. The paper reports the same thing (rule
   13/13): a fixed service-first rule is hard to beat on pure service.
2. **MH-PPO beats FC-PPO on service and on shaped return.** It has the lower
   summed departure shortfall, more successful sessions, and the higher shaped
   team return — the paper's central qualitative result. The exact gap depends
   on the environment and seed; the demo's windows are deliberately tight so
   that charging service is a genuine trade-off against cost and the demand
   peak.
3. **Same model size.** `train.py` prints the actor parameter count, which is
   identical for FC-PPO and MH-PPO (they share the exact network).

If your run's numbers differ, that is expected — this is a small CPU demo, not a
benchmark. Re-run with another `--seed` to see the spread.

---

## Paper equation → code map

| Paper | Code |
|---|---|
| Power balance, import/export, export cap (Eq. 3–7) | `MicrogridEnv.step` |
| EV / BESS SOC dynamics (Eq. 13, 17) | `MicrogridEnv.step` |
| Charger rating + SOC-bound power clipping (Eq. 12, 18) | `_apply_soc_limits` |
| Progressive SOC target + departure shortfall (Eq. 15–16, 36–37) | `prog_def`, `shortfall` in `step` |
| Demand charge window + rolling peak (Eq. 20–22) | `_import_hist`, `window_peak`, `G` |
| EV reward `F_i`, BESS reward `F_b` (Eq. 44, 47) | per-resource block in `step` |
| Per-charger service weight `ω_i` (Eq. 66) | `MicrogridEnv.omega` |
| Shared encoder + per-device Gaussian heads (Fig. 1, Eq. 54–56) | `ActorCritic.actor` |
| Connectivity mask (Eq. 57) | `mask` from `step`, used in `MHPPO.update` |
| Per-head TD residual + GAE (Eq. 59–60) | `compute_gae` |
| Head-wise PPO ratio + clipped surrogate (Eq. 61–62) | `MHPPO.update` |
| Centralized scalar critic + masked pseudo-return (Eq. 63–65) | `MHPPO.update` |
| FC-PPO: one joint action, one team reward/advantage (Eq. 48–53) | `FCPPO` |

---

## Deliberate simplifications (be honest about them)

- 96 steps of 15 min (not 288 of 5 min); 5 chargers + 1 BESS (not 5 + 1 with
  the paper's exact ratings/schedule).
- Synthetic load/PV/price profiles shaped like a January day, not the supplied
  Griffith University data.
- No rainflow cycle counting, no calendar-aging recount, no kVA power-factor
  billing, no AC quantization/discharge gating. Aging is a throughput proxy.
  The paper's reported `J` is a full economic + aging + service accounting;
  here we report **shaped return** and **departure shortfall**.
- The reward is a scaled-down version of Eqs. 44/47; coefficients are chosen to
  make the trade-off visible, not calibrated to the paper.
- The "rule" uses a simple TOU/PV heuristic as in the paper, not the full
  minimum-current / taper logic.

So treat this as a **teaching implementation of the architecture and the
learning signal**, not a numerical reproduction. The point to take away is the
*head-wise* structure: one shared representation and one critic, but separate
rewards, advantages, and masked updates per device.

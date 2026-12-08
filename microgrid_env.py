"""
Simplified microgrid environment for the MH-PPO demo.

PAPER CONTEXT (Section II of the paper)
---------------------------------------
A charging station has PV, a stationary battery (BESS) and a set of EV
chargers. At every time step the controller decides how much each EV and the
BESS should charge (positive) or discharge / V2G (negative). The site is
connected to the grid with time-varying import prices and a demand charge on
the peak 15-minute import inside a demand window.

This file keeps the *physics and accounting* (power balance, SOC dynamics,
tariffs, demand peak, departure service) but shrinks everything so it is easy
to read and fast to train:
    * 96 steps of 15 minutes instead of 288 steps of 5 minutes
    * 3 EV charger channels + 1 BESS instead of 5 chargers + 1 BESS
    * synthetic January-style load / PV / price profiles

The environment returns, exactly like the paper:
    obs                : the observation vector x_t
    reward_vector      : one reward per controllable resource (EV1..EVn, BESS)
    team_reward        : sum of the per-resource rewards (= shaped team return)
    mask               : 1 if a resource is allowed to act, else 0
    done, info

The per-resource reward vector is the key ingredient of MH-PPO: each head
learns from its own reward stream instead of one blended global reward.
"""

import numpy as np


class MicrogridEnv:
    def __init__(self, T=96, seed=0, demand_threshold=240.0):
        self.T = T
        self.dt = 24.0 / T            # hours per step (0.25 h = 15 min)

        # ---------------- EV chargers ----------------
        self.n_ev = 5
        self.charger_pmax = np.array([7.2, 11.0, 22.0, 50.0, 120.0])   # kW
        self.ev_cap = 75.0                                # kWh per EV
        self.ev_soc_min, self.ev_soc_max = 40.0, 100.0
        self.ev_target = 90.0                             # service target (%)
        self.ev_eta_ch, self.ev_eta_dis = 0.93, 0.95

        # Fixed daily session schedule per charger: (arrival, departure, arrival SOC).
        # Dep/arr are step indices (inclusive). A charger can serve several
        # sessions per day, matching the paper's "channel" idea. Windows are
        # sized so that continuous maximum charging only just reaches the 90%
        # target: this makes charging service a genuine trade-off, not free.
        self.sessions = [
            [(20, 39, 50.0), (72, 91, 55.0)],    # EV1, 7.2 kW
            [(30, 43, 50.0), (52, 65, 52.0)],    # EV2, 11 kW
            [(44, 51, 55.0), (74, 81, 55.0)],    # EV3, 22 kW
            [(60, 63, 50.0), (84, 87, 55.0)],    # EV4, 50 kW
            [(68, 70, 50.0), (76, 78, 50.0)],    # EV5, 120 kW
        ]
        # Per-charger service importance weights (paper Eq. 66): slow chargers
        # have less power to recover a deficit, so they get more weight.
        base = np.maximum(1.0, 50.0 / self.charger_pmax)
        self.omega = base / base.max()

        # ---------------- BESS ----------------
        self.bess_cap = 50.0                              # kWh
        self.bess_pmax = 30.0                             # kW
        self.bess_soc_min, self.bess_soc_max = 50.0, 100.0
        self.bess_eta = 0.95
        self.bess_soc_init = 64.0

        # ---------------- grid / tariffs ----------------
        self.export_cap = 100.0                           # kW
        self.export_fit_ratio = 0.5                       # FiT = 0.5 * import price
        self.demand_rate = 20.0 / 30.0                    # $/kW/day proxy
        self.demand_threshold = demand_threshold          # soft kW threshold
        self.demand_window = range(int(0.62 * T), int(0.88 * T))  # ~15:00-21:00
        self.n_demand_steps = max(1, int(round(1.0 / self.dt)))   # 1-hour rolling mean

        # ---------------- reward scaling (see paper CE, CB) ----------------
        self.beta_sla = 0.15          # $/SOC percentage point at departure
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------
    # profiles
    # ------------------------------------------------------------------
    def _build_profiles(self, jitter=True):
        t = np.arange(self.T)
        th = t * self.dt                                   # hours 0..24
        noise = self.rng.normal if jitter else (lambda *a, **k: 0.0)

        # Building load: overnight base + morning and evening peaks (kW).
        load = (80.0
                + 45.0 * np.exp(-0.5 * ((th - 8.0) / 1.3) ** 2)
                + 85.0 * np.exp(-0.5 * ((th - 18.5) / 1.6) ** 2))
        load = np.clip(load + noise(0, 6, self.T), 30, None)

        # PV generation: bell curve between sunrise and sunset (kW).
        pv = 320.0 * np.sin(np.pi * np.clip((th - 6.0) / 12.0, 0, 1))
        pv = np.clip(pv + noise(0, 8, self.T), 0.0, None)
        pv[th < 6] = 0.0
        pv[th > 18] = 0.0

        # Time-of-use import price ($/kWh) with an evening peak.
        price = np.full(self.T, 0.12)
        price[(th >= 7) & (th < 17)] = 0.20
        price[(th >= 17) & (th < 21)] = 0.35
        price[(th >= 21)] = 0.14
        price[(th < 7)] = 0.10
        price = np.clip(price + noise(0, 0.01, self.T), 0.05, None)

        self.load = load
        self.pv = pv
        self.price = price
        self.fit = self.export_fit_ratio * price
        self.load_max = float(load.max())
        self.pv_max = float(max(pv.max(), 1.0))
        self.price_max = float(price.max())

    # ------------------------------------------------------------------
    def _session_at(self, ev, t):
        for (arr, dep, arr_soc) in self.sessions[ev]:
            if arr <= t <= dep:
                return arr, dep, arr_soc
        return None

    def _current_progress(self, ev, t):
        s = self._session_at(ev, t)
        if s is None:
            return 0.0
        arr, dep, _ = s
        return 0.0 if dep == arr else (t - arr) / (dep - arr)

    # ------------------------------------------------------------------
    def obs(self):
        t = min(self.t, self.T - 1)
        parts = [
            self.pv[t] / self.pv_max,
            self.load[t] / self.load_max,
            self.price[t] / self.price_max,
            *[self.ev_soc[i] / 100.0 for i in range(self.n_ev)],
            self.bess_soc / 100.0,
            *[float(self.connected[i]) for i in range(self.n_ev)],
            t / self.T,
            *[self._current_progress(i, t) for i in range(self.n_ev)],
        ]
        return np.asarray(parts, dtype=np.float32)

    @property
    def obs_dim(self):
        return len(self.obs())

    def reset(self):
        self.t = 0
        self._build_profiles()
        # Arrival SOC is set before the first observation of a session.
        self.ev_soc = np.zeros(self.n_ev)
        self.connected = np.zeros(self.n_ev, dtype=bool)
        for i in range(self.n_ev):
            s = self._session_at(i, 0)
            self.ev_soc[i] = s[2] if s else self.ev_soc_min
            self.connected[i] = s is not None
        self.bess_soc = self.bess_soc_init
        self.prev_ev_p = np.zeros(self.n_ev)
        self.prev_bess_p = 0.0
        self._import_hist = []
        self.window_peak = 0.0
        self.total_shortfall = 0.0
        self.success = 0
        self.n_sessions_done = 0
        return self.obs()

    # ------------------------------------------------------------------
    def _apply_soc_limits(self, p, soc, soc_min, soc_max, cap, eta_ch, eta_dis):
        """Clip a requested power so that the next SOC stays in bounds."""
        if p >= 0.0:  # charging
            max_charge = (soc_max - soc) * cap / (100.0 * eta_ch * self.dt)
            return min(p, max(0.0, max_charge))
        # discharging
        max_dis = (soc - soc_min) * cap * eta_dis / (100.0 * self.dt)
        return -min(-p, max(0.0, max_dis))

    def step(self, action):
        """action: array of shape (n_ev + 1,) in [-1, 1]."""
        t = self.t
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # Reset arrival SOC at the start of any new session.
        for i in range(self.n_ev):
            s = self._session_at(i, t)
            self.connected[i] = s is not None
            if s is not None and t == s[0]:
                self.ev_soc[i] = s[2]

        # ---- map normalised actions to feasible power ----
        ev_p = np.zeros(self.n_ev)
        for i in range(self.n_ev):
            if not self.connected[i]:
                ev_p[i] = 0.0
                continue
            p = action[i] * self.charger_pmax[i]
            ev_p[i] = self._apply_soc_limits(
                p, self.ev_soc[i], self.ev_soc_min, self.ev_soc_max,
                self.ev_cap, self.ev_eta_ch, self.ev_eta_dis)

        bess_p = self._apply_soc_limits(
            action[-1] * self.bess_pmax, self.bess_soc,
            self.bess_soc_min, self.bess_soc_max,
            self.bess_cap, self.bess_eta, self.bess_eta)

        # ---- SOC dynamics (Eq. 13 / 17) ----
        for i in range(self.n_ev):
            self.ev_soc[i] += 100.0 * self.dt / self.ev_cap * (
                self.ev_eta_ch * max(ev_p[i], 0.0)
                - max(-ev_p[i], 0.0) / self.ev_eta_dis)
            self.ev_soc[i] = np.clip(self.ev_soc[i], self.ev_soc_min, self.ev_soc_max)
        self.bess_soc += 100.0 * self.dt / self.bess_cap * (
            self.bess_eta * max(bess_p, 0.0)
            - max(-bess_p, 0.0) / self.bess_eta)
        self.bess_soc = np.clip(self.bess_soc, self.bess_soc_min, self.bess_soc_max)

        # ---- power balance (Eq. 3-4) ----
        net = self.load[t] - self.pv[t] + ev_p.sum() + bess_p
        P_imp = max(net, 0.0)
        P_exp = min(max(-net, 0.0), self.export_cap)

        # ---- demand accounting: rolling mean peak inside the window ----
        self._import_hist.append(P_imp)
        self._import_hist = self._import_hist[-self.n_demand_steps:]
        rolling = float(np.mean(self._import_hist))
        if t in self.demand_window:
            self.window_peak = max(self.window_peak, rolling)

        # ---- rewards (per resource) ----
        price = self.price[t]
        fit = self.fit[t]
        CE = 120.0 * self.dt * self.price_max   # EV money normaliser (paper CE)
        CB = 30.0 * self.dt * self.price_max    # BESS money normaliser (paper CB)
        pv_surplus = max(self.pv[t] - self.load[t], 0.0)
        n_conn = max(int(self.connected.sum()), 1)

        # global demand penalty shared across heads (Eq. 68, simplified)
        G = max(rolling - self.demand_threshold, 0.0) / self.demand_threshold \
            if t in self.demand_window else 0.0

        rewards = np.zeros(self.n_ev + 1)
        for i in range(self.n_ev):
            if not self.connected[i]:
                rewards[i] = 0.0
                self.prev_ev_p[i] = 0.0
                continue
            p = ev_p[i]
            arr, dep, _ = self._session_at(i, t)
            tau = 0.0 if dep == arr else (t - arr) / (dep - arr)
            soc_req = self.ev_soc_min + tau * (self.ev_target - self.ev_soc_min)

            cost = (-self.dt * price * max(p, 0.0)
                    + self.dt * price * max(-p, 0.0)) / CE
            pv_value = 0.4 * min(max(p, 0.0), pv_surplus) / self.charger_pmax[i]
            prog_def = max(soc_req - self.ev_soc[i], 0.0) / 60.0
            excess = max(self.ev_soc[i] - 90.0, 0.0) / 10.0
            ramp = abs(p - self.prev_ev_p[i]) / self.charger_pmax[i]
            alpha = 0.5 / n_conn

            F = (cost + pv_value
                 - 0.60 * self.omega[i] * prog_def - 0.20 * excess - 0.01 * ramp
                 - 0.25 * alpha * G)

            # SLA penalty at departure (Eq. 36-37), normalised for the reward.
            if t == dep:
                shortfall = max(self.ev_target - self.ev_soc[i], 0.0)
                self.total_shortfall += shortfall
                self.n_sessions_done += 1
                self.success += int(shortfall <= 1e-9)
                F -= 0.60 * self.omega[i] * min(shortfall, 60.0) / 60.0

            rewards[i] = np.tanh(F)
            self.prev_ev_p[i] = p

        pb = bess_p
        cost_b = (-self.dt * price * max(pb, 0.0)
                  + self.dt * price * max(-pb, 0.0)) / CB
        pv_value_b = 0.4 * min(max(pb, 0.0), pv_surplus) / self.bess_pmax
        band = (max(60.0 - self.bess_soc, 0.0) + max(self.bess_soc - 90.0, 0.0)) / 50.0
        excess_b = max(self.bess_soc - 90.0, 0.0) / 10.0
        ramp_b = abs(pb - self.prev_bess_p) / self.bess_pmax
        alpha_b = 0.5 if self.connected.sum() > 0 else 1.0
        Fb = (cost_b + pv_value_b - 0.30 * band - 0.30 * excess_b
              - 0.02 * ramp_b - 0.08 * alpha_b * G)
        rewards[-1] = np.tanh(Fb)
        self.prev_bess_p = pb

        mask = np.concatenate([self.connected.astype(np.float64), [1.0]])
        team_reward = float(rewards.sum())

        info = {
            "import": P_imp,
            "export": P_exp,
            "rolling": rolling,
            "price": price,
            "pv": self.pv[t],
            "load": self.load[t],
            "ev_soc": self.ev_soc.copy(),
            "bess_soc": self.bess_soc,
            "ev_p": ev_p.copy(),
            "bess_p": pb,
        }

        self.t += 1
        done = self.t >= self.T
        next_obs = np.zeros(self.obs_dim, dtype=np.float32) if done else self.obs()
        return next_obs, rewards.astype(np.float32), team_reward, mask.astype(np.float32), done, info

    # ------------------------------------------------------------------
    def rule_action(self):
        """Service-oriented reference controller (paper Section III-C5)."""
        a = np.zeros(self.n_ev + 1)
        t = self.t
        for i in range(self.n_ev):
            if self.connected[i]:
                a[i] = 1.0            # request maximum charge
        pv_surplus = self.pv[t] - self.load[t]
        if pv_surplus > 0:
            a[-1] = 1.0               # charge BESS from surplus PV
        elif self.price[t] > np.median(self.price):
            a[-1] = -1.0              # discharge BESS when price is high
        return a

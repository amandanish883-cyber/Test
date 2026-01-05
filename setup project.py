import os

def create_file(path, content):
    """Helper to write content to files."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Created: {path}")

# =========================================================
# Project: Cross-Asset XVA & Exposure Engine (Simple v3)
# Covers: Rates + FX + Equity, EPE/PFE, CVA/FVA/MVA proxy,
#         Netting + CSA (Threshold + MTA + Call Freq + MPOR lag),
#         Stress scenarios, Antithetic variance reduction,
#         IRS + FX Forward + XCCY Swap (simplified) + Equity Option
# =========================================================

base_dir = "xva_engine_v3"

# 1) Market Data
market_data_py = r"""import numpy as np
import pandas_datareader.data as web
import datetime

class MarketData:
    def __init__(self):
        # Rates (Hull-White short-rate, demo calibration)
        self.r0 = 0.04
        self.hw_a = 0.05
        self.hw_sigma = 0.01

        # Equity (S&P proxy)
        self.eq_spot = 4000.0
        self.eq_vol = 0.20

        # FX (EURUSD proxy)
        self.fx_spot = 1.10
        self.fx_vol = 0.10

        # Correlation order: [Rates, Equity, FX]
        self.corr = np.array([
            [ 1.0, -0.3,  0.2],
            [-0.3,  1.0,  0.4],
            [ 0.2,  0.4,  1.0],
        ])

    def calibrate_from_fred(self):
        print("Fetching FRED data for simple calibration...")
        try:
            start = datetime.datetime(2021, 1, 1)
            end = datetime.datetime.now()
            # DGS3MO = 3-Month Treasury Constant Maturity Rate
            # SP500  = S&P 500
            # DEXUSEU = U.S. / Euro Foreign Exchange Rate
            df = web.DataReader(["DGS3MO", "SP500", "DEXUSEU"], "fred", start, end).ffill().dropna()

            rates = df["DGS3MO"] / 100.0
            self.r0 = float(rates.iloc[-1])
            self.hw_sigma = float(np.std(rates.diff().dropna()) * np.sqrt(252))

            eq = df["SP500"]
            eq_ret = np.log(eq / eq.shift(1)).dropna()
            self.eq_spot = float(eq.iloc[-1])
            self.eq_vol = float(np.std(eq_ret) * np.sqrt(252))

            fx = df["DEXUSEU"]
            fx_ret = np.log(fx / fx.shift(1)).dropna()
            self.fx_spot = float(fx.iloc[-1])
            self.fx_vol = float(np.std(fx_ret) * np.sqrt(252))

            print(f"Calibrated: r0={self.r0:.4f} hw_sigma={self.hw_sigma:.4f} eq_vol={self.eq_vol:.4f} fx_vol={self.fx_vol:.4f}")
        except Exception as e:
            print(f"FRED calibration failed: {e}. Using defaults.")

    def shock(self, dr=0.0, eq_vol_mult=1.0, fx_vol_mult=1.0):
        self.r0 += dr
        self.eq_vol *= eq_vol_mult
        self.fx_vol *= fx_vol_mult
"""

# 2) Monte Carlo Engine
engine_py = r"""import numpy as np

class MonteCarloEngine:
    def __init__(self, market_data, config):
        self.md = market_data
        self.n_sims = int(config.get("n_sims", 1000))
        self.n_steps = int(config.get("n_steps", 80))
        self.T = float(config.get("time_horizon", 5.0))
        self.antithetic = bool(config.get("antithetic", True))

        self.dt = self.T / self.n_steps
        self.time = np.linspace(0.0, self.T, self.n_steps + 1)

    def simulate(self, seed=42):
        np.random.seed(seed)

        n_sims = self.n_sims
        if self.antithetic and (n_sims % 2 == 1):
            n_sims += 1

        L = np.linalg.cholesky(self.md.corr)
        n_factors = 3

        if self.antithetic:
            half = n_sims // 2
            z_half = np.random.normal(0.0, 1.0, size=(n_factors, half, self.n_steps))
            z = np.concatenate([z_half, -z_half], axis=1)
        else:
            z = np.random.normal(0.0, 1.0, size=(n_factors, n_sims, self.n_steps))

        dw = np.einsum("ij,jkl->ikl", L, z) * np.sqrt(self.dt)

        r = np.zeros((n_sims, self.n_steps + 1))
        S = np.zeros((n_sims, self.n_steps + 1))
        FX = np.zeros((n_sims, self.n_steps + 1))

        r[:, 0] = self.md.r0
        S[:, 0] = self.md.eq_spot
        FX[:, 0] = self.md.fx_spot

        a = self.md.hw_a
        sigma_r = self.md.hw_sigma

        for t in range(self.n_steps):
            theta = a * self.md.r0
            r[:, t+1] = r[:, t] + (theta - a * r[:, t]) * self.dt + sigma_r * dw[0, :, t]

            drift_S = (r[:, t] - 0.5 * self.md.eq_vol**2) * self.dt
            diff_S = self.md.eq_vol * dw[1, :, t]
            S[:, t+1] = S[:, t] * np.exp(drift_S + diff_S)

            drift_X = (r[:, t] - 0.5 * self.md.fx_vol**2) * self.dt
            diff_X = self.md.fx_vol * dw[2, :, t]
            FX[:, t+1] = FX[:, t] * np.exp(drift_X + diff_X)

        r_avg = 0.5 * (r[:, :-1] + r[:, 1:])
        df_step = np.exp(-r_avg * self.dt)
        df = np.zeros_like(r)
        df[:, 0] = 1.0
        for t in range(self.n_steps):
            df[:, t+1] = df[:, t] * df_step[:, t]

        return {"time": self.time, "r": r, "S": S, "FX": FX, "df": df}
"""

# 3) Instruments
instruments_py = r"""import numpy as np
from scipy.stats import norm

class Trade:
    def __init__(self, trade_id):
        self.trade_id = trade_id

    def value(self, t_idx, ctx):
        raise NotImplementedError

    def im_proxy(self, t_idx, ctx):
        return np.zeros(ctx["r"].shape[0])

class InterestRateSwap(Trade):
    def __init__(self, trade_id, notional, fixed_rate, maturity, pay_fixed=True, pay_freq_per_year=4):
        super().__init__(trade_id)
        self.notional = float(notional)
        self.fixed_rate = float(fixed_rate)
        self.maturity = float(maturity)
        self.pay_fixed = bool(pay_fixed)
        self.freq = int(pay_freq_per_year)

    def value(self, t_idx, ctx):
        t = float(ctx["time"][t_idx])
        if t >= self.maturity:
            return np.zeros(ctx["r"].shape[0])

        tau = self.maturity - t

        n_pay = max(1, int(np.ceil(tau * self.freq)))
        pay_times = t + (np.arange(1, n_pay + 1) / self.freq)
        pay_times = pay_times[pay_times <= self.maturity + 1e-12]

        df_t = ctx["df"][:, t_idx]
        dt = float(ctx["time"][1] - ctx["time"][0])

        p_tu = []
        for u in pay_times:
            u_idx = int(round(u / dt))
            u_idx = min(u_idx, len(ctx["time"]) - 1)
            p_tu.append(ctx["df"][:, u_idx] / df_t)

        if not p_tu:
            return np.zeros(ctx["r"].shape[0])

        p_tu = np.stack(p_tu, axis=1)

        T_idx = int(round(self.maturity / dt))
        T_idx = min(T_idx, len(ctx["time"]) - 1)
        p_tT = ctx["df"][:, T_idx] / df_t

        alpha = 1.0 / self.freq
        annuity = alpha * np.sum(p_tu, axis=1)

        float_leg = 1.0 - p_tT
        fixed_leg = self.fixed_rate * annuity

        pv = self.notional * (float_leg - fixed_leg)
        return -pv if self.pay_fixed else pv

    def im_proxy(self, t_idx, ctx):
        t = float(ctx["time"][t_idx])
        if t >= self.maturity:
            return np.zeros(ctx["r"].shape[0])
        tau = self.maturity - t
        dv01 = self.notional * tau * 1e-4
        rw = 30.0
        return np.full(ctx["r"].shape[0], abs(dv01) * rw)

class EuropeanOption(Trade):
    def __init__(self, trade_id, underlying, strike, maturity, opt_type="call"):
        super().__init__(trade_id)
        self.underlying = underlying  # "S" or "FX"
        self.K = float(strike)
        self.T = float(maturity)
        self.is_call = (opt_type == "call")

    def value(self, t_idx, ctx):
        t = float(ctx["time"][t_idx])
        spot = ctx[self.underlying][:, t_idx]
        if t >= self.T:
            payoff = np.maximum(spot - self.K, 0.0) if self.is_call else np.maximum(self.K - spot, 0.0)
            return payoff

        r = ctx["r"][:, t_idx]
        tau = self.T - t
        vol = ctx["md"].eq_vol if self.underlying == "S" else ctx["md"].fx_vol

        d1 = (np.log(spot / self.K) + (r + 0.5 * vol * vol) * tau) / (vol * np.sqrt(tau))
        d2 = d1 - vol * np.sqrt(tau)

        if self.is_call:
            return spot * norm.cdf(d1) - self.K * np.exp(-r * tau) * norm.cdf(d2)
        return self.K * np.exp(-r * tau) * norm.cdf(-d2) - spot * norm.cdf(-d1)

    def im_proxy(self, t_idx, ctx):
        t = float(ctx["time"][t_idx])
        if t >= self.T:
            return np.zeros(ctx["r"].shape[0])

        spot = ctx[self.underlying][:, t_idx]
        r = ctx["r"][:, t_idx]
        tau = self.T - t
        vol = ctx["md"].eq_vol if self.underlying == "S" else ctx["md"].fx_vol

        d1 = (np.log(spot / self.K) + (r + 0.5 * vol * vol) * tau) / (vol * np.sqrt(tau))
        delta = norm.cdf(d1) if self.is_call else (norm.cdf(d1) - 1.0)

        rw = 0.15 if self.underlying == "S" else 0.10
        return rw * np.abs(delta) * spot

class FXForward(Trade):
    def __init__(self, trade_id, notional_foreign, strike, maturity):
        super().__init__(trade_id)
        self.N = float(notional_foreign)
        self.K = float(strike)
        self.T = float(maturity)

    def value(self, t_idx, ctx):
        t = float(ctx["time"][t_idx])
        if t >= self.T:
            return np.zeros(ctx["r"].shape[0])

        spot = ctx["FX"][:, t_idx]
        r = ctx["r"][:, t_idx]
        tau = self.T - t
        fwd = spot * np.exp(r * tau)
        df = np.exp(-r * tau)
        return self.N * (fwd - self.K) * df

    def im_proxy(self, t_idx, ctx):
        spot = ctx["FX"][:, t_idx]
        rw = 0.08
        return rw * np.abs(self.N) * spot

class XCCYSwapSimple(Trade):
    def __init__(self, trade_id, notional_dom, notional_for, dom_fixed, for_fixed, maturity, pay_domestic=True, pay_freq_per_year=2):
        super().__init__(trade_id)
        self.Nd = float(notional_dom)
        self.Nf = float(notional_for)
        self.kd = float(dom_fixed)
        self.kf = float(for_fixed)
        self.T = float(maturity)
        self.pay_domestic = bool(pay_domestic)
        self.freq = int(pay_freq_per_year)

    def value(self, t_idx, ctx):
        t = float(ctx["time"][t_idx])
        if t >= self.T:
            return np.zeros(ctx["r"].shape[0])

        spot_fx = ctx["FX"][:, t_idx]
        df_t = ctx["df"][:, t_idx]
        dt = float(ctx["time"][1] - ctx["time"][0])

        tau = self.T - t
        n_pay = max(1, int(np.ceil(tau * self.freq)))
        pay_times = t + (np.arange(1, n_pay + 1) / self.freq)
        pay_times = pay_times[pay_times <= self.T + 1e-12]

        alpha = 1.0 / self.freq
        pv_dom = np.zeros(ctx["r"].shape[0])
        pv_for = np.zeros(ctx["r"].shape[0])

        for u in pay_times:
            u_idx = int(round(u / dt))
            u_idx = min(u_idx, len(ctx["time"]) - 1)
            p_tu = ctx["df"][:, u_idx] / df_t
            pv_dom += self.Nd * self.kd * alpha * p_tu
            pv_for += (self.Nf * self.kf * alpha * p_tu) * spot_fx

        T_idx = int(round(self.T / dt))
        T_idx = min(T_idx, len(ctx["time"]) - 1)
        p_tT = ctx["df"][:, T_idx] / df_t
        pv_exchange = (self.Nf * spot_fx - self.Nd) * p_tT

        pv = (pv_for - pv_dom) + pv_exchange
        return -pv if self.pay_domestic else pv

    def im_proxy(self, t_idx, ctx):
        spot = ctx["FX"][:, t_idx]
        rw = 0.10
        return rw * np.abs(self.Nf) * spot
"""

# 4) Exposure / CSA
exposure_py = r"""import numpy as np

class CSA:
    def __init__(self, threshold=0.0, mta=0.0, call_frequency_days=1, mpor_days=10):
        self.threshold = float(threshold)
        self.mta = float(mta)
        self.call_frequency_days = int(call_frequency_days)
        self.mpor_days = int(mpor_days)

class ExposureEngine:
    def __init__(self, ctx):
        self.ctx = ctx
        self.trades = []
        self.netting = {}

    def add_trade(self, trade, netting_set_id, csa=None):
        self.trades.append(trade)
        if netting_set_id not in self.netting:
            if csa is None:
                csa = CSA(threshold=1e18, mta=0.0, call_frequency_days=1, mpor_days=0)
            self.netting[netting_set_id] = {"trades": [], "csa": csa}
        self.netting[netting_set_id]["trades"].append(trade)

    def run(self):
        time = self.ctx["time"]
        n_steps = len(time)
        n_sims = self.ctx["r"].shape[0]
        dt_years = float(time[1] - time[0])
        dt_days = max(1e-9, dt_years * 365.0)

        mtm = np.zeros((n_steps, n_sims, len(self.trades)))
        im_trade = np.zeros((n_steps, n_sims, len(self.trades)))

        print(f"Pricing {len(self.trades)} trades over {n_steps} steps...")
        for t in range(n_steps):
            for i, tr in enumerate(self.trades):
                mtm[t, :, i] = tr.value(t, self.ctx)
                im_trade[t, :, i] = tr.im_proxy(t, self.ctx)

        results = {}

        for ns_id, ns in self.netting.items():
            csa = ns["csa"]
            idx = [self.trades.index(tr) for tr in ns["trades"]]
            ns_mtm = np.sum(mtm[:, :, idx], axis=2)
            ns_im = np.sum(im_trade[:, :, idx], axis=2)

            collateral = np.zeros(n_sims)

            call_every = max(1, int(round(csa.call_frequency_days / dt_days)))
            lag_idx = max(0, int(round(csa.mpor_days / dt_days)))

            exposure = np.zeros_like(ns_mtm)
            im_profile = np.zeros_like(ns_mtm)

            for t in range(n_steps):
                if (t % call_every) == 0:
                    t_lag = max(0, t - lag_idx)
                    mtm_lag = ns_mtm[t_lag, :]

                    target = np.maximum(mtm_lag - csa.threshold, 0.0)

                    change = target - collateral
                    do_change = np.abs(change) > csa.mta
                    collateral = np.where(do_change, target, collateral)

                exposure[t, :] = np.maximum(ns_mtm[t, :] - collateral, 0.0)
                im_profile[t, :] = np.maximum(ns_im[t, :], 0.0)

            results[ns_id] = {
                "EPE": np.mean(exposure, axis=1),
                "PFE": np.percentile(exposure, 95, axis=1),
                "ExposurePaths": exposure,
                "IMPaths": im_profile
            }

        total_exposure = np.zeros((n_steps, n_sims))
        total_im = np.zeros((n_steps, n_sims))
        for ns_id in results:
            total_exposure += results[ns_id]["ExposurePaths"]
            total_im += results[ns_id]["IMPaths"]

        results["PORTFOLIO"] = {
            "EPE": np.mean(total_exposure, axis=1),
            "PFE": np.percentile(total_exposure, 95, axis=1),
            "ExposurePaths": total_exposure,
            "IMPaths": total_im
        }

        return results
"""

# 5) XVA
xva_py = r"""import numpy as np

class XVAEngine:
    def __init__(self, ctx, exposure_results):
        self.ctx = ctx
        self.res = exposure_results
        self.time = ctx["time"]
        self.dt = np.diff(self.time)
        self.df = np.mean(ctx["df"], axis=0)

    def compute(self, hazard_rate=0.02, recovery=0.4, funding_spread=0.01, im_funding_spread=0.01):
        surv = np.exp(-hazard_rate * self.time)
        dpd = -np.diff(surv)

        out = {}
        for ns_id, data in self.res.items():
            if ns_id == "PORTFOLIO":
                continue

            epe = data["EPE"]
            im = np.mean(data["IMPaths"], axis=1)

            epe_mid = 0.5 * (epe[:-1] + epe[1:])
            im_mid = 0.5 * (im[:-1] + im[1:])
            df_mid = 0.5 * (self.df[:-1] + self.df[1:])

            cva = np.sum((1.0 - recovery) * epe_mid * df_mid * dpd)
            fva = np.sum(funding_spread * epe_mid * df_mid * self.dt)
            mva = np.sum(im_funding_spread * im_mid * df_mid * self.dt)

            out[ns_id] = {"CVA": cva, "FVA": fva, "MVA": mva, "Total": cva + fva + mva}

        total = {"CVA": 0.0, "FVA": 0.0, "MVA": 0.0, "Total": 0.0}
        for ns_id in out:
            for k in total:
                total[k] += out[ns_id][k]
        out["PORTFOLIO"] = total
        return out
"""

# 6) Main
main_py = r"""import numpy as np
import matplotlib.pyplot as plt

from src.market_data import MarketData
from src.engine import MonteCarloEngine
from src.instruments import InterestRateSwap, EuropeanOption, FXForward, XCCYSwapSimple
from src.exposure import ExposureEngine, CSA
from src.xva import XVAEngine

def build_portfolio(ctx):
    exp = ExposureEngine(ctx)

    csa_bank = CSA(threshold=1e18, mta=0.0, call_frequency_days=1, mpor_days=0)
    exp.add_trade(InterestRateSwap("IRS1", 1_000_000, 0.04, 4.0, pay_fixed=True), "NS_BANK", csa_bank)
    exp.add_trade(FXForward("FXFWD1", 500_000, 1.12, 1.0), "NS_BANK", csa_bank)
    exp.add_trade(XCCYSwapSimple("XCCY1", notional_dom=1_000_000, notional_for=900_000, dom_fixed=0.035, for_fixed=0.02, maturity=3.0), "NS_BANK", csa_bank)

    csa_corp = CSA(threshold=25_000.0, mta=5_000.0, call_frequency_days=1, mpor_days=10)
    exp.add_trade(EuropeanOption("EQOPT1", "S", 4100.0, 2.0, "call"), "NS_CORP", csa_corp)

    return exp

def run_scenario(name, md_shock=None, hazard_rate=0.02):
    print(f"\n=== Scenario: {name} ===")
    md = MarketData()
    md.calibrate_from_fred()
    if md_shock:
        md_shock(md)

    config = {"n_sims": 600, "n_steps": 80, "time_horizon": 5.0, "antithetic": True}
    ctx = MonteCarloEngine(md, config).simulate(seed=42)
    ctx["md"] = md

    exp = build_portfolio(ctx)
    exposure = exp.run()

    xva = XVAEngine(ctx, exposure).compute(
        hazard_rate=hazard_rate,
        recovery=0.4,
        funding_spread=0.01,
        im_funding_spread=0.01
    )

    print("XVA (Portfolio):", {k: round(xva["PORTFOLIO"][k], 2) for k in xva["PORTFOLIO"]})
    return ctx["time"], exposure, xva

def main():
    t, exp_base, xva_base = run_scenario("Base", md_shock=None, hazard_rate=0.02)

    def shock(md):
        md.shock(dr=0.01, eq_vol_mult=1.5, fx_vol_mult=1.5)
        print("Applied shocks: r0 +1%, eq/fx vols x1.5")

    t2, exp_stress, xva_stress = run_scenario("Stress_RatesVol_Credit", md_shock=shock, hazard_rate=0.03)

    ns = "NS_CORP"
    plt.figure(figsize=(10, 6))
    plt.plot(t, exp_base[ns]["EPE"], label="Base EPE", linewidth=2)
    plt.plot(t, exp_base[ns]["PFE"], label="Base PFE(95%)", linestyle="--")
    plt.plot(t2, exp_stress[ns]["EPE"], label="Stress EPE", linewidth=2)
    plt.plot(t2, exp_stress[ns]["PFE"], label="Stress PFE(95%)", linestyle="--")
    plt.title(f"Exposure Profile - {ns} (CSA: Threshold+MTA+MPOR)")
    plt.xlabel("Time (years)")
    plt.ylabel("Exposure")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("exposure_profile.png")
    print("Saved: exposure_profile.png")

    labels = ["CVA", "FVA", "MVA", "Total"]
    base_vals = [xva_base["PORTFOLIO"][k] for k in labels]
    stress_vals = [xva_stress["PORTFOLIO"][k] for k in labels]

    x = np.arange(len(labels))
    plt.figure(figsize=(10, 6))
    plt.bar(x - 0.2, base_vals, width=0.4, label="Base")
    plt.bar(x + 0.2, stress_vals, width=0.4, label="Stress")
    plt.xticks(x, labels)
    plt.title("Portfolio XVA - Base vs Stress")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("xva_comparison.png")
    print("Saved: xva_comparison.png")

if __name__ == "__main__":
    main()
"""

# 7) Tests
tests_py = r"""import unittest
import numpy as np
from src.instruments import FXForward, EuropeanOption

class TestBasics(unittest.TestCase):
    def test_fx_forward_sign(self):
        class MockMD:
            eq_vol = 0.2
            fx_vol = 0.1

        ctx = {
            "time": np.array([0.0, 1.0]),
            "r": np.array([[0.02, 0.02]]),
            "FX": np.array([[1.20, 1.20]]),
            "S": np.array([[4000.0, 4000.0]]),
            "df": np.array([[1.0, np.exp(-0.02)]]),
            "md": MockMD()
        }

        fwd = FXForward("f", notional_foreign=100000.0, strike=1.10, maturity=1.0)
        v = fwd.value(0, ctx)[0]
        self.assertTrue(v > 0.0)

    def test_option_payoff_nonnegative(self):
        class MockMD:
            eq_vol = 0.2
            fx_vol = 0.1

        ctx = {
            "time": np.array([2.0]),
            "r": np.array([[0.02]]),
            "S": np.array([[4200.0]]),
            "FX": np.array([[1.1]]),
            "df": np.array([[1.0]]),
            "md": MockMD()
        }

        opt = EuropeanOption("o", "S", strike=4100.0, maturity=2.0, opt_type="call")
        payoff = opt.value(0, ctx)[0]
        self.assertTrue(payoff >= 0.0)

if __name__ == "__main__":
    unittest.main()
"""

# 8) README + requirements
readme_md = r"""# Cross-Asset XVA & Exposure Engine (v3, simple)

A runnable, beginner-friendly Monte Carlo engine that demonstrates how front-office exposure analytics connect to XVA.

## What it covers
- Cross-asset joint simulation: Rates (Hull-White short rate), Equity (GBM), FX (GBM) with correlation + antithetic variance reduction
- OTC instruments: IRS, Equity European Option, FX Forward, simplified XCCY swap proxy
- Exposure: MtM cube, netting sets, CSA collateral (Threshold + MTA + call frequency + MPOR lag)
- Metrics: EPE / PFE (95%)
- XVA: CVA, FVA, MVA proxy (IM proxy funded over time)
- Stress testing: base vs stressed scenario (rates/vol/credit hazard)

## Install
bash
cd xva_engine_v3
pip install -r requirements.txt
python main.py"""

req_txt = """numpy pandas matplotlib scipy pandas_datareader requests """

#Execution Loop
base_dir = "xva_pricing_engine"

files = { f"{base_dir}/src/init.py": "", f"{base_dir}/src/market_data.py": market_data_py, f"{base_dir}/src/engine.py": engine_py, f"{base_dir}/src/instruments.py": instruments_py, f"{base_dir}/src/exposure.py": exposure_py, f"{base_dir}/src/xva.py": xva_py, f"{base_dir}/main.py": main_py, f"{base_dir}/tests/init.py": "", f"{base_dir}/tests/test_basics.py": tests_py, f"{base_dir}/README.md": readme_md, f"{base_dir}/requirements.txt": req_txt, }

print(f"Generating XVA Engine V3 in '{base_dir}'...") 
for path, content in files.items(): 
    create_file(path, content)

print("\nGeneration complete. Run 'python main.py' inside the folder.")
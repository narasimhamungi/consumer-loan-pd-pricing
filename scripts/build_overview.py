"""Build the one-page overview (docs/overview.pdf, docs/overview.png) from outputs/.

Every number on the page is read from outputs/metrics.json and the CSVs beside it, which
`creditlab run` writes. Run that first.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from _page import BLUE, INK2, M, ORANGE, W, Page

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPO_URL = "github.com/narasimhamungi/consumer-loan-pd-pricing"


def main() -> None:
    m = json.loads((OUT / "metrics.json").read_text())
    if m["synthetic"]:
        raise SystemExit("outputs/ are from the synthetic run; run `creditlab run` on the real file first")
    opt = pd.read_csv(OUT / "optimal_pricing.csv")
    sens = pd.DataFrame(m["price_sensitivity"])
    app = pd.DataFrame(m["appetite_stress"])
    grid = pd.DataFrame(m["pricing"]["grid"]).T.reset_index(names="band")
    sp = m["data"]["split"]
    gbm, sc = m["models"]["gbm"]["test"], m["models"]["scorecard"]["test"]
    diff, lgd, port = m["auc_difference_gbm_minus_scorecard"], m["lgd"], m["funnel"]["portfolio"]
    iv = sorted(m["features"]["information_value"].items(), key=lambda kv: -kv[1])

    p = Page("Consumer loan PD model and risk-based pricing",
             f"Consumer-loan credit risk from origination data to price, on {m['data']['rows_staged']:,} Lending Club loans: "
             "a 12-month probability-of-default model (a weight-of-evidence scorecard against gradient boosting) validated "
             "out of time, expected loss with LGD from the data, a risk-based APR grid, and a take-up funnel that sets each "
             "band's price to maximise profit within a loss appetite.")
    y = p.flow([f"Loans split by date:\ntrain {sp['train']['from'][:4]}-{sp['train']['to'][:4]},\ntest {sp['test']['from'][:4]}",
                "PD: scorecard vs\ngradient boosting", "Calibrate on the\nvalidation year", "LGD from charged-\noff loans",
                "Cost-plus APR\nby risk band", "Price per band to\nmaximise profit\nwithin appetite"], p.y0)
    y = p.tiles([(f"{gbm['auc']:.3f} vs {sc['auc']:.3f}", f"out-of-time AUC, boosting vs\nscorecard ({sp['test']['loans']:,} loans)"),
                 (f"{lgd['used']:.1%}", f"LGD measured on {lgd['empirical_train']['loans']:,}\ncharged-off loans"),
                 (f"${port['profit'] / 1e6:,.1f}m", "expected profit a year\nat the optimal prices"),
                 (f"${sens['profit'].max() / 1e6:,.0f}m-{sens['profit'].min() / 1e6:,.0f}m",
                  "profit range as the assumed\nprice sensitivity moves 0.5x-2x")], y + 5)

    # chart 1: optimal APR vs market
    a1 = p.chart(M + 8, y + 13, 78, 40, "Optimal APR by band vs Lending Club's median rate (%)")
    x = range(len(opt))
    a1.bar([i - 0.2 for i in x], opt["apr"] * 100, width=0.38, color=BLUE, label="optimal APR")
    a1.bar([i + 0.2 for i in x], opt["market_rate"] * 100, width=0.38, color=ORANGE, label="Lending Club median")
    a1.set_xticks(list(x), opt["band"])
    a1.legend(fontsize=6.1, frameon=False, loc="upper left")

    # chart 2: predicted vs observed PD by band
    a2 = p.chart(118, y + 13, W - M - 118, 40, "Out of time: predicted PD vs observed default (%)")
    gx = range(len(grid))
    a2.bar([i - 0.2 for i in gx], grid["mean_pd"].astype(float) * 100, width=0.38, color=BLUE, label="predicted PD")
    a2.bar([i + 0.2 for i in gx], grid["observed_default_rate"].astype(float) * 100, width=0.38, color=ORANGE,
           label=f"observed, {sp['test']['from'][:4]}")
    a2.set_xticks(list(gx), grid["band"])
    a2.legend(fontsize=6.1, frameon=False, loc="upper left")

    # chart 3: profit vs price sensitivity
    y2 = y + 13 + 40 + 15
    a3 = p.chart(M + 8, y2, 78, 38, "Profit depends on the assumed price sensitivity ($m)")
    bars = a3.bar([f"{v:g}x" for v in sens["multiplier"]], sens["profit"] / 1e6, color=BLUE, width=0.55)
    for b in bars:
        a3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=6.2)
    a3.set_xlabel("price sensitivity, multiple of the base assumption", fontsize=6.2)
    a3.set_ylim(0, sens["profit"].max() / 1e6 * 1.18)

    # chart 4: tightening the loss appetite
    a4 = p.chart(118, y2, W - M - 118, 38, "Tighter loss appetite: profit and bands approved")
    bars = a4.bar([f"{v:.1%}" for v in app["appetite"]], app["profit"] / 1e6, color=BLUE, width=0.55)
    for b, (_, r) in zip(bars, app.iterrows()):
        a4.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{r['approved_bands']}", ha="center", fontsize=5.8,
                color=INK2)
    a4.set_xlabel("maximum expected loss, % of balance", fontsize=6.2)
    a4.set_ylabel("$m", fontsize=6.2)
    a4.set_ylim(0, app["profit"].max() / 1e6 * 1.2)
    y3 = y2 + 38 + 11

    worst = opt.sort_values("band").iloc[-1]
    ab = m["funnel"]["approved_bands"]
    bands_txt = f"all {len(ab)} bands" if len(ab) == len(opt) else "bands " + ", ".join(ab)
    p.heading("What the results say", M, y3, size=9.5)
    end = p.bullets([
        f"Gradient boosting beats the scorecard out of time and the gap is not noise: AUC {gbm['auc']:.3f} against "
        f"{sc['auc']:.3f}, a gain of {diff['difference']:+.4f} with a 95% bootstrap interval of {diff['low']:+.4f} to "
        f"{diff['high']:+.4f}. Recalibrated on {sp['valid']['from'][:4]}, its mean PD is {gbm['mean_pd']:.1%} against "
        f"{gbm['default_rate']:.1%} observed. The strongest single driver is {iv[0][0].upper()} (information value {iv[0][1]:.3f}).",
        f"LGD comes from the data: {lgd['used']:.1%} of the balance on charged-off loans, after recoveries net of fees, "
        f"instead of the {lgd['assumption']:.0%} it replaced.",
        f"The optimal policy approves {bands_txt} at {opt['apr'].min():.1%} to "
        f"{opt['apr'].max():.1%}, with expected loss of {port['el_rate']:.1%} of balance against a "
        f"{m['funnel']['assumptions']['max_portfolio_el']:.0%} appetite. In band {worst['band']} take-up falls to "
        f"{worst['take_up']:.1%}.",
        "Profit rests on an assumption the data cannot supply: the file holds booked loans only, so take-up cannot be "
        "estimated from it. Only a price test on live applications would pin it down.",
    ], y3 + 6.5, width=130, size=7.2)
    p.footer(f"Data: Lending Club accepted loans, file snapshot {m['data']['data_end']} (CC0). Take-up, price sensitivity, "
             "adverse selection, cost of funds, operating cost and the loss appetite are assumptions in config/settings.yml. "
             f"The data ends in 2018. Built by scripts/build_overview.py from outputs/. {REPO_URL}", end)
    p.save(ROOT / "docs")


if __name__ == "__main__":
    main()

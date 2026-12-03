"""Market health from the screens (Ross Haber): do leader counts beat SPY vs its 200-day?

Usage: python research/big_movers/healthgauge.py DATA_DIR SNAPSHOTS_PARQUET RECENT_SNAPSHOTS_PARQUET OUT_DIR
(SNAPSHOTS from features.py with STEP=2; RECENT from features.py with STEP=2,
FIRST_SNAPSHOT=2026-05-01, SNAP_TO_END=1, used for today's gauge state.)

Haber: "The screens tell me about the market's health before the index does"
and "when the watchlist dries up, so does my buying". Date-level gauges,
built only from data known on the snapshot date:
  lead_rising     share of tradable stocks passing the leader screen is
                  higher than 10 sessions earlier
  lead_above_med  that share is above its median of the previous ~6 months
                  (60 snapshots)
  lp_above_med    same for launchpads with RS 80+ (launchpads.py definition)
  style_working   leaders bought 10-20 sessions ago made more 3-ADR runs up
                  than down by today ("is my style working", the realized
                  result of your last trades)
plus each gauge combined with SPY above its 200-day.
Evaluated like marketfilter.py: edge = 3-ADR runs up minus down within 10
sessions, gate open vs closed, for (a) the candidate screen and (b) all
leaders, on all days and on SPY-above-200 days only (does the gauge add
anything beyond the user's rule?). Train 2021-24 / test 2025-26, block
bootstrap over dates.
Writes healthgauge.json (+ healthgauge_now.json, healthgauge_series.json).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marketfilter import bootstrap, gates, outcomes, screen, stats  # noqa: E402
from launchpads import ma_frames  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
TRAIN_END = "2024-12-31"
COLS = ["date", "ticker", "close_adj", "price", "dollar_vol_50_m", "adr_20", "rs_rating", "pct_from_52w_high",
        "above_50", "sma50_rising", "dots_20", "ep9m_20", "si_pct_shares_approx"]
LABELS = {
    "spy200": "SPY above 200-day (your rule, reference)",
    "lead_rising": "Leader count rising (vs 10 sessions ago)",
    "lead_above_med": "Leader count above its 6-month median",
    "lp_above_med": "Launchpad count (RS 80+) above its 6-month median",
    "style_working": "Style working: leaders of 2-4 weeks ago net positive",
    "spy200_lead_rising": "SPY above 200-day + leader count rising",
    "spy200_lead_above_med": "SPY above 200-day + leader count above median",
    "spy200_style_working": "SPY above 200-day + style working",
}


def leader_mask(d):
    return ((d.rs_rating >= 90) & (d.dots_20 >= 1) & (d.pct_from_52w_high >= -0.15)
            & (d.above_50 == 1) & (d.sma50_rising == 1)).fillna(False)


def launchpad_mask(data_dir, t):
    m = ma_frames(data_dir, t.ticker.unique(), pd.DatetimeIndex(np.sort(t.date.unique())))
    x = t[["date", "ticker", "close_adj", "adr_20", "rs_rating"]].merge(m, on=["date", "ticker"], how="left")
    adr = x.adr_20 / 100
    lp = ((x.spread / adr <= 1) & (x.spread <= 0.5 * x.spread_prev) & ((x.close_adj / x.top - 1) / adr >= -0.5)
          & (x.close_adj > x.s150) & x.rise10.astype(bool) & x.rise21.astype(bool)
          & x.flat50.astype(bool) & x.flat150.astype(bool)).fillna(False)
    return (lp & (x.rs_rating >= 80)).to_numpy()


def evaluate(d, g, names, universe, cond):
    boot = bootstrap(d, g[names])
    rows = []
    for order, name in enumerate(names):
        for period, mask in [("train", d.date <= TRAIN_END), ("test", d.date > TRAIN_END), ("all", d.date.notna())]:
            x = d[mask]
            on, off = stats(x[x[name] == True]), stats(x[x[name] == False])  # noqa: E712
            days = g.loc[g.index.isin(x.date.unique()), name]
            rows.append({"key": f"{universe}_{cond}_{name}_{period}", "universe": universe, "cond": cond,
                         "gate": name, "label": LABELS[name], "order": order, "period": period,
                         "share_days_open": float(days.mean()) if len(days) else None,
                         **{f"on_{k}": v for k, v in on.items()}, **{f"off_{k}": v for k, v in off.items()},
                         "edge_gain": (on["edge"] - off["edge"]) if on["edge"] is not None and off["edge"] is not None else None,
                         **(boot[name] if period == "all" else {})})
    return rows


def main(data_dir, snaps_path, recent_path, out_dir):
    hist = pd.read_parquet(snaps_path, columns=COLS)
    rec = pd.read_parquet(recent_path, columns=COLS)
    hist["date"] = hist.date.astype("datetime64[ns]")
    rec["date"] = rec.date.astype("datetime64[ns]")
    s = pd.concat([hist[hist.date < rec.date.min()], rec], ignore_index=True)
    del hist, rec
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)].copy()
    t["leader"] = leader_mask(t)
    t["lp80"] = launchpad_mask(data_dir, t)
    t["scr"] = screen(t)
    out = outcomes(data_dir, t)
    t = t.merge(out, on=["date", "ticker"], how="left")
    adr = t.adr_20 / 100
    t["tu"] = (t.up >= 3 * adr).astype(float).where(t.up.notna())
    t["td"] = (t.down <= -3 * adr).astype(float).where(t.down.notna())

    per = t.groupby("date").agg(n=("ticker", "size"), lead=("leader", "sum"), lp=("lp80", "sum"))
    lt = t[t.leader & t.tu.notna()].groupby("date").agg(ln=("tu", "size"), ltu=("tu", "sum"), ltd=("td", "sum"))
    per = per.join(lt)
    per["lead_share"] = per.lead / per.n
    per["lp_share"] = per.lp / per.n
    # Realized result of leaders bought 10-20 sessions ago (snapshot lags 5..9 = 10..18 sessions; each
    # window has closed by today).
    num = sum(per.ltu.shift(k) - per.ltd.shift(k) for k in range(5, 10))
    den = sum(per.ln.shift(k) for k in range(5, 10))
    per["style"] = num / den
    mkt, _ = gates(data_dir, pd.read_parquet(f"{data_dir}/universe.parquet").ticker)
    per = per.join(mkt[["spy200"]], how="left")
    g = pd.DataFrame(index=per.index)
    g["spy200"] = per.spy200.astype(bool)
    g["lead_rising"] = per.lead_share > per.lead_share.shift(5)
    g["lead_above_med"] = per.lead_share > per.lead_share.rolling(60, min_periods=20).median().shift(1)
    g["lp_above_med"] = per.lp_share > per.lp_share.rolling(60, min_periods=20).median().shift(1)
    g["style_working"] = per["style"] > 0
    g["spy200_lead_rising"] = g.spy200 & g.lead_rising
    g["spy200_lead_above_med"] = g.spy200 & g.lead_above_med
    g["spy200_style_working"] = g.spy200 & g.style_working

    ev = t[t.tu.notna() & t.td.notna()].copy()
    ev["h10"] = (ev.up >= 0.10).astype(float)
    ev = ev.join(g, on="date")
    ev = ev[ev.date >= "2022-01-01"]           # gauges need ~6 months of history
    names_all = list(g.columns)
    names_cond = ["lead_rising", "lead_above_med", "lp_above_med", "style_working"]
    rows = []
    for universe, um in (("screen", ev.scr), ("leaders", ev.leader)):
        d = ev[um]
        rows += evaluate(d, g, names_all, universe, "all")
        rows += evaluate(d[d.spy200], g, names_cond, universe, "spy200")

    meta = [{"label": "healthgauge.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots every 2 sessions (features.py STEP=2, plus recent snapshots to 2026-12-02) + research-data, built 2026-12-03"},
            {"label": "Note", "value": "edge = share of 3-ADR runs up minus runs down within 10 sessions. cond 'spy200' = only days with SPY above "
                                       "its 200-day: does the gauge add anything beyond the user's rule? Evaluation from 2022-01."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "healthgauge.json"), "w"))
    ser = per[["n", "lead", "lead_share", "lp", "lp_share", "style", "spy200"]].join(g.drop(columns="spy200")).reset_index()
    ser["date"] = ser.date.dt.strftime("%Y-%m-%d")
    json.dump({"rows": json.loads(ser.to_json(orient="records", double_precision=4)), "meta": meta[:2]},
              open(os.path.join(out_dir, "healthgauge_series.json"), "w"))
    last = ser.iloc[-1].to_dict()
    json.dump({"rows": [last], "meta": meta[:2]}, open(os.path.join(out_dir, "healthgauge_now.json"), "w"))
    pd.set_option("display.width", 250)
    r = pd.DataFrame(rows)
    print(r[["universe", "cond", "gate", "period", "share_days_open", "on_n", "on_dates", "on_edge", "off_edge", "edge_gain",
             "gain_lo", "gain_hi"]].round(3).to_string(index=False))
    print(ser.tail(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])

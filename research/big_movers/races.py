"""Which comes first? Barrier races for every signal in the study, no fixed % stop.

Usage: python research/big_movers/races.py DATA_DIR SNAPSHOTS_PARQUET OUT_DIR
(SNAPSHOTS from features.py with STEP=2.)

Entry at the signal-day close. Two races over the next 20 sessions, barriers
in ADR20 units of the stock itself:
  symmetric   +3 ADR vs -3 ADR
  2:1         +4 ADR vs -2 ADR
A day that touches both barriers counts as a loss (conservative, daily bars).
No barrier within 20 sessions = timeout, scored at the day-20 close.
Per signal: win / loss / timeout rates, odds = win / (win + loss), and the
average result in ADR (win = +barrier, loss = -barrier, timeout = actual).
Each is compared with volatility-matched tradable stocks (20 ADR quantiles x
5 price bands): lift = actual wins / expected wins; EV gain = actual average
minus expected. Train 2021-24 / test 2025-26, ticker bootstrap.
Signals come from the earlier scripts (candidates.py screen, pullbacks.py,
launchpads.py, breakouts.py, healthgauge.py), same definitions.
Writes races.json.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breakouts import signal_frames  # noqa: E402
from launchpads import ma_frames  # noqa: E402
from marketfilter import screen  # noqa: E402
from groups import group_scores  # noqa: E402

CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
TRAIN_END = "2024-12-31"
DAYS = 20
RACES = {"sym": (3, 3), "r21": (4, 2)}
COLS = ["date", "ticker", "price", "dollar_vol_50_m", "adr_20", "rs_rating", "pct_from_52w_high", "above_50",
        "sma50_rising", "dots_20", "ep9m_20", "ep_rel_20", "si_pct_shares_approx", "vol_ratio_5_50", "listed_bars",
        "spy_above_200", "ret_1m", "ret_3m", "ret_6m", "industry", "sector"]
EXTRA_PRINT = os.environ.get("RACES_PRINT_GROUPS") == "1"


def race(pos, col, entry, adr, A, up_k, dn_k):
    n = len(pos)
    res = np.full(n, np.nan)
    state = np.zeros(n, np.int8)            # 0 open, 1 win, -1 loss
    ok = (pos + DAYS < len(A["index"])) & (col >= 0) & np.isfinite(entry) & np.isfinite(adr) & (adr > 0)
    idx = np.where(ok)[0]
    p, c, e, a = pos[idx], col[idx], entry[idx], adr[idx]
    up, dn = e * (1 + up_k * a), e * (1 - dn_k * a)
    st = np.zeros(len(idx), np.int8)
    for k in range(1, DAYS + 1):
        hi, lo = A["h"][p + k, c], A["l"][p + k, c]
        open_ = st == 0
        loss = open_ & (lo <= dn)
        win = open_ & ~loss & (hi >= up)
        st[loss], st[win] = -1, 1
    last = A["c"][p + DAYS, c]
    r = np.where(st == 1, up_k, np.where(st == -1, -dn_k, (last / e - 1) / a))
    res[idx], state[idx] = r, st
    state = state.astype(float)
    state[~ok] = np.nan
    return state, res


def main(data_dir, snaps_path, out_dir):
    s = pd.read_parquet(snaps_path, columns=COLS)
    s["date"] = s.date.astype("datetime64[ns]")
    for gcol in ("industry", "sector"):      # same group ranking as groups.py (all stocks, 5+ members)
        s = s.merge(group_scores(s, gcol).drop(columns="n_groups"), on=["date", gcol], how="left")
    # Variant: industries ranked on liquid members only (price >= $3, $3M a day), 5+ liquid members.
    # Big groups full of illiquid micro-caps (Biotechnology) no longer get dragged down by them.
    liq = group_scores(s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)], "industry")
    s = s.merge(liq[["date", "industry", "industry_rank"]].rename(columns={"industry_rank": "industry_rank_liq"}),
                on=["date", "industry"], how="left")
    t = s[(s.price >= 3) & (s.dollar_vol_50_m >= 3)].copy().reset_index(drop=True)
    del s
    dates = pd.DatetimeIndex(np.sort(t.date.unique()))
    sig, A = signal_frames(data_dir, t.ticker.unique(), dates)
    t = t.merge(sig, on=["date", "ticker"], how="left")
    del sig
    ema = pd.DataFrame(A["c"], index=A["index"], columns=A["cols"]).ewm(span=21, adjust=False, min_periods=21).mean()
    e21 = ema.reindex(dates).stack(future_stack=True).rename("ema21").reset_index()
    e21.columns = ["date", "ticker", "ema21"]
    e21["date"] = e21.date.astype("datetime64[ns]")
    t = t.merge(e21, on=["date", "ticker"], how="left")
    del ema, e21
    m = ma_frames(data_dir, t.ticker.unique(), dates)
    t = t.merge(m, on=["date", "ticker"], how="left")
    del m
    for c in ["bo", "bo_nv", "pb", "ep"]:
        t[c] = t[c].fillna(False).astype(bool)
    adr = (t.adr_20 / 100).to_numpy()
    pos = A["index"].searchsorted(t.date.to_numpy())
    col = A["cols"].get_indexer(t.ticker)
    entry = t.close_d.to_numpy()
    t["adr_q"] = pd.qcut(t.adr_20, 20, labels=False, duplicates="drop")
    t["px_b"] = pd.cut(t.price, [0, 5, 10, 20, 50, np.inf], labels=False)
    for name, (uk, dk) in RACES.items():
        st, r = race(pos, col, entry, adr, A, uk, dk)
        t[f"{name}_win"] = (st == 1).astype(float)
        t[f"{name}_loss"] = (st == -1).astype(float)
        t[f"{name}_r"] = r
        t.loc[np.isnan(st), [f"{name}_win", f"{name}_loss"]] = np.nan
    t = t.dropna(subset=["sym_r", "r21_r"])
    cell = t.groupby(["adr_q", "px_b"])
    for name in RACES:
        for k in ("win", "loss", "r"):
            t[f"e_{name}_{k}"] = cell[f"{name}_{k}"].transform("mean")

    # Signals (same definitions as the earlier scripts)
    rs80 = t.rs_rating >= 80
    up = t.spy_above_200 == 1
    hi = t.pct_from_52w_high
    a = t.adr_20 / 100
    leader = ((t.rs_rating >= 90) & (t.dots_20 >= 1) & (hi >= -0.15) & (t.above_50 == 1) & (t.sma50_rising == 1))
    ep9 = t.ep9m_20 >= 1
    short = (t.si_pct_shares_approx >= 0.10)
    d21 = (t.close_d / t.ema21 - 1) / a
    near = d21.abs() <= 1
    dry = t.vol_ratio_5_50 < 0.7
    lp = ((t.spread / a <= 1) & (t.spread <= 0.5 * t.spread_prev) & ((t.close_d / t.top - 1) / a >= -0.5)
          & (t.close_d > t.s150) & t.rise10.fillna(False).astype(bool) & t.rise21.fillna(False).astype(bool)
          & t.flat50.fillna(False).astype(bool) & t.flat150.fillna(False).astype(bool))
    lp_tight = lp & (t.spread / a <= 0.5)
    share = t.assign(L=leader).groupby("date").L.mean()
    above_med = (share > share.rolling(60, min_periods=20).median().shift(1)).rename("lead_hi")
    t = t.join(above_med, on="date")
    lead_hi = t.lead_hi.fillna(False).astype(bool)
    scr = screen(t) & (t.adr_20 < 10)
    young = t.listed_bars < 252

    ndates = t.date.nunique()
    rows = []

    def add(group, name, mask):
        x = t[mask.fillna(False).to_numpy()]
        if len(x) < 150:
            return
        row = {"key": re.sub(r"[^a-z0-9]+", "_", f"{group} {name}".lower().replace("+", " plus ")).strip("_"),
               "order": len(rows), "group": group, "trait": name, "n": int(len(x)),
               "tickers": int(x.ticker.nunique()), "per_day": float(len(x) / ndates)}
        for rn in RACES:
            w, l, r = x[f"{rn}_win"], x[f"{rn}_loss"], x[f"{rn}_r"]
            row[f"{rn}_win"] = float(w.mean())
            row[f"{rn}_loss"] = float(l.mean())
            row[f"{rn}_odds"] = float(w.sum() / (w.sum() + l.sum()))
            row[f"{rn}_ev"] = float(r.mean())
            row[f"{rn}_ev_gain"] = float(r.mean() - x[f"e_{rn}_r"].mean())
            row[f"{rn}_win_adj"] = float(w.sum() / x[f"e_{rn}_win"].sum())
            row[f"{rn}_loss_adj"] = float(l.sum() / x[f"e_{rn}_loss"].sum())
            for period, pm in (("train", x.date <= TRAIN_END), ("test", x.date > TRAIN_END)):
                y = x[pm]
                row[f"{rn}_ev_gain_{period}"] = float(y[f"{rn}_r"].mean() - y[f"e_{rn}_r"].mean()) if len(y) > 50 else None
                row[f"{rn}_win_adj_{period}"] = float(y[f"{rn}_win"].sum() / y[f"e_{rn}_win"].sum()) if len(y) > 50 else None
            g = x.assign(d=x[f"{rn}_r"] - x[f"e_{rn}_r"]).groupby("ticker").d.agg(["sum", "size"]).to_numpy()
            rng = np.random.default_rng(11)
            b = [(lambda s_: s_[:, 0].sum() / s_[:, 1].sum())(g[rng.integers(0, len(g), len(g))]) for _ in range(400)]
            row[f"{rn}_ev_gain_lo"], row[f"{rn}_ev_gain_hi"] = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
            if rn == "sym":   # ratios for the chart: first to +3 ADR / first to -3 ADR vs control, with intervals
                q = x.groupby("ticker")[["sym_win", "e_sym_win", "sym_loss", "e_sym_loss"]].sum().to_numpy()
                bb = np.array([q[rng.integers(0, len(q), len(q))].sum(0) for _ in range(400)])
                row["first_up_adj"], row["first_down_adj"] = row["sym_win_adj"], row["sym_loss_adj"]
                row["first_up_lo"], row["first_up_hi"] = np.percentile(bb[:, 0] / bb[:, 1], [2.5, 97.5]).tolist()
                row["first_down_lo"], row["first_down_hi"] = np.percentile(bb[:, 2] / bb[:, 3], [2.5, 97.5]).tolist()
        rows.append(row)

    add("Baseline", "All tradable stocks", t.price > 0)
    add("Baseline", "RS 80+ stocks", rs80)
    add("Market", "Leaders, SPY below 200-day", leader & ~up)
    add("Market", "Leaders, SPY above 200-day", leader & up)
    add("Market", "Leaders, SPY above 200-day + leader count above median", leader & up & lead_hi)
    add("Stock traits", "Candidate screen (leader + 9M EP, or short 10%+ RS 50+)", scr)
    add("Stock traits", "Candidate screen, SPY above 200 + leader count above median", scr & up & lead_hi)
    add("Stock traits", "Leader + 9M EP", leader & ep9)
    eprel = t.ep_rel_20 >= 1
    mk = up & lead_hi
    add("EP type", "Leader, no EP of either kind", leader & ~ep9 & ~eprel)
    add("EP type", "Leader + 9M EP", leader & ep9)
    add("EP type", "Leader + relative EP (+4%, 3x avg volume)", leader & eprel)
    add("EP type", "Leader + relative EP only (no 9M EP)", leader & eprel & ~ep9)
    add("EP type", "Leader + 9M EP only (no relative EP)", leader & ep9 & ~eprel)
    add("EP type", "Leader + either EP", leader & (ep9 | eprel))
    add("EP type", "Leader + 9M EP, good market", leader & ep9 & mk)
    add("EP type", "Leader + relative EP only, good market", leader & eprel & ~ep9 & mk)
    add("EP type", "Leader + either EP, good market", leader & (ep9 | eprel) & mk)
    add("EP type", "Leader + relative EP only, price $20+", leader & eprel & ~ep9 & (t.price >= 20))
    shares_m = t.dollar_vol_50_m / t.price      # average shares a day, millions (approximate)
    add("EP type", "Leader, no EP, avg volume 3M+ shares", leader & ~ep9 & ~eprel & (shares_m >= 3))
    add("EP type", "Leader, no EP, avg volume under 1M shares", leader & ~ep9 & ~eprel & (shares_m < 1))
    add("EP type", "Leader + relative EP only, avg volume 3M+ shares", leader & eprel & ~ep9 & (shares_m >= 3))
    add("EP type", "Leader + relative EP only, avg volume under 1M shares", leader & eprel & ~ep9 & (shares_m < 1))
    add("EP type", "Leader + relative EP only, avg $ volume $20M+", leader & eprel & ~ep9 & (t.dollar_vol_50_m >= 20))
    add("Stock traits", "Short 10%+ of shares, RS 50+", short & (t.rs_rating >= 50))
    add("Stock traits", "Young stocks (under 1 year listed)", young)
    add("Entry type", "Breakout on volume, RS 80+", t.bo & rs80 & (hi >= -0.15))
    add("Entry type", "Breakout without volume, RS 80+", t.bo_nv & ~t.bo & rs80 & (hi >= -0.15))
    add("Entry type", "Pullback to 21 EMA on dry-up, RS 80+", t.pb & rs80)
    add("Entry type", "Early pivot 25-50% off high, RS 80+", t.ep & rs80 & hi.between(-0.50, -0.25))
    add("Entry type", "Early pivot 25-50% off high, RS 50-80", t.ep & t.rs_rating.between(50, 80, inclusive="left") & hi.between(-0.50, -0.25))
    add("Entry zone (leaders)", "Slight undercut of 21 EMA (0-1 ADR below)", leader & d21.between(-1, 0, inclusive="left"))
    add("Entry zone (leaders)", "Just above 21 EMA (0-1 ADR)", leader & d21.between(0, 1))
    add("Entry zone (leaders)", "Middle zone (1-3 ADR above)", leader & d21.between(1, 3, inclusive="right"))
    add("Entry zone (leaders)", "Extended (3+ ADR above)", leader & (d21 > 3))
    add("Entry zone (leaders)", "Near 21 EMA + volume dry-up", leader & near & dry)
    add("Launchpad", "Launchpad (bunch within 1 ADR)", lp)
    add("Launchpad", "Launchpad, bunch within 0.5 ADR", lp_tight)
    add("Launchpad", "Launchpad 30-50% off high", lp & hi.between(-0.50, -0.30, inclusive="left"))
    add("Launchpad", "Launchpad, RS 80+, ADR under 7%, SPY above 200", lp & rs80 & (t.adr_20 < 7) & up)
    ir, sr = t.industry_rank, t.sector_rank
    top_i, bot_i, mid_i = ir >= 0.8, ir <= 0.2, ir.between(0.2, 0.8, inclusive="neither")
    add("Group rank", "Top 20% industry", top_i)
    add("Group rank", "Middle industries", mid_i)
    add("Group rank", "Bottom 20% industry", bot_i)
    add("Group rank", "Top 3 sectors", sr >= 0.75)
    add("Group rank", "Bottom 3 sectors", sr <= 0.25)
    add("Group rank", "Industry rank up 30+ points in 20 sessions", t.industry_rank_chg >= 0.3)
    add("Group rank", "Industry breadth: 30%+ of members RS 80+", t.industry_breadth >= 0.3)
    add("Group rank + stock", "RS 90+, top 20% industry", (t.rs_rating >= 90) & top_i)
    add("Group rank + stock", "RS 90+, middle industries", (t.rs_rating >= 90) & mid_i)
    add("Group rank + stock", "RS 90+, bottom 20% industry", (t.rs_rating >= 90) & bot_i)
    add("Group rank + stock", "Leader, top 20% industry, SPY above 200", leader & top_i & up)
    add("Group rank + stock", "Leader, other industries, SPY above 200", leader & ~top_i & ir.notna() & up)
    add("Group rank + stock", "Candidate screen, top 20% industry", scr & top_i)
    add("Group rank + stock", "Candidate screen, other industries", scr & ~top_i & ir.notna())
    add("Group rank + stock", "Candidate screen, top 3 sectors", scr & (sr >= 0.75))
    add("Group rank + stock", "Candidate screen, other sectors", scr & (sr < 0.75))
    il = t.industry_rank_liq
    bot_l = il <= 0.2
    add("Group rank, liquid members", "Top 20% industry (liquid members)", il >= 0.8)
    add("Group rank, liquid members", "Bottom 20% industry (liquid members)", bot_l)
    add("Group rank, liquid members", "RS 90+, bottom 20% industry (liquid members)", (t.rs_rating >= 90) & bot_l)
    add("Group rank, liquid members", "Leader, bottom 20% industry (liquid members)", leader & bot_l)
    add("Group rank, liquid members", "Candidate screen, bottom 20% industry (all members)", scr & bot_i)
    add("Group rank, liquid members", "Candidate screen, bottom 20% industry (liquid members)", scr & bot_l)
    add("Group rank, liquid members", "Candidate screen, not bottom 20% (all members)", scr & ~bot_i & ir.notna())
    add("Group rank, liquid members", "Candidate screen, not bottom 20% (liquid members)", scr & ~bot_l & il.notna())
    add("Group rank, liquid members", "Candidate screen, bottom 20% by all members only", scr & bot_i & ~bot_l & il.notna())
    if EXTRA_PRINT:
        bio = t[t.industry == "Biotechnology"].groupby("date")[["industry_rank", "industry_rank_liq"]].first()
        print("Biotech days in bottom 20%: all members", round(float((bio.industry_rank <= 0.2).mean()), 3),
              "liquid members", round(float((bio.industry_rank_liq <= 0.2).mean()), 3))
        dd = t.groupby("date")[["industry_rank", "industry_rank_liq"]].corr().xs("industry_rank", level=1).industry_rank_liq
        print("Rank correlation all vs liquid (median over dates)", round(float(dd.median()), 3))

    base = rows[0]
    for row in rows:      # period gains relative to all tradable stocks in the same period (removes the market's own drift)
        for rn in RACES:
            for period in ("train", "test"):
                v = row.get(f"{rn}_ev_gain_{period}")
                row[f"{rn}_ev_rel_{period}"] = None if v is None else v - base[f"{rn}_ev_gain_{period}"]
    meta = [{"label": "races.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "snapshots every 2 sessions (features.py STEP=2) + research-data prices, built 2026-12-03"},
            {"label": "Note", "value": "sym = +3 ADR vs -3 ADR, r21 = +4 ADR vs -2 ADR, within 20 sessions, entry at the signal close; "
                                       "a day touching both = loss. ev = average result in ADR; ev_gain = minus volatility-matched expectation."}]
    json.dump({"rows": json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=4)), "meta": meta},
              open(os.path.join(out_dir, "races.json"), "w"))
    pd.set_option("display.width", 320)
    cols = ["trait", "n", "per_day", "sym_win", "sym_loss", "sym_odds", "sym_ev", "sym_ev_gain", "sym_ev_gain_lo",
            "sym_ev_gain_hi", "sym_ev_gain_train", "sym_ev_gain_test", "r21_win", "r21_loss", "r21_odds", "r21_ev",
            "r21_ev_gain", "r21_ev_gain_lo", "r21_ev_gain_hi", "r21_ev_gain_train", "r21_ev_gain_test"]
    print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])

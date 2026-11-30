"""Fiji's 1997/98 drought: return periods of rainfall (long gauge records), vegetation (FAO ASIS) and the cane harvest.

usage: fj_1997.py SP OUT_DIR
  SP      work dir; downloads go to SP/data/{ghcnm,veg,faostat}/ (kept when already there)
  OUT_DIR where fiji_1997.json goes (deep_dives/data/pacific)

Sources, all public, no login:
  - GHCN-Monthly v4 precipitation (NOAA NCEI), one file per station: every Fiji station whose record starts before
    1960 and covers 1997/98, plus Nausori, Labasa and Lautoka (shorter records already used on the page).
  - FAO ASIS dekadal Vegetation Health Index and NDVI by division (FAO GIEWS Earth Observation), from 1984.
  - FAOSTAT crop production, Oceania bulk file: Fiji sugar cane.

Rules (the same for every station and every year):
  - Three windows: November-April (the wet season, as on the rest of the page), May-October (the dry season that
    follows) and the twelve months September-August, the period OCHA's situation report of 16 December 1998 gives
    for the drought (September 1997 to August 1998). November-October was tried first, before that report was
    read; its ranks are kept in the output (`alt_NO`) so the page can say how far the two differ.
  - A month counts when GHCN-Monthly flags at most two missing days (blank, A or B); a season needs all its months.
    The flag exists only for months built from daily reports (mostly 1980 onwards; Nadi from 1961); earlier months
    come from monthly collections and cannot be screened. The rule drops Nadi's seasons that include 1979 (the
    daily source has 3-5 missing days in several months and totals far below the GPCC analysis for the same cell)
    and Labasa's 2014/15.
  - Percentages are of the station's own 1991-2020 mean for the window (at least 10 seasons; the count is kept as n_clim).
  - Rank 1 = driest (or lowest index); return period = (n + 1) / rank (Weibull).
  - Vegetation: a season needs all 18 dekads. Ranks use the seasons that end by December 2006 only: FAO's series
    comes from NOAA-AVHRR for 1984-2006 and from MetOp-AVHRR from 2007 (FAO's ASIS description), and it is higher in
    every division from 2007
    (the script stops if that step is no longer there). Later seasons, up to April 2021 (the last month FAO reports
    for all four divisions), are kept for the chart and not ranked.
"""
import io
import json
import os
import sys
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import requests

SP = sys.argv[1].rstrip("/") + "/"
OUTD = sys.argv[2].rstrip("/") + "/"
D = SP + "data/"
UA = {"User-Agent": "Mozilla/5.0"}

STATIONS = [  # GHCN id, name, division
    ("FJM00091680", "Nadi Airport", "Western"), ("FJN00077648", "Lautoka", "Western"), ("FJM00091660", "Yasawa-i-Rara", "Western"),
    ("FJM00091657", "Labasa", "Northern"), ("FJM00091652", "Udu Point", "Northern"), ("FJM00091659", "Nabouwalu", "Northern"),
    ("FJM00091690", "Suva (Laucala Bay)", "Central"), ("FJM00091683", "Nausori", "Central"),
    ("FJM00091691", "Lakeba", "Eastern"), ("FJM00091697", "Matuku", "Eastern"), ("FJM00091699", "Ono-i-Lau", "Eastern"),
    ("FJM00091650", "Rotuma", "Rotuma"),
]
WET, DRY = [11, 12, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10]
WINDOWS = {  # key: months, first month, season year of the 1997/98 drought, label
    "NA": (WET, 11, 1997, "Nov 1997–Apr 1998"),
    "MO": (DRY, 5, 1998, "May–Oct 1998"),
    "SA": (WET + DRY, 9, 1997, "Sep 1997–Aug 1998"),
}
ASIS = "https://www.fao.org/giews/earthobservation/asis/data/country/FJI/"
VEG_FILES = {"vhi": "MAP_NDVI_ANOMALY/DATA/vhi_adm1_dekad_data.csv", "ndvi": "GRAPH_NDVI_AGRI/ndvi_adm1_data.csv"}
VEG_END = "2021-04-30"
VEG_ERA_LAST = {"NA": 2005, "MO": 2006}  # last season (by its first year) that ends by December 2006
FAOSTAT = "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_Oceania.zip"
fetched = []


def fetch(url: str, path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        r = requests.get(url, timeout=300, headers=UA)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    fetched.append(date.fromtimestamp(os.path.getmtime(path)))


def season_totals(s: pd.Series, months: list[int], first: int, how: str = "sum") -> pd.Series:
    """Per-season value of a monthly (or dekadal) series; a season is labelled by the year of its first month and
    needs every month (every dekad: 3 per month)."""
    s = s.dropna()
    df = pd.DataFrame({"v": s.values, "m": s.index.month, "y": s.index.year})
    df = df[df.m.isin(months)]
    df["sy"] = np.where(df.m >= first, df.y, df.y - 1)
    per_month = 3 if how == "mean" else 1
    g = df.groupby("sy").v.agg([how, "size"])
    return g[g["size"] == len(months) * per_month][how]


def ranks_low(s: pd.Series) -> pd.Series:
    """Rank from the lowest, 1 + the number of strictly lower values (on the unrounded series)."""
    return s.rank(method="min").astype(int)


# ---- rainfall: long gauge records ----
gauges = []
for sid, name, div in STATIONS:
    path = f"{D}ghcnm/{sid}.csv"
    fetch(f"https://www.ncei.noaa.gov/data/ghcnm/v4/precipitation/access/{sid}.csv", path)
    d = pd.read_csv(path, header=None, skipinitialspace=True, dtype={5: str, 7: str, 8: str},
                    names=["id", "name", "lat", "lon", "elev", "ym", "v", "mflag", "qflag", "sflag", "sidx"])
    d = d[d.qflag.fillna("").str.strip() == ""]
    mm_all = pd.Series(np.where(d.v < 0, 0.0, d.v / 10.0), index=pd.PeriodIndex(d.ym, freq="M").to_timestamp())  # trace = -1
    mm = mm_all[d.mflag.fillna("").str.strip().isin(["", "A", "B"]).values]
    g = {"id": sid, "name": name, "div": div, "lat": float(d.lat.iloc[0]), "lon": float(d.lon.iloc[0]), "win": {}}
    for k, (months, first, yr, _lbl) in WINDOWS.items():
        s = season_totals(mm, months, first)
        clim = s.loc[1991:2020]
        if yr not in s.index or len(clim) < 10:
            raise SystemExit(f"{name} {k}: no {yr} season or a short 1991-2020 base ({len(clim)})")
        pct, rk = s / clim.mean() * 100, ranks_low(s)
        g["win"][k] = {"y0": int(s.index.min()), "y1": int(s.index.max()), "n": len(s), "n_clim": len(clim),
                       "mm": round(float(s.loc[yr])), "pct": round(float(pct.loc[yr]), 1), "rank": int(rk.loc[yr]),
                       "years": [int(y) for y in s.index], "pcts": [round(float(v), 1) for v in pct.values],
                       "ranks": [int(v) for v in rk.values],
                       "rank_unscreened": int(ranks_low(season_totals(mm_all, months, first)).loc[yr])}  # months with any number of missing days counted
    alt = season_totals(mm, WET + DRY, 11)  # November-October, the window tried first
    g["alt_NO"] = {"rank": int(ranks_low(alt).loc[1997]), "n": len(alt)}
    dry = season_totals(mm, DRY, 5)
    g["mo_1987_drier"] = bool(dry.loc[1987] < dry.loc[1998]) if 1987 in dry.index else None  # None: no complete May-October 1987
    gauges.append(g)

# ---- vegetation: FAO ASIS division averages ----
veg = {}
for idx, rel in VEG_FILES.items():
    path = f"{D}veg/{os.path.basename(rel)}"
    fetch(ASIS + rel, path)
    v = pd.read_csv(path, skipinitialspace=True, parse_dates=["Date"])
    v = v[v.Date <= VEG_END]
    for div, dd in v.groupby("Province"):
        s = dd.set_index("Date").Data.sort_index()
        for k, (months, first, yr, _lbl) in WINDOWS.items():
            if k == "SA":
                continue
            m = season_totals(s, months, first, how="mean")
            era, later = m.loc[:VEG_ERA_LAST[k]], m.loc[VEG_ERA_LAST[k] + 2 if k == "NA" else VEG_ERA_LAST[k] + 1:]
            if yr not in era.index:
                raise SystemExit(f"{div} {idx} {k}: no {yr} season")
            if k == "MO" and (later < era.mean()).sum() > 1:
                raise SystemExit(f"{div} {idx}: seasons from 2007 are no longer above the 1984-2006 mean; revisit the era split")
            rk = ranks_low(era)
            veg.setdefault(div, {}).setdefault(idx, {})[k] = {
                "n": len(era), "v": round(float(era.loc[yr]), 3), "rank": int(rk.loc[yr]), "mean": round(float(era.mean()), 3),
                "era_y1": int(era.index.max()), "years": [int(y) for y in m.index], "vals": [round(float(x), 3) for x in m.values],
                "ranks": [int(rk.loc[y]) if y in rk.index else None for y in m.index]}

# ---- sugar cane: FAOSTAT ----
zpath = D + "faostat/Production_Crops_Livestock_E_Oceania.zip"
fetch(FAOSTAT, zpath)
with zipfile.ZipFile(zpath) as z:
    f = pd.read_csv(io.BytesIO(z.read("Production_Crops_Livestock_E_Oceania.csv")), encoding="latin-1", low_memory=False)
c = f[(f.Area == "Fiji") & (f.Item == "Sugar cane")].set_index("Element")
ycols = [x for x in f.columns if x[0] == "Y" and x[1:].isdigit()]
if set(c[[x + "F" for x in ycols]].stack().unique()) != {"A"}:
    raise SystemExit("FAOSTAT cane: some figures are no longer flagged official")
t = c[ycols].T.astype(float)
t.index = [int(x[1:]) for x in ycols]
t = t.dropna(subset=["Production"])
chg = t.Production.pct_change().dropna() * 100
cane = {"years": [int(y) for y in t.index], "prod_kt": [round(float(x) / 1000) for x in t.Production],
        "yield_t_ha": [round(float(x) / 1000, 1) for x in t.Yield],
        "chg_1998": round(float(chg.loc[1998]), 1), "chg_rank": int(ranks_low(chg).loc[1998]), "chg_n": len(chg),
        "yield_rank": int(ranks_low(t.Yield).loc[1998]), "yield_n": len(t)}

out = {"fetched": max(fetched).isoformat(), "windows": {k: {"label": w[3], "year": w[2]} for k, w in WINDOWS.items()},
       "gauges": gauges, "veg": {"y1": VEG_END[:7], "div": veg}, "cane": cane}
with open(OUTD + "fiji_1997.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))

for g in gauges:
    print(f"{g['name']:20s} {g['div']:9s}", "  ".join(
        f"{k} {w['pct']:5.1f}% rank {w['rank']}/{w['n']} ({w['y0']}-) 1 in {(w['n'] + 1) / w['rank']:.1f}" for k, w in g["win"].items()),
        f" NO rank {g['alt_NO']['rank']}/{g['alt_NO']['n']}  1987 drier: {g['mo_1987_drier']}")
for div, dv in veg.items():
    print(f"{div:9s}", "  ".join(f"{i} {k} {w['v']} rank {w['rank']}/{w['n']}" for i, x in dv.items() for k, w in x.items()))
print("cane", {k: v for k, v in cane.items() if not isinstance(v, list)})

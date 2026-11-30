"""Fiji's 1997/98 drought: return periods of rainfall (long gauge records), vegetation (FAO ASIS) and the cane harvest.

usage: fj_1997.py SP OUT_DIR
  SP      work dir; downloads go to SP/data/{ghcnm,veg,faostat}/ (kept when already there)
  OUT_DIR where fiji_1997.json goes (deep_dives/data/pacific)

Sources, all public, no login:
  - GHCN-Monthly v4 precipitation (NOAA NCEI), one file per station: every Fiji station whose record starts before
    1960 and covers 1997/98, plus Nausori, Labasa and Lautoka (shorter records already used on the page).
  - FAO ASIS dekadal Vegetation Health Index and NDVI by division (FAO GIEWS Earth Observation), from 1984.
  - FAOSTAT crop production, Oceania bulk file: Fiji sugar cane.

Rules fixed before looking at ranks:
  - Three windows, the same for every station and every year: November-April (the wet season, as on the rest of the
    page), May-October (the dry season that follows) and the twelve months September-August, the period OCHA's
    situation report of 16 December 1998 gives for the drought (September 1997 to August 1998). November-October
    was tried first and gives the same rank at 7 of the 12 gauges and a rank within two at the rest.
  - A month counts when GHCN-Monthly flags at most two missing days (blank, A or B); a season needs all its months.
    (This drops Nadi's 1979 months: the daily source has 3-5 missing days in several of them and totals far below the
    GPCC analysis for the same cell.)
  - Percentages are of the station's own 1991-2020 mean for the window (at least 10 seasons; the count is kept as n_clim).
  - Rank 1 = driest (or lowest index); return period = (n + 1) / rank (Weibull).
  - Vegetation: a season needs all 18 dekads; seasons up to April 2021, the last month FAO reports for all four
    divisions.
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
FAOSTAT = "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_Oceania.zip"


def fetch(url: str, path: str, binary: bool = False) -> None:
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    r = requests.get(url, timeout=300, headers=UA)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)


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


def rank_low(s: pd.Series, year: int) -> int:
    return int((s < s.loc[year]).sum() + 1)


# ---- rainfall: long gauge records ----
gauges = []
for sid, name, div in STATIONS:
    path = f"{D}ghcnm/{sid}.csv"
    fetch(f"https://www.ncei.noaa.gov/data/ghcnm/v4/precipitation/access/{sid}.csv", path)
    d = pd.read_csv(path, header=None, skipinitialspace=True, dtype={5: str, 7: str, 8: str},
                    names=["id", "name", "lat", "lon", "elev", "ym", "v", "mflag", "qflag", "sflag", "sidx"])
    ok = d.mflag.fillna("").str.strip().isin(["", "A", "B"]) & (d.qflag.fillna("").str.strip() == "")
    d = d[ok]
    mm = pd.Series(np.where(d.v < 0, 0.0, d.v / 10.0), index=pd.PeriodIndex(d.ym, freq="M").to_timestamp())  # trace = -1
    g = {"id": sid, "name": name, "div": div, "lat": float(d.lat.iloc[0]), "lon": float(d.lon.iloc[0]), "win": {}}
    for k, (months, first, yr, _lbl) in WINDOWS.items():
        s = season_totals(mm, months, first)
        clim = s.loc[1991:2020]
        if yr not in s.index or len(clim) < 10:
            raise SystemExit(f"{name} {k}: no {yr} season or a short 1991-2020 base ({len(clim)})")
        pct = s / clim.mean() * 100
        g["win"][k] = {"y0": int(s.index.min()), "y1": int(s.index.max()), "n": int(len(s)), "n_clim": int(len(clim)),
                       "mm": round(float(s.loc[yr])), "pct": round(float(pct.loc[yr]), 1), "rank": rank_low(s, yr),
                       "years": [int(y) for y in s.index], "pcts": [round(float(v), 1) for v in pct.values]}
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
            if yr not in m.index:
                raise SystemExit(f"{div} {idx} {k}: no {yr} season")
            veg.setdefault(div, {}).setdefault(idx, {})[k] = {
                "n": int(len(m)), "v": round(float(m.loc[yr]), 3), "rank": rank_low(m, yr), "mean": round(float(m.mean()), 3),
                "years": [int(y) for y in m.index], "vals": [round(float(x), 3) for x in m.values]}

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
        "chg_1998": round(float(chg.loc[1998]), 1), "chg_rank": rank_low(chg, 1998), "chg_n": int(len(chg)),
        "yield_rank": rank_low(t.Yield, 1998), "yield_n": int(len(t))}

out = {"fetched": date.today().isoformat(), "windows": {k: {"label": w[3], "year": w[2]} for k, w in WINDOWS.items()},
       "gauges": gauges, "veg": {"y1": VEG_END[:7], "div": veg}, "cane": cane}
with open(OUTD + "fiji_1997.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))

for g in gauges:
    print(f"{g['name']:20s} {g['div']:9s}", "  ".join(
        f"{k} {w['pct']:5.1f}% rank {w['rank']}/{w['n']} ({w['y0']}-) 1 in {(w['n'] + 1) / w['rank']:.1f}" for k, w in g["win"].items()))
for div, dv in veg.items():
    print(f"{div:9s}", "  ".join(f"{i} {k} {w['v']} rank {w['rank']}/{w['n']}" for i, x in dv.items() for k, w in x.items()))
print("cane", {k: v for k, v in cane.items() if not isinstance(v, list)})

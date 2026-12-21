"""
Monitor della stabilità delle previsioni GFS tra run consecutivi.

Ogni run GFS (00, 06, 12, 18 UTC) viene confrontato con il run precedente
(6 ore prima) sulle stesse ore valide. Per ogni scadenza (+6h, +12h, ... +378h)
si calcola quanto sono diverse le due previsioni, separatamente per:
  - temperatura a 850 hPa  -> scarto quadratico medio (RMSE) in °C
  - precipitazione in 6 h  -> indice di diversità da 0 (identiche) a 1 (opposte)
                              e scarto medio assoluto in mm
e per due aree: Nord Italia + Alpi, ed Europa entro 500 km dall'arco alpino.

I dati sono quelli ufficiali NOAA, copia pubblica su AWS (nessuna chiave necessaria).
I risultati vengono aggiunti a docs/data/results.csv, letto dalla pagina web.
"""

import argparse
import csv
import datetime as dt
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
STEP = 6                      # ore tra un run e l'altro e tra due scadenze
MAX_LEAD = 384                # ultima scadenza GFS
LEADS = list(range(STEP, MAX_LEAD + 1, STEP))            # 6..384, scaricate per ogni run
PAIR_LEADS = list(range(STEP, MAX_LEAD - STEP + 1, STEP))  # 6..378, confrontabili

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "docs", "data", "results.csv")
FIELDS = ["run", "prev_run", "area", "metric", "values"]

# Riquadro di lavoro (contiene entrambe le aree)
CROP = dict(lat_min=37.0, lat_max=55.5, lon_min=-7.0, lon_max=28.0)

# Arco alpino approssimato (lat, lon), da Nizza a Vienna
ALPS_ARC = [(43.9, 7.3), (45.0, 6.8), (45.9, 7.0), (46.4, 8.5), (46.5, 10.0),
            (46.9, 11.5), (47.1, 12.8), (47.4, 14.5), (47.8, 16.0)]
ALPS_RADIUS_KM = 500.0

# Nord Italia + Alpi: riquadro
NORD_ITALIA = dict(lat_min=43.5, lat_max=48.0, lon_min=5.5, lon_max=14.0)

# Precipitazione: sotto questo valore medio (mm/6h, somma delle due previsioni)
# l'indice viene smorzato, per non dare "1" a due pioviggini quasi nulle.
PRECIP_FLOOR_MM = 1.0


# ---------------------------------------------------------------- utilità

session = requests.Session()
session.headers["User-Agent"] = "meteo-monitor (github actions)"


def http_get(url, headers=None, tries=5):
    for i in range(tries):
        try:
            r = session.get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206):
                return r
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"Download fallito: {url}")


def run_id(t):
    return t.strftime("%Y-%m-%dT%HZ")


def parse_run_id(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%HZ").replace(tzinfo=dt.timezone.utc)


def file_url(run, lead):
    return (f"{BASE}/gfs.{run:%Y%m%d}/{run:%H}/atmos/"
            f"gfs.t{run:%H}z.pgrb2.0p25.f{lead:03d}")


def run_complete(run):
    return http_get(file_url(run, MAX_LEAD) + ".idx") is not None


# ---------------------------------------------------------------- indice .idx

def _hours(n, unit):
    n = int(n)
    return n * 24 if unit.startswith("day") else n


def parse_idx(text):
    """Restituisce [(offset, var, livello, descrizione_tempo)] dal file .idx."""
    out = []
    for line in text.strip().splitlines():
        p = line.split(":")
        if len(p) < 6:
            continue
        out.append((int(p[1]), p[3], p[4], p[5]))
    return out


def byte_range(entries, i):
    start = entries[i][0]
    end = entries[i + 1][0] - 1 if i + 1 < len(entries) else ""
    return f"bytes={start}-{end}"


def pick_messages(entries, lead):
    """Trova nel .idx la T850 e le precipitazioni accumulate che finiscono a questa
    scadenza: quella delle ultime 6 ore (inizio lead-6) e quella dall'inizio (inizio 0)."""
    t_idx, apcp = None, {}
    for i, (_, var, lev, desc) in enumerate(entries):
        if var == "TMP" and lev == "850 mb":
            t_idx = i
        elif var == "APCP" and lev == "surface":
            m = re.match(r"(\d+)-(\d+) (hour|day)", desc)
            if m:
                a, b = _hours(m.group(1), m.group(3)), _hours(m.group(2), m.group(3))
                if b == lead and a in (0, lead - STEP):
                    apcp[a] = i
    return t_idx, apcp


# ---------------------------------------------------------------- griglia

class Grid:
    """Indici del ritaglio sulla griglia GFS 0,25° (lat 90..-90, lon 0..359,75)."""

    def __init__(self):
        lats = np.arange(90, -90.001, -0.25)
        lons = np.arange(0, 360, 0.25)
        self.ilat = np.where((lats >= CROP["lat_min"]) & (lats <= CROP["lat_max"]))[0]
        lon_signed = np.where(lons > 180, lons - 360, lons)
        sel = np.where((lon_signed >= CROP["lon_min"]) & (lon_signed <= CROP["lon_max"]))[0]
        self.ilon = sel[np.argsort(lon_signed[sel])]
        self.lat = lats[self.ilat]
        self.lon = lon_signed[self.ilon]
        LA, LO = np.meshgrid(self.lat, self.lon, indexing="ij")
        w = np.cos(np.radians(LA))
        self.masks = {
            "nord_italia_alpi": w * ((LA >= NORD_ITALIA["lat_min"]) & (LA <= NORD_ITALIA["lat_max"]) &
                                     (LO >= NORD_ITALIA["lon_min"]) & (LO <= NORD_ITALIA["lon_max"])),
            "europa_alpi_500km": w * (dist_to_arc_km(LA, LO) <= ALPS_RADIUS_KM),
        }

    def crop(self, field):
        f = np.asarray(field, dtype=np.float32)
        if f.shape != (721, 1440):
            raise ValueError(f"Griglia inattesa {f.shape}")
        return f[np.ix_(self.ilat, self.ilon)]


def dist_to_arc_km(lat, lon):
    pts = []
    for (a1, o1), (a2, o2) in zip(ALPS_ARC[:-1], ALPS_ARC[1:]):
        for s in np.linspace(0, 1, 30, endpoint=False):
            pts.append((a1 + s * (a2 - a1), o1 + s * (o2 - o1)))
    pts.append(ALPS_ARC[-1])
    best = np.full(lat.shape, np.inf)
    la1, lo1 = np.radians(lat), np.radians(lon)
    for a, o in pts:
        la2, lo2 = math.radians(a), math.radians(o)
        h = (np.sin((la2 - la1) / 2) ** 2 +
             np.cos(la1) * math.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
        best = np.minimum(best, 2 * 6371.0 * np.arcsin(np.sqrt(h)))
    return best


# ---------------------------------------------------------------- download

def decode(blob):
    import pygrib
    msg = pygrib.fromstring(blob)
    v = msg.values
    return np.ma.filled(v, np.nan) if np.ma.isMaskedArray(v) else v


def fetch_lead(run, lead, grid):
    url = file_url(run, lead)
    r = http_get(url + ".idx")
    if r is None:
        raise RuntimeError(f"Manca l'indice {url}.idx")
    entries = parse_idx(r.text)
    ti, apcp = pick_messages(entries, lead)
    if ti is None or not apcp:
        raise RuntimeError(f"Variabili non trovate in {url}")

    def get(i):
        return grid.crop(decode(http_get(url, {"Range": byte_range(entries, i)}).content))

    t = get(ti) - 273.15
    acc = {start: get(i) for start, i in apcp.items()}   # {ora d'inizio: campo}
    return lead, t, acc


def fetch_run(run, grid):
    """Restituisce {'t850': {lead: campo}, 'apcp6': {lead: campo}} per un run."""
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda L: fetch_lead(run, L, grid), LEADS))
    t850 = {L: t for L, t, _ in res}
    acc = {L: a for L, _, a in res}
    apcp6 = {}
    for L in LEADS:
        if L - STEP in acc[L]:                 # pioggia delle ultime 6 ore, già pronta
            p = acc[L][L - STEP]
        elif 0 in acc[L] and 0 in acc.get(L - STEP, {}):
            p = acc[L][0] - acc[L - STEP][0]   # differenza tra due accumuli da 0
        else:
            p = np.full_like(t850[L], np.nan)
        apcp6[L] = np.clip(p, 0, None)
    return {"t850": t850, "apcp6": apcp6}


# ---------------------------------------------------------------- metriche

def rmse(a, b, w):
    return float(np.sqrt(np.nansum(w * (a - b) ** 2) / np.nansum(w)))


def mae(a, b, w):
    return float(np.nansum(w * np.abs(a - b)) / np.nansum(w))


def precip_index(a, b, w):
    """0 = stessa pioggia negli stessi posti, 1 = piogge del tutto diverse."""
    diff = np.nansum(w * np.abs(a - b))
    tot = np.nansum(w * (a + b))
    floor = PRECIP_FLOOR_MM * np.nansum(w)
    return float(diff / max(tot, floor))


def compare(cur, prev, grid):
    """cur = run nuovo, prev = run di 6 ore prima. Stessa ora valida:
    scadenza L del nuovo <-> scadenza L+6 del precedente."""
    rows = []
    for area, w in grid.masks.items():
        series = {"t850_rmse": [], "apcp_index": [], "apcp_mae": []}
        for L in PAIR_LEADS:
            a, b = cur["t850"][L], prev["t850"][L + STEP]
            series["t850_rmse"].append(rmse(a, b, w))
            a, b = cur["apcp6"][L], prev["apcp6"][L + STEP]
            series["apcp_index"].append(precip_index(a, b, w))
            series["apcp_mae"].append(mae(a, b, w))
        for metric, vals in series.items():
            rows.append((area, metric, vals))
    return rows


# ---------------------------------------------------------------- archivio

def load_done():
    if not os.path.exists(RESULTS):
        return set()
    with open(RESULTS, newline="") as f:
        return {r["run"] for r in csv.DictReader(f)}


def append_rows(run, prev, rows):
    new = not os.path.exists(RESULTS)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        for area, metric, vals in rows:
            txt = ";".join("" if (v is None or math.isnan(v)) else f"{v:.3f}" for v in vals)
            w.writerow([run_id(run), run_id(prev), area, metric, txt])


# ---------------------------------------------------------------- main

def candidate_runs(now, days_back):
    last = now.replace(minute=0, second=0, microsecond=0)
    last -= dt.timedelta(hours=last.hour % STEP)
    n = int(days_back * 24 / STEP) + 1
    return [last - dt.timedelta(hours=STEP * i) for i in range(n)][::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days-back", type=float, default=1.5,
                    help="quanti giorni indietro cercare run non ancora elaborati")
    ap.add_argument("--max-runs", type=int, default=6)
    a = ap.parse_args()

    done = load_done()
    now = dt.datetime.now(dt.timezone.utc)
    todo = [r for r in candidate_runs(now, a.days_back) if run_id(r) not in done]
    if not todo:
        print("Niente da fare: tutti i run recenti sono già elaborati.")
        return
    grid = Grid()
    cache, count = {}, 0
    for run in todo:
        if count >= a.max_runs:
            break
        prev = run - dt.timedelta(hours=STEP)
        if not run_complete(run):
            print(f"{run_id(run)}: run non ancora completo, riprovo più tardi.")
            continue
        if not run_complete(prev):
            print(f"{run_id(run)}: run precedente non disponibile, salto.")
            continue
        print(f"Elaboro {run_id(run)} contro {run_id(prev)} ...", flush=True)
        t0 = time.time()
        for r in (prev, run):
            if r not in cache:
                cache[r] = fetch_run(r, grid)
        append_rows(run, prev, compare(cache[run], cache[prev], grid))
        cache.pop(prev, None)
        count += 1
        print(f"  fatto in {time.time() - t0:.0f} s", flush=True)
    print(f"Run elaborati: {count}")


if __name__ == "__main__":
    sys.exit(main())

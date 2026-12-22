"""
Monitor della stabilità delle previsioni tra run consecutivi, per tre modelli:
  - GFS (NOAA)            run ogni 6 ore, fino a +384 h
  - ECMWF AIFS (IA)       run ogni 6 ore, fino a +360 h
  - ECMWF IFS (classico)  run delle 00 e 12 UTC, fino a +360 h

Ogni run viene confrontato con uno precedente sulle stesse ore valide. Per ogni
scadenza si calcola quanto sono diverse le due previsioni, separatamente per:
  - temperatura a 850 hPa  -> scarto quadratico medio (RMSE) in °C
  - precipitazione in 6 h  -> indice di diversità da 0 (identiche) a 1 (opposte)
                              e scarto medio assoluto in mm
e per due aree: Nord Italia + Alpi, ed Europa entro 500 km dall'arco alpino.

Risultati in docs/data/, letti dalla pagina web:
  results.csv, aifs_6h.csv                     confronto con il run di 6 ore prima
  gfs_12h.csv, aifs_12h.csv, ifs_12h.csv       confronto con il run di 12 ore prima
                                               (solo 00 e 12 UTC: confronto tra modelli)
  errori.csv                                   errore rispetto al tempo osservato, stimato
                                               con la previsione a 6 ore (media GFS e IFS)
Fonti: NOAA; ECMWF open data (licenza CC-BY-4.0). Nessuna chiave necessaria.
"""

import argparse
import csv
import datetime as dt
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

STEP = 6                      # ore tra due scadenze
BACKFILL_DAYS = 14            # a ogni avvio si riprovano i run mancanti di questo periodo
TIME_BUDGET_S = 80 * 60       # oltre questo tempo non si iniziano nuovi run

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "docs", "data")
FIELDS = ["run", "prev_run", "area", "metric", "values"]

GFS_BASES = ["https://noaa-gfs-bdp-pds.s3.amazonaws.com"]
ECMWF_BASES = ["https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
               "https://storage.googleapis.com/ecmwf-open-data",
               "https://data.ecmwf.int/forecasts"]

ALL_RUNS, MAIN_RUNS = (0, 6, 12, 18), (0, 12)
MODELS = {
    "gfs": dict(max_lead=384, bases=GFS_BASES, workers=8),
    "ifs": dict(max_lead=360, bases=ECMWF_BASES, folder="ifs", workers=4),
    "aifs": dict(max_lead=360, bases=ECMWF_BASES, folder="aifs-single", workers=4),
}
# (file, modello, distanza in ore tra i due run, ore dei run considerati)
DATASETS = [
    ("results.csv", "gfs", 6, ALL_RUNS),
    ("gfs_12h.csv", "gfs", 12, MAIN_RUNS),
    ("aifs_6h.csv", "aifs", 6, ALL_RUNS),
    ("aifs_12h.csv", "aifs", 12, MAIN_RUNS),
    ("ifs_12h.csv", "ifs", 12, MAIN_RUNS),
]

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
    """Risposta se il file c'è, None se non esiste. Se il server è sovraccarico
    (es. 503) riprova con attese crescenti, poi segnala il motivo."""
    why = ""
    for i in range(tries):
        if i:
            time.sleep(min(30, 2 ** i) + random.random())
        try:
            r = session.get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206):
                return r
            if r.status_code in (403, 404):
                return None
            why = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            why = type(e).__name__
    raise RuntimeError(f"Download fallito ({why}): {url}")


class MissingFile(RuntimeError):
    """Il file non esiste nella fonte (diverso da un server che non risponde)."""


def run_id(t):
    return t.strftime("%Y-%m-%dT%HZ")


def parse_run_id(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%HZ").replace(tzinfo=dt.timezone.utc)


def file_url(model, base, run, lead):
    """Indirizzo del file GRIB e del suo indice."""
    if model == "gfs":
        u = f"{base}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25.f{lead:03d}"
        return u, u + ".idx"
    u = (f"{base}/{run:%Y%m%d}/{run:%H}z/{MODELS[model]['folder']}/0p25/oper/"
         f"{run:%Y%m%d%H}0000-{lead}h-oper-fc")
    return u + ".grib2", u + ".index"


def leads(model):
    return list(range(STEP, MODELS[model]["max_lead"] + 1, STEP))


def find_base(model, run):
    """Prima fonte in cui il run è completo (esiste l'ultima scadenza), o None."""
    for base in MODELS[model]["bases"]:
        try:
            if http_get(file_url(model, base, run, MODELS[model]["max_lead"])[1], tries=2) is not None:
                return base
        except RuntimeError:
            pass
    return None


# ---------------------------------------------------------------- indici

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


def pick_ecmwf(text):
    """Dall'indice ECMWF (una riga JSON per campo): intervalli di T850 e tp."""
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("param") == "t" and e.get("levtype") == "pl" and str(e.get("levelist")) == "850":
            key = "t850"
        elif e.get("param") == "tp" and e.get("levtype") == "sfc":
            key = "tp"
        else:
            continue
        out[key] = f"bytes={e['_offset']}-{e['_offset'] + e['_length'] - 1}"
    return out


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

_grib_lock = threading.Lock()


def decode(blob):
    """Campo su griglia lat 90..-90, lon 0..359,75, e unità di misura."""
    import pygrib
    with _grib_lock:
        msg = pygrib.fromstring(blob)
        v = msg.values
        lat0 = float(msg["latitudeOfFirstGridPointInDegrees"])
        lon0 = float(msg["longitudeOfFirstGridPointInDegrees"])
        units = str(msg["units"])
    v = np.ma.filled(v.astype(float), np.nan) if np.ma.isMaskedArray(v) else np.asarray(v)
    if lat0 < 0:
        v = v[::-1]
    shift = int(round((lon0 % 360) / 0.25))      # ECMWF parte da 180°, GFS da 0°
    if shift:
        v = np.roll(v, shift, axis=1)
    return v, units


def get_field(url, rng, grid):
    r = http_get(url, {"Range": rng})
    if r is None:
        raise RuntimeError(f"File non trovato: {url}")
    if r.status_code != 206:
        raise RuntimeError(f"Il server non ha rispettato l'intervallo richiesto: {url}")
    v, units = decode(r.content)
    return grid.crop(v), units


def fetch_lead_gfs(url, index_text, lead, grid):
    entries = parse_idx(index_text)
    ti, apcp = pick_messages(entries, lead)
    if ti is None or not apcp:
        raise RuntimeError(f"Variabili non trovate in {url}")
    t = get_field(url, byte_range(entries, ti), grid)[0] - 273.15
    # {ora d'inizio dell'accumulo: campo in mm}
    return t, {start: get_field(url, byte_range(entries, i), grid)[0] for start, i in apcp.items()}


def fetch_lead_ecmwf(url, index_text, lead, grid):
    rng = pick_ecmwf(index_text)
    if len(rng) != 2:
        raise RuntimeError(f"Variabili non trovate in {url}")
    t = get_field(url, rng["t850"], grid)[0] - 273.15
    p, units = get_field(url, rng["tp"], grid)
    if units == "m":                             # metri d'acqua -> mm
        p = p * 1000.0
    elif units not in ("kg m**-2", "kg m-2", "mm"):
        raise RuntimeError(f"Unità della pioggia inattesa: {units}")
    return t, p


def rain_6h_gfs(acc, L):
    if L - STEP in acc[L]:                       # pioggia delle ultime 6 ore, già pronta
        return acc[L][L - STEP]
    if 0 in acc[L] and 0 in acc.get(L - STEP, {}):
        return acc[L][0] - acc[L - STEP][0]      # differenza tra due accumuli da 0
    return np.full_like(next(iter(acc[L].values())), np.nan)


def rain_6h_ecmwf(tot):
    """La pioggia ECMWF è accumulata dall'inizio del run. Lo si verifica sui dati
    (non deve mai calare) invece di fidarsi dei metadati."""
    Ls = sorted(tot)
    drops = np.mean([np.mean(tot[b] < tot[a] - 0.1) for a, b in zip(Ls[:-1], Ls[1:])])
    if drops > 0.02:
        raise RuntimeError("La pioggia ECMWF non risulta accumulata dall'inizio del run")
    return {L: tot[L] - tot[L - STEP] if L > STEP else tot[L] for L in Ls}


def fetch_run(model, base, run, grid):
    """Restituisce {'t850': {lead: campo}, 'apcp6': {lead: campo}} per un run."""
    one = fetch_lead_gfs if model == "gfs" else fetch_lead_ecmwf
    good = {"base": base}                        # ultima fonte che ha risposto

    def attempt(b, L):
        url, idx = file_url(model, b, run, L)
        r = http_get(idx, tries=2)
        if r is None:
            raise MissingFile(f"Manca l'indice {idx}")
        return (L, *one(url, r.text, L, grid))

    def job(L):
        last = None
        for k in range(4):                       # più giri tra le fonti disponibili
            if k:
                time.sleep(5 * 2 ** k + 5 * random.random())
            first = good["base"]
            for b in [first] + [x for x in MODELS[model]["bases"] if x != first]:
                try:
                    out = attempt(b, L)
                    good["base"] = b
                    return out
                except RuntimeError as e:
                    last = last or e
        raise last

    with ThreadPoolExecutor(MODELS[model]["workers"]) as ex:
        res = list(ex.map(job, leads(model)))
    t850 = {L: t for L, t, _ in res}
    rain = {L: p for L, _, p in res}
    rain = ({L: rain_6h_gfs(rain, L) for L in rain} if model == "gfs" else rain_6h_ecmwf(rain))
    return {"t850": t850, "apcp6": {L: np.clip(p, 0, None) for L, p in rain.items()}}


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


def compare(cur, prev, grid, gap):
    """cur = run nuovo, prev = run di 'gap' ore prima. Stessa ora valida:
    scadenza L del nuovo <-> scadenza L+gap del precedente."""
    pairs = [L for L in sorted(cur["t850"]) if L + gap in prev["t850"]]
    rows = []
    for area, w in grid.masks.items():
        series = {"t850_rmse": [], "apcp_index": [], "apcp_mae": []}
        for L in pairs:
            series["t850_rmse"].append(rmse(cur["t850"][L], prev["t850"][L + gap], w))
            a, b = cur["apcp6"][L], prev["apcp6"][L + gap]
            series["apcp_index"].append(precip_index(a, b, w))
            series["apcp_mae"].append(mae(a, b, w))
        rows += [(area, metric, vals) for metric, vals in series.items()]
    return rows


# ---------------------------------------------------------------- archivio

def load_done(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {r["run"] for r in csv.DictReader(f)}


def append_rows(name, run, prev, rows):
    path = os.path.join(DATA_DIR, name)
    os.makedirs(DATA_DIR, exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n" if new else line_end(path))
        if new:
            w.writerow(FIELDS)
        for area, metric, vals in rows:
            txt = ";".join("" if (v is None or math.isnan(v)) else f"{v:.3f}" for v in vals)
            w.writerow([run_id(run), run_id(prev), area, metric, txt])


def line_end(path):
    with open(path, "rb") as f:
        return "\r\n" if f.readline().endswith(b"\r\n") else "\n"


# ---------------------------------------------------------------- errore reale

ERR_FILE = "errori.csv"
ERR_LEADS = list(range(STEP, 361, STEP))
REF_MODELS = ("gfs", "ifs")      # il riferimento è la media delle loro previsioni a +6 h


def fetch_valid(model, run, lead, grid):
    """(T850, pioggia delle ultime 6 ore) di una sola scadenza, provando tutte le fonti."""
    def attempt(b):
        def one(L):
            url, idx = file_url(model, b, run, L)
            resp = http_get(idx, tries=2)
            if resp is None:
                raise MissingFile(f"Manca l'indice {idx}")
            f = fetch_lead_gfs if model == "gfs" else fetch_lead_ecmwf
            return f(url, resp.text, L, grid)
        t, p = one(lead)
        if model == "gfs":
            acc = {lead: p}
            if lead - STEP not in p:
                acc[lead - STEP] = one(lead - STEP)[1]
            rain = rain_6h_gfs(acc, lead)
        else:
            rain = p if lead == STEP else p - one(lead - STEP)[1]
            if np.mean(rain < -0.5) > 0.05:      # non è un accumulo coerente: non usabile
                rain = np.full_like(rain, np.nan)
        return t, np.clip(rain, 0, None)

    last = None
    for k in range(4):
        if k:
            time.sleep(5 * 2 ** k + 5 * random.random())
        missing = 0
        for b in MODELS[model]["bases"]:
            try:
                return attempt(b)
            except MissingFile as e:
                missing, last = missing + 1, last or e
            except RuntimeError as e:
                last = e
        if missing == len(MODELS[model]["bases"]):
            raise MissingFile(str(last))
    raise last


def verify(valid, grid):
    """Errore di tutte le previsioni (run 00 e 12 UTC) che riguardavano l'istante
    'valid'. Restituisce righe, o None se il riferimento non è ancora disponibile."""
    try:
        refs = [fetch_valid(m, valid - dt.timedelta(hours=STEP), STEP, grid) for m in REF_MODELS]
    except MissingFile:
        return None
    ref_t, ref_p = (np.mean([x[i] for x in refs], axis=0) for i in (0, 1))
    todo = [L for L in ERR_LEADS if (valid - dt.timedelta(hours=L)).hour in MAIN_RUNS]
    rows = []
    for model in MODELS:
        def job(L):
            try:
                return L, fetch_valid(model, valid - dt.timedelta(hours=L), L, grid)
            except MissingFile:
                return L, None
        with ThreadPoolExecutor(MODELS[model]["workers"]) as ex:
            got = {L: f for L, f in ex.map(job, todo) if f is not None}
        for area, w in grid.masks.items():
            t = [rmse(got[L][0], ref_t, w) if L in got else math.nan for L in ERR_LEADS]
            p = [precip_index(got[L][1], ref_p, w) if L in got and np.isfinite(got[L][1]).all()
                 else math.nan for L in ERR_LEADS]
            rows += [(model, area, "t850_rmse", t), (model, area, "apcp_index", p)]
    return rows


def process_errors(now, grid, t_start):
    path = os.path.join(DATA_DIR, ERR_FILE)
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            done = {r["valid"] for r in csv.DictReader(f)}
    ok = errors = 0
    for valid in candidate_runs(now, BACKFILL_DAYS)[::-1]:      # dal più recente
        if run_id(valid) in done:
            continue
        if time.time() - t_start > TIME_BUDGET_S:
            print("errori: limite di tempo raggiunto, continuo alla prossima esecuzione.")
            break
        try:
            rows = verify(valid, grid)
        except Exception as e:                   # si riprova alla prossima esecuzione
            errors += 1
            print(f"::error::errore reale {run_id(valid)}: {e}", flush=True)
            if errors >= 5 and ok == 0:
                break
            continue
        if rows is None:
            print(f"errore reale {run_id(valid)}: riferimento non ancora disponibile.")
            continue
        new = not os.path.exists(path)
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(path, "a", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(["valid", "model", "area", "metric", "values"])
            for model, area, metric, vals in rows:
                w.writerow([run_id(valid), model, area, metric,
                            ";".join("" if math.isnan(v) else f"{v:.3f}" for v in vals)])
        ok += 1
        print(f"errore reale {run_id(valid)}: fatto", flush=True)
    return ok, errors


# ---------------------------------------------------------------- main

def candidate_runs(now, days_back):
    last = now.replace(minute=0, second=0, microsecond=0)
    last -= dt.timedelta(hours=last.hour % 6)
    n = int(days_back * 24 / 6) + 1
    return [last - dt.timedelta(hours=6 * i) for i in range(n)][::-1]


def plan(model, now, days_back):
    """{run: [(file, distanza)]} dei confronti ancora da fare, in ordine di tempo."""
    todo = {}
    for name, m, gap, hours in DATASETS:
        if m != model:
            continue
        done = load_done(name)
        for r in candidate_runs(now, max(days_back, BACKFILL_DAYS)):
            if r.hour in hours and run_id(r) not in done:
                todo.setdefault(r, []).append((name, gap))
    return dict(sorted(todo.items()))


def process_model(model, now, days_back, max_runs, grid, t_start):
    """Elabora i run mancanti di un modello. Restituisce (confronti fatti, errori)."""
    bases, cache, ok, errors, runs = {}, {}, 0, 0, 0

    def base_of(r):
        if r not in bases:
            bases[r] = find_base(model, r)
        return bases[r]

    def fields(r):
        if r not in cache:
            cache[r] = fetch_run(model, base_of(r), r, grid)
        return cache[r]

    for run, jobs in plan(model, now, days_back).items():
        if runs >= max_runs or time.time() - t_start > TIME_BUDGET_S:
            print(f"{model}: limite raggiunto, continuo alla prossima esecuzione.")
            break
        for old in [r for r in cache if r < run - dt.timedelta(hours=12)]:
            del cache[old]
        if base_of(run) is None:
            print(f"{model} {run_id(run)}: non disponibile (o non ancora completo).")
            continue
        runs += 1
        for name, gap in jobs:
            prev = run - dt.timedelta(hours=gap)
            if base_of(prev) is None:
                print(f"{model} {run_id(run)}: manca il run di {gap} ore prima, salto.")
                continue
            try:
                append_rows(name, run, prev, compare(fields(run), fields(prev), grid, gap))
                ok += 1
                print(f"{model} {run_id(run)} contro {run_id(prev)}: fatto", flush=True)
            except Exception as e:  # un run difettoso non deve fermare gli altri
                errors += 1
                print(f"::error::{model} {run_id(run)} contro {run_id(prev)}: {e}", flush=True)
        if errors >= 5 and ok == 0:
            print(f"{model}: troppi errori, passo al modello successivo.")
            break
    return ok, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days-back", type=float, default=1.5,
                    help="quanti giorni indietro cercare run non ancora elaborati")
    ap.add_argument("--max-runs", type=int, default=80, help="massimo di run per modello")
    a = ap.parse_args()

    now, t_start, grid = dt.datetime.now(dt.timezone.utc), time.time(), Grid()
    ok = errors = 0
    for model in MODELS:
        o, e = process_model(model, now, a.days_back, a.max_runs, grid, t_start)
        ok, errors = ok + o, errors + e
    o, e = process_errors(now, grid, t_start)
    ok, errors = ok + o, errors + e
    print(f"Confronti salvati: {ok}, errori: {errors}, tempo: {time.time() - t_start:.0f} s")
    return 1 if errors and not ok else 0


if __name__ == "__main__":
    sys.exit(main())

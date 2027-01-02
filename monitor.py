"""
Monitor della stabilità e dell'errore delle previsioni meteo, per cinque modelli:
  - GFS (NOAA)            run ogni 6 ore, fino a +384 h
  - ECMWF IFS (classico)  run delle 00 e 12 UTC, fino a +360 h
  - ECMWF AIFS (IA)       run ogni 6 ore, fino a +360 h
  - UKMO (Met Office)     run delle 00 e 12 UTC, fino a +168 h
  - AIGFS (NOAA, IA)      run ogni 6 ore, fino a +384 h

Ogni run viene confrontato con uno precedente sulle stesse ore valide. Per ogni
scadenza si calcola quanto sono diverse le due previsioni, separatamente per:
  - temperatura a 850 hPa  -> scarto quadratico medio (RMSE) in °C
  - precipitazione in 6 h  -> indice di diversità da 0 (identiche) a 1 (opposte)
                              e scarto medio assoluto in mm
e per tre aree: Nord Italia + Alpi, Europa entro 500 km dall'arco alpino, Alpi italiane.

Risultati in docs/data/, letti dalla pagina web:
  results.csv (GFS), aifs_6h.csv, aigfs_6h.csv   confronto con il run di 6 ore prima
  <modello>_12h.csv                              confronto con il run di 12 ore prima
                                                 (solo 00 e 12 UTC: confronto tra modelli)
  errori.csv                                     errore rispetto al tempo osservato, stimato
                                                 con la previsione a 6 ore (media GFS e IFS)
archivio/ : copia ritagliata dei run AIGFS, che la NOAA tiene online solo pochi giorni
(conservata tra un'esecuzione e l'altra dalla cache di GitHub Actions).

Fonti: NOAA; ECMWF open data (CC-BY-4.0); Met Office (CC BY-SA 4.0). Nessuna chiave necessaria.
"""

import argparse
import csv
import datetime as dt
import io
import json
import math
import multiprocessing
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import requests

STEP = 6                      # ore tra due scadenze
START = dt.datetime(2026, 12, 8, 12, tzinfo=dt.timezone.utc)   # inizio dello storico
BACKFILL_DAYS = 14            # a ogni avvio si riprovano i run mancanti di questo periodo
TIME_BUDGET_S = 80 * 60       # oltre questo tempo non si iniziano nuovi run

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "docs", "data")
ARCHIVE_DIR = os.path.join(HERE, "archivio")
ARCHIVE_DAYS = 16
AREAS = ("nord_italia_alpi", "europa_alpi_500km", "alpi_italiane")
FIELDS = ["run", "prev_run", "area", "metric", "values"]

GFS_BASES = ["https://noaa-gfs-bdp-pds.s3.amazonaws.com"]
ECMWF_BASES = ["https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
               "https://storage.googleapis.com/ecmwf-open-data",
               "https://data.ecmwf.int/forecasts"]

UKMO_BASES = [os.environ.get("UKMO_BASE", "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com")]
NOMADS_BASES = ["https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod"]
NOMADS_GAP_S = 0.6            # limite NOAA: 120 richieste al minuto; restiamo sotto

ALL_RUNS, MAIN_RUNS = (0, 6, 12, 18), (0, 12)
MODELS = {
    "gfs": dict(max_lead=384, bases=GFS_BASES, workers=8),
    "ifs": dict(max_lead=360, bases=ECMWF_BASES, folder="ifs", workers=4),
    "aifs": dict(max_lead=360, bases=ECMWF_BASES, folder="aifs-single", workers=4),
    "ukmo": dict(max_lead=168, bases=UKMO_BASES, workers=12),
    # keep_days: oltre questi giorni la fonte non ha più i file
    "aigfs": dict(max_lead=384, bases=NOMADS_BASES, workers=4, keep_days=10, archive=True),
}
# (file, modello, distanza in ore tra i due run, ore dei run considerati)
DATASETS = [
    ("results.csv", "gfs", 6, ALL_RUNS),
    ("gfs_12h.csv", "gfs", 12, MAIN_RUNS),
    ("aifs_6h.csv", "aifs", 6, ALL_RUNS),
    ("aifs_12h.csv", "aifs", 12, MAIN_RUNS),
    ("ifs_12h.csv", "ifs", 12, MAIN_RUNS),
    ("ukmo_12h.csv", "ukmo", 12, MAIN_RUNS),
    ("aigfs_6h.csv", "aigfs", 6, ALL_RUNS),
    ("aigfs_12h.csv", "aigfs", 12, MAIN_RUNS),
]

# Riquadro di lavoro (contiene tutte le aree)
CROP = dict(lat_min=37.0, lat_max=55.5, lon_min=-7.0, lon_max=28.0)

# Arco alpino approssimato (lat, lon), da Nizza a Vienna
ALPS_ARC = [(43.9, 7.3), (45.0, 6.8), (45.9, 7.0), (46.4, 8.5), (46.5, 10.0),
            (46.9, 11.5), (47.1, 12.8), (47.4, 14.5), (47.8, 16.0)]
ALPS_RADIUS_KM = 500.0

# Nord Italia + Alpi: riquadro
NORD_ITALIA = dict(lat_min=43.5, lat_max=48.0, lon_min=5.5, lon_max=14.0)

# Alpi italiane: versante italiano dal Piemonte al Trentino-Alto Adige (lat, lon)
ALPI_ITALIANE = [(44.05, 7.0), (44.7, 6.85), (45.15, 6.6), (45.85, 6.8), (46.0, 7.6), (46.45, 8.1),
                 (46.45, 8.5), (46.1, 8.8), (46.3, 9.2), (46.45, 9.6), (46.4, 10.1), (46.65, 10.35),
                 (46.9, 10.5), (46.85, 11.0), (47.05, 11.6), (47.15, 12.2), (46.7, 12.45),
                 (46.3, 11.95), (45.95, 11.7), (45.65, 11.1), (45.65, 10.5), (45.7, 9.7),
                 (45.75, 9.0), (45.65, 8.4), (45.4, 7.85), (44.95, 7.35), (44.45, 7.5),
                 (44.2, 8.0), (44.0, 7.7)]

# Precipitazione: sotto questo valore medio (mm/6h, somma delle due previsioni)
# l'indice viene smorzato, per non dare "1" a due pioviggini quasi nulle.
PRECIP_FLOOR_MM = 1.0


# ---------------------------------------------------------------- utilità

session = requests.Session()
session.headers["User-Agent"] = "meteo-monitor (github actions)"


_nomads_lock, _nomads_next = threading.Lock(), [0.0]


def nomads_wait():
    """Distanzia le richieste al server NOMADS, che blocca chi ne fa troppe."""
    with _nomads_lock:
        wait = _nomads_next[0] - time.time()
        _nomads_next[0] = max(time.time(), _nomads_next[0]) + NOMADS_GAP_S
    if wait > 0:
        time.sleep(wait)


def http_get(url, headers=None, tries=5):
    """Risposta se il file c'è, None se non esiste. Se il server è sovraccarico
    (es. 503) riprova con attese crescenti, poi segnala il motivo."""
    why = ""
    for i in range(tries):
        if i:
            time.sleep(min(30, 2 ** i) + random.random())
        nomads = url.startswith(NOMADS_BASES[0])
        if nomads:
            nomads_wait()
        try:
            r = session.get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404 or (r.status_code == 403 and not nomads):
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
    if model == "ukmo":
        u = ukmo_url(base, run, lead, "temperature_on_pressure_levels")
        return u, u
    if model == "aigfs":
        u = f"{base}/aigfs.{run:%Y%m%d}/{run:%H}/model/atmos/grib2/aigfs.t{run:%H}z.pres.f{lead:03d}.grib2"
        return u, u + ".idx"
    u = (f"{base}/{run:%Y%m%d}/{run:%H}z/{MODELS[model]['folder']}/0p25/oper/"
         f"{run:%Y%m%d%H}0000-{lead}h-oper-fc")
    return u + ".grib2", u + ".index"


def ukmo_url(base, run, lead, name):
    valid = run + dt.timedelta(hours=lead)
    return (f"{base}/global-deterministic-10km/{run:%Y%m%dT%H%M}Z/"
            f"{valid:%Y%m%dT%H%M}Z-PT{lead:04d}H00M-{name}.nc")


def leads(model):
    return list(range(STEP, MODELS[model]["max_lead"] + 1, STEP))


def find_base(model, run):
    """Prima fonte in cui il run è completo (esiste l'ultima scadenza), o None."""
    for base in MODELS[model]["bases"]:
        try:
            url = file_url(model, base, run, MODELS[model]["max_lead"])[1]
            if http_get(url, {"Range": "bytes=0-0"} if model == "ukmo" else None, tries=2) is not None:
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
                    apcp.setdefault(a, i)    # in AIGFS un eventuale doppione non è la pioggia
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
            "alpi_italiane": w * in_polygon(LA, LO, ALPI_ITALIANE),
        }

    def crop(self, field):
        f = np.asarray(field, dtype=np.float32)
        if f.shape != (721, 1440):
            raise ValueError(f"Griglia inattesa {f.shape}")
        return f[np.ix_(self.ilat, self.ilon)]


def in_polygon(lat, lon, poly):
    inside = np.zeros(lat.shape, bool)
    for (a1, o1), (a2, o2) in zip(poly, poly[1:] + poly[:1]):
        if a1 != a2:
            cross = (a1 > lat) != (a2 > lat)
            inside ^= cross & (lon < (o2 - o1) * (lat - a1) / (a2 - a1) + o1)
    return inside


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


def fetch_lead_aigfs(url, index_text, lead, grid):
    """Temperatura e pioggia stanno in due file diversi."""
    entries = parse_idx(index_text)
    ti, _ = pick_messages(entries, lead)
    sfc = url.replace(".pres.", ".sfc.")
    idx = http_get(sfc + ".idx")
    if ti is None or idx is None:
        raise RuntimeError(f"Variabili non trovate in {url}")
    e2 = parse_idx(idx.text)
    _, apcp = pick_messages(e2, lead)
    if not apcp:
        raise RuntimeError(f"Pioggia non trovata in {sfc}")
    start = max(apcp)                            # se c'è, l'accumulo delle ultime 6 ore
    t = get_field(url, byte_range(entries, ti), grid)[0] - 273.15
    return t, {start: get_field(sfc, byte_range(e2, apcp[start]), grid)[0]}


# ---- UKMO: file NetCDF globali e grandi, di cui si leggono solo i pezzi che servono

class RangeFile(io.RawIOBase):
    """File remoto letto a blocchi, per aprire un NetCDF senza scaricarlo tutto."""
    BLOCK = 1 << 18

    def __init__(self, url):
        self.url, self.pos, self.blocks = url, 0, {}
        r = http_get(url, {"Range": f"bytes=0-{self.BLOCK - 1}"}, tries=4)
        if r is None:
            raise MissingFile(f"File non trovato: {url}")
        if r.status_code != 206:
            raise RuntimeError(f"Il server non ha rispettato l'intervallo richiesto: {url}")
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.blocks[0] = r.content

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = [0, self.pos, self.size][whence] + off
        return self.pos

    def readinto(self, buf):
        n = max(0, min(len(buf), self.size - self.pos))
        if n == 0:
            return 0
        B, first, last = self.BLOCK, self.pos // self.BLOCK, (self.pos + n - 1) // self.BLOCK
        need = [b for b in range(first, last + 1) if b not in self.blocks]
        if need:
            lo, hi = need[0], need[-1]
            r = http_get(self.url, {"Range": f"bytes={lo * B}-{min(self.size, (hi + 1) * B) - 1}"}, tries=4)
            if r is None or r.status_code != 206:
                raise OSError(f"Lettura parziale non riuscita: {self.url}")
            for b in range(lo, hi + 1):
                self.blocks[b] = r.content[(b - lo) * B:(b - lo + 1) * B]
        data = b"".join(self.blocks[b] for b in range(first, last + 1))
        off = self.pos - first * B
        buf[:n] = data[off:off + n]
        self.pos += n
        return n


def regrid(v, la, lo, lat_out, lon_out):
    """Media dei punti originali che cadono in ogni cella da 0,25° (griglia di partenza più fitta)."""
    i = np.round((lat_out[0] - la) / 0.25).astype(int)
    j = np.round((lo - lon_out[0]) / 0.25).astype(int)
    I, J = np.meshgrid(i, j, indexing="ij")
    ok = (I >= 0) & (I < len(lat_out)) & (J >= 0) & (J < len(lon_out)) & np.isfinite(v)
    k = I[ok] * len(lon_out) + J[ok]
    size = len(lat_out) * len(lon_out)
    cnt = np.bincount(k, minlength=size)
    tot = np.bincount(k, v[ok], minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt > 0, tot / cnt, np.nan)
    return out.reshape(len(lat_out), len(lon_out)).astype(np.float32)


def read_ukmo(url, kind, lat_out, lon_out):
    """Campo UKMO sulla nostra griglia: 't850' in °C oppure pioggia in mm. Gira in un
    processo separato, perché la libreria NetCDF/HDF5 legge un file alla volta."""
    import h5py
    with h5py.File(RangeFile(url), "r") as f:
        la, lo = f["latitude"][:].astype(float), f["longitude"][:].astype(float)
        lo = np.where(lo > 180, lo - 360, lo)
        dims = (len(la), len(lo))
        var = next((d for d in f.values() if isinstance(d, h5py.Dataset) and d.ndim >= 2
                    and d.shape[-2:] == dims), None)
        if var is None:
            raise RuntimeError(f"Variabile non trovata in {url}")
        ia = np.where((la >= lat_out.min() - 0.2) & (la <= lat_out.max() + 0.2))[0]
        io_ = np.where((lo >= lon_out.min() - 0.2) & (lo <= lon_out.max() + 0.2))[0]
        sel = (slice(ia[0], ia[-1] + 1), slice(io_[0], io_[-1] + 1))
        units = var.attrs.get("units", b"")
        units = units.decode() if isinstance(units, bytes) else str(units)
        if kind == "t850":
            p = f["pressure"]
            pu = p.attrs.get("units", b"Pa")
            pu = pu.decode() if isinstance(pu, bytes) else str(pu)
            lev = p[:].astype(float) * (1 if pu == "Pa" else 100)
            k = int(np.argmin(np.abs(lev - 85000)))
            if abs(lev[k] - 85000) > 1:
                raise RuntimeError(f"Livello 850 hPa assente in {url}")
            raw = var[(k,) + sel] if var.ndim == 3 else var[sel]
        else:
            raw = var[sel]
        v = raw.astype(float)
        for a in ("_FillValue", "missing_value"):
            if a in var.attrs:
                v[raw == np.ravel(var.attrs[a])[0]] = np.nan
        v = v * float(np.ravel(var.attrs.get("scale_factor", 1))[0]) + float(np.ravel(var.attrs.get("add_offset", 0))[0])
    if kind == "t850":
        if units != "K":
            raise RuntimeError(f"Unità della temperatura inattesa: {units}")
        v -= 273.15
    elif units == "m":
        v *= 1000.0
    elif units not in ("kg m-2", "mm"):
        raise RuntimeError(f"Unità della pioggia inattesa: {units}")
    return regrid(v, la[sel[0]], lo[sel[1]], lat_out, lon_out)


def ukmo_rain_files(lead):
    """Gli accumuli sono su 1 ora fino a +54 h, su 3 ore fino a +144 h, poi su 6 ore."""
    if lead <= 54:
        return [(lead - i, "precipitation_accumulation-PT01H") for i in range(6)]
    if lead <= 144:
        return [(lead - 3, "precipitation_accumulation-PT03H"), (lead, "precipitation_accumulation-PT03H")]
    return [(lead, "precipitation_accumulation-PT06H")]


_ukmo_pool = None


def fetch_ukmo(wanted, grid):
    """{(run, lead): (T850, pioggia in 6 ore)} per le coppie richieste; quelle
    che la fonte non ha vengono omesse."""
    global _ukmo_pool
    if _ukmo_pool is None:
        _ukmo_pool = ProcessPoolExecutor(MODELS["ukmo"]["workers"], mp_context=multiprocessing.get_context("spawn"))
    base, out, fut = MODELS["ukmo"]["bases"][0], {}, {}
    for run, L in wanted:
        fut[run, L] = (_ukmo_pool.submit(read_ukmo, ukmo_url(base, run, L, "temperature_on_pressure_levels"),
                                         "t850", grid.lat, grid.lon),
                       [_ukmo_pool.submit(read_ukmo, ukmo_url(base, run, h, n), "rain", grid.lat, grid.lon)
                        for h, n in ukmo_rain_files(L)])
    for key, (ft, fr) in fut.items():
        try:
            out[key] = ft.result(), np.clip(np.sum([x.result() for x in fr], axis=0), 0, None)
        except MissingFile as e:
            print(f"ukmo: {e}")
    return out


# ---- copia locale dei run che la fonte cancella presto

def archive_path(model, run):
    return os.path.join(ARCHIVE_DIR, f"{model}_{run:%Y%m%d%H}.npz")


def archive_save(model, run, f):
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    Ls = sorted(f["t850"])
    t = np.round(np.stack([f["t850"][L] for L in Ls]) * 100).astype(np.int16)
    p = np.round(np.clip(np.stack([f["apcp6"][L] for L in Ls]), 0, 1600) * 20).astype(np.int16)
    np.savez_compressed(archive_path(model, run), leads=Ls, t=t, p=p)
    open(os.path.join(ARCHIVE_DIR, "nuovo.txt"), "w").close()      # segnale per salvare la cache


_archive_mem = {}


def archive_load(model, run):
    if (model, run) not in _archive_mem:
        path, f = archive_path(model, run), None
        if os.path.exists(path):
            try:
                with np.load(path) as z:
                    Ls, t, p = z["leads"], z["t"], z["p"]
                f = {"t850": {int(L): t[i] for i, L in enumerate(Ls)}, "apcp6": {int(L): p[i] for i, L in enumerate(Ls)}}
            except Exception:                        # copia rovinata: come se non ci fosse
                os.remove(path)
        if f is None:
            return None
        _archive_mem[model, run] = f
    f = _archive_mem[model, run]
    return {"t850": {L: x / np.float32(100) for L, x in f["t850"].items()},
            "apcp6": {L: x / np.float32(20) for L, x in f["apcp6"].items()}}


def archive_prune(now):
    if not os.path.isdir(ARCHIVE_DIR):
        return
    for n in os.listdir(ARCHIVE_DIR):
        m = re.fullmatch(r"\w+_(\d{10})\.npz", n)
        if m:
            r = dt.datetime.strptime(m.group(1), "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
            if now - r > dt.timedelta(days=ARCHIVE_DAYS if r.hour in MAIN_RUNS else 2):
                os.remove(os.path.join(ARCHIVE_DIR, n))
        elif n == "nuovo.txt":
            os.remove(os.path.join(ARCHIVE_DIR, n))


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
    if model == "ukmo":
        got = fetch_ukmo([(run, L) for L in leads(model)], grid)
        if len(got) < len(leads(model)):
            raise RuntimeError(f"run incompleto ({len(got)} scadenze su {len(leads(model))})")
        return {"t850": {L: f[0] for (_, L), f in got.items()}, "apcp6": {L: f[1] for (_, L), f in got.items()}}
    one = {"gfs": fetch_lead_gfs, "aigfs": fetch_lead_aigfs}.get(model, fetch_lead_ecmwf)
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
    rain = ({L: rain_6h_gfs(rain, L) for L in rain} if model in ("gfs", "aigfs") else rain_6h_ecmwf(rain))
    return {"t850": t850, "apcp6": {L: np.clip(p, 0, None) for L, p in rain.items()}}


# ---------------------------------------------------------------- metriche

def _w(a, b, w):
    """Pesi, azzerati dove manca uno dei due campi."""
    return np.where(np.isfinite(a) & np.isfinite(b), w, 0)


def _share_ok(a, b, w):
    return _w(a, b, w).sum() > 0.5 * w.sum()     # serve almeno metà dell'area


def rmse(a, b, w):
    if not _share_ok(a, b, w):
        return math.nan
    return float(np.sqrt(np.nansum(w * (a - b) ** 2) / _w(a, b, w).sum()))


def mae(a, b, w):
    if not _share_ok(a, b, w):
        return math.nan
    return float(np.nansum(w * np.abs(a - b)) / _w(a, b, w).sum())


def precip_index(a, b, w):
    """0 = stessa pioggia negli stessi posti, 1 = piogge del tutto diverse."""
    if not _share_ok(a, b, w):
        return math.nan
    diff = np.nansum(w * np.abs(a - b))
    tot = np.nansum(w * (a + b))
    return float(diff / max(tot, PRECIP_FLOOR_MM * _w(a, b, w).sum()))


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

def load_done(name, key="run", cols=("area",)):
    """{run: {aree già calcolate}}; per gli errori le chiavi sono (modello, area)."""
    path, done = os.path.join(DATA_DIR, name), {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                done.setdefault(r[key], set()).add(tuple(r[c] for c in cols) if len(cols) > 1 else r[cols[0]])
    return done


def append_rows(name, run, prev, rows):
    path = os.path.join(DATA_DIR, name)
    os.makedirs(DATA_DIR, exist_ok=True)
    have = load_done(name).get(run_id(run), set())
    new = not os.path.exists(path)
    end = "\n" if new else line_end(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f, lineterminator=end)
        if new:
            w.writerow(FIELDS)
        for area, metric, vals in rows:
            if area in have:                     # già in archivio: non si duplica
                continue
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
    """(T850, pioggia delle ultime 6 ore) di una sola scadenza, provando tutte le fonti.
    Per GFS e ECMWF."""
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


def forecasts_for(model, valid, grid):
    """{lead: (T850, pioggia)} di tutte le previsioni (run 00 e 12 UTC) per quell'istante."""
    todo = [L for L in ERR_LEADS if L <= MODELS[model]["max_lead"]
            and (valid - dt.timedelta(hours=L)).hour in MAIN_RUNS]
    run_of = {L: valid - dt.timedelta(hours=L) for L in todo}
    if MODELS[model].get("archive"):
        out = {}
        for L in todo:
            path = archive_path(model, run_of[L])
            if os.path.exists(path):
                f = archive_load(model, run_of[L])
                if f:
                    out[L] = f["t850"][L], f["apcp6"][L]
        return out
    if model == "ukmo":
        return {L: f for (_, L), f in fetch_ukmo([(run_of[L], L) for L in todo], grid).items()}

    def job(L):
        try:
            return L, fetch_valid(model, run_of[L], L, grid)
        except MissingFile:
            return L, None
    with ThreadPoolExecutor(MODELS[model]["workers"]) as ex:
        return {L: f for L, f in ex.map(job, todo) if f is not None}


def reference(valid, grid):
    """Tempo osservato, stimato con la previsione a +6 h (media di GFS e IFS)."""
    refs = [fetch_valid(m, valid - dt.timedelta(hours=STEP), STEP, grid) for m in REF_MODELS]
    return tuple(np.mean([x[i] for x in refs], axis=0) for i in (0, 1))


def process_errors(now, grid, t_start, models):
    path = os.path.join(DATA_DIR, ERR_FILE)
    done = load_done(ERR_FILE, "valid", ("model", "area"))
    ok = errors = 0
    for valid in valid_times(now):                              # dal più recente
        have = done.get(run_id(valid), set())
        todo = [m for m in models if any((m, a) not in have for a in grid.masks)]
        if not todo:
            continue
        if time.time() - t_start > TIME_BUDGET_S:
            print("errori: limite di tempo raggiunto, continuo alla prossima esecuzione.")
            break
        ref = None
        for model in todo:
            try:
                if MODELS[model].get("archive"):
                    recent = [valid - dt.timedelta(hours=h) for h in range(6, 73, 6)]
                    if any(r.hour in MAIN_RUNS and now - r < dt.timedelta(days=3)
                           and not os.path.exists(archive_path(model, r)) for r in recent):
                        continue                 # un run recente manca ancora: si riprova più tardi
                    got = forecasts_for(model, valid, grid)
                    if not got:
                        continue
                if ref is None:
                    ref = reference(valid, grid)
                if not MODELS[model].get("archive"):
                    got = forecasts_for(model, valid, grid)
                new = not os.path.exists(path)
                os.makedirs(DATA_DIR, exist_ok=True)
                with open(path, "a", newline="") as f:
                    w = csv.writer(f, lineterminator="\n")
                    if new:
                        w.writerow(["valid", "model", "area", "metric", "values"])
                    for area, m in grid.masks.items():
                        if (model, area) in have:
                            continue
                        for metric, fn, i in (("t850_rmse", rmse, 0), ("apcp_index", precip_index, 1)):
                            vals = [fn(got[L][i], ref[i], m) if L in got else math.nan for L in ERR_LEADS]
                            w.writerow([run_id(valid), model, area, metric,
                                        ";".join("" if math.isnan(v) else f"{v:.3f}" for v in vals)])
                ok += 1
                print(f"errore reale {model} {run_id(valid)}: fatto", flush=True)
            except MissingFile as e:
                print(f"errore reale {run_id(valid)}: riferimento non ancora disponibile ({e}).")
                break
            except Exception as e:               # si riprova alla prossima esecuzione
                errors += 1
                print(f"::error::errore reale {model} {run_id(valid)}: {e}", flush=True)
        if errors >= 8 and ok == 0:
            break
    return ok, errors


def valid_times(now):
    return [r for r in candidate_runs(now, max_days(now)) if r >= START][::-1]


# ---------------------------------------------------------------- main

def candidate_runs(now, days_back):
    last = now.replace(minute=0, second=0, microsecond=0)
    last -= dt.timedelta(hours=last.hour % 6)
    n = int(days_back * 24 / 6) + 1
    return [last - dt.timedelta(hours=6 * i) for i in range(n)][::-1]


def max_days(now):
    """Quanto indietro guardare: dall'inizio dello storico, ma non oltre 45 giorni."""
    return max(BACKFILL_DAYS, min(45, math.ceil((now - START).total_seconds() / 86400)))


def plan(model, now, days_back):
    """[(run, [(file, distanza)])] dei confronti da fare: prima gli ultimi due giorni,
    poi il resto. Un run è da fare se manca, o se gli manca una delle aree."""
    todo, keep = {}, MODELS[model].get("keep_days", 999)
    for name, m, gap, hours in DATASETS:
        if m != model:
            continue
        done = load_done(name)
        for r in candidate_runs(now, min(keep, max(days_back, max_days(now)))):
            old = now - r > dt.timedelta(days=BACKFILL_DAYS)
            have = done.get(run_id(r), set())
            # i run vecchi si recuperano finché il file non ha raggiunto l'inizio dello storico
            wanted = not old or have or not done or parse_run_id(min(done)) > START + dt.timedelta(hours=12)
            if r >= START and r.hour in hours and len(have) < len(AREAS) and wanted:
                todo.setdefault(r, []).append((name, gap))
    return sorted(todo.items(), key=lambda x: (now - x[0] > dt.timedelta(days=2), x[0]))


def process_model(model, now, days_back, max_runs, grid, t_start):
    """Elabora i run mancanti di un modello. Restituisce (confronti fatti, errori)."""
    bases, cache, ok, errors, runs = {}, {}, 0, 0, 0
    archived = MODELS[model].get("archive")

    def available(r):
        if archived and os.path.exists(archive_path(model, r)):
            return True
        if r not in bases:
            bases[r] = find_base(model, r)
        return bases[r] is not None

    def fields(r):
        if r not in cache:
            f = archive_load(model, r) if archived else None
            if f is None:
                f = fetch_run(model, bases.get(r) or find_base(model, r), r, grid)
                if archived:
                    archive_save(model, r, f)
            cache[r] = f
        return cache[r]

    for run, jobs in plan(model, now, days_back):
        if runs >= max_runs or time.time() - t_start > TIME_BUDGET_S:
            print(f"{model}: limite raggiunto, continuo alla prossima esecuzione.")
            break
        for far in [r for r in cache if abs(r - run) > dt.timedelta(hours=12)]:
            del cache[far]
        if not available(run):
            print(f"{model} {run_id(run)}: non disponibile (o non ancora completo).")
            continue
        runs += 1
        for name, gap in jobs:
            prev = run - dt.timedelta(hours=gap)
            if not available(prev):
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
    archive_prune(now)
    slow = [m for m in MODELS if MODELS[m].get("archive")]      # server lento: lavora in parallelo
    fast = [m for m in MODELS if m not in slow]
    done = []
    with ThreadPoolExecutor(len(slow)) as ex:
        side = [ex.submit(process_model, m, now, a.days_back, a.max_runs, grid, t_start) for m in slow]
        for model in fast:
            done.append(process_model(model, now, a.days_back, a.max_runs, grid, t_start))
        done.append(process_errors(now, grid, t_start, fast))
        done += [f.result() for f in side]
    done.append(process_errors(now, grid, t_start, slow))
    if _ukmo_pool is not None:
        _ukmo_pool.shutdown()
    ok, errors = (sum(x[i] for x in done) for i in (0, 1))
    print(f"Confronti salvati: {ok}, errori: {errors}, tempo: {time.time() - t_start:.0f} s")
    return 1 if errors and not ok else 0


if __name__ == "__main__":
    sys.exit(main())

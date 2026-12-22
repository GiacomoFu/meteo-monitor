# Stabilità delle previsioni meteo

A ogni esecuzione il monitor cerca nuovi run di tre modelli (GFS, ECMWF IFS, ECMWF AIFS),
li confronta con il run precedente sulle stesse ore future e salva quanto differiscono,
per temperatura a 850 hPa e precipitazioni, su due aree
(Nord Italia + Alpi; Europa entro 500 km dalle Alpi).

- `monitor.py` scarica i dati e calcola le differenze (per i file nuovi recupera da solo 14 giorni)
- `docs/data/` è l'archivio che cresce nel tempo
- `docs/index.html` è la pagina con i grafici (GitHub Pages)
- `.github/workflows/monitor.yml` è la pianificazione

Fonti: NOAA GFS; ECMWF open data, © ECMWF, licenza CC-BY 4.0, dati rielaborati.

# Stabilità delle previsioni GFS

Ogni ora GitHub controlla se è uscito un nuovo run del modello GFS (00, 06, 12, 18 UTC).
Quando c'è, lo confronta con il run di 6 ore prima sulle stesse ore future e salva
quanto differiscono, per temperatura a 850 hPa e precipitazioni, su due aree
(Nord Italia + Alpi; Europa entro 500 km dalle Alpi).

- `monitor.py` scarica i dati NOAA e calcola le differenze
- `docs/data/results.csv` è l'archivio che cresce nel tempo
- `docs/index.html` è la pagina con i grafici (pubblicata con GitHub Pages)
- `.github/workflows/monitor.yml` è la pianificazione oraria

Per riempire subito lo storico: tab **Actions** → *Monitor previsioni GFS* → **Run workflow**,
e nel campo dei giorni scrivi ad esempio `7`.

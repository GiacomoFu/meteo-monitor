# Stabilità ed errore delle previsioni meteo

A ogni esecuzione il monitor cerca nuovi run di cinque modelli (GFS, AIGFS, ECMWF IFS, ECMWF AIFS, UKMO),
li confronta con il run precedente sulle stesse ore future e salva quanto differiscono, per temperatura
a 850 hPa e precipitazioni, su tre aree (Nord Italia + Alpi; Alpi italiane; Europa entro 500 km dalle Alpi).
Poi misura l'errore rispetto al tempo osservato, stimato con la previsione a 6 ore (media di GFS e IFS).

- `monitor.py` scarica i dati e calcola differenze ed errori; recupera da solo i run mancanti
- `docs/data/` è l'archivio dei risultati, che cresce nel tempo
- `docs/index.html` è la pagina con i grafici (GitHub Pages)
- `.github/workflows/monitor.yml` è la pianificazione; conserva anche una copia dei run AIGFS

Fonti: NOAA GFS e AIGFS; ECMWF open data, © ECMWF, CC-BY 4.0; Met Office, British Crown copyright, CC BY-SA 4.0. Dati rielaborati.

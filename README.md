# Feierabend- & Kühlschrank-Food-Recommender

Webanwendung für das Modul **Recommender Systeme (73110, WS 26/27, Universität Regensburg)** auf Basis des All-Recipes-Datensatzes.

## Überblick

Der Assistent hilft im Alltag (abends zu Hause oder im Supermarkt) dabei, passende Rezepte anhand vorhandener Zutaten, verfügbarer Kochzeit, Nährwert-Zielen (`kcal`, Protein) und des eigenen Geschmacksprofils zu finden – mit nachvollziehbaren Empfehlungsgründen und Diversitäts-Dämpfung gegen eintönige Ergebnisse.

- **Katalog-Datenbank:** Vorgebaute, kompakte SQLite-Datenbank (`catalog/recipes.db`, read-only im Repo) mit ~5.000 vollständigen, beliebten Rezepten und vorberechneten TF-IDF-Zutaten-Gewichten.
- **Nutzer-Datenbank:** Persistente SQLite-Datenbank unter `RECSYS_DATA_DIR/app.db` (außerhalb des Git-Repos) für Nutzerprofile, Bewertungen, Favoriten und Interaktionslogs.
- **Recommender:** Content-Based TF-IDF mit Bayesschem Qualitäts-Prior (Cold-Start), Nutzer-Geschmacksprofil, harten Kontextfiltern und MMR-inspirierter Diversitäts-Dämpfung. Schnittstellen-kompatibel (`fit`, `predict`, `recommend`) zum Kurs-Lab-Framework für die Offline-Evaluation in Etappe 2.

## Lokale Einrichtung & Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Die Anwendung läuft anschließend lokal unter `http://127.0.0.1:5000`.

### Katalog neu erzeugen (nur lokal mit Rohdaten)

```bash
python scripts/build_catalog.py \
  --recipes-csv ../data/all_recipe.csv \
  --reviews-csv ../data/all_recipe_reviews.csv \
  --output-db catalog/recipes.db \
  --limit 5000
```

### Tests ausführen

```bash
python -m unittest discover -s tests -v
```

## Uni-Server-Deployment

- Einstiegspunkt: `from app import app` in `app.py` (WSGI-kompatibel, kein `debug=True` beim Import).
- Alle Links, Assets und API-Aufrufe nutzen `url_for(...)` und funktionieren automatisch unter `/groupN/`.
- Persistente Nutzerdaten liegen unter `RECSYS_DATA_DIR` (Fallback lokal: `./data/app.db`).
- Keine externen APIs, keine CDNs, keine schweren ML-Abhängigkeiten (`requirements.txt` enthält nur `Flask`).

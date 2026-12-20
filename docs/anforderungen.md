# Anforderungs-Skizze: Feierabend- & Kühlschrank-Assistent

**Modul:** Recommender Systeme (73110, WS 26/27, Universität Regensburg)  
**Autor:** Edmond (Einzelprojekt)

## 1. Ausgangssituation & Problemstellung

Im Alltag stehen Menschen abends nach der Arbeit oder direkt im Supermarkt oft vor derselben Frage: *„Was koche ich heute mit den Zutaten, die ich bereits zu Hause habe – passend zu meiner verfügbaren Zeit, meinen Ernährungszielen und meinem persönlichen Geschmack?“* Herkömmliche Rezeptportale bieten zwar Stichwortsuchen, berücksichtigen aber weder vorhandene Vorräte kombiniert mit Nährwert- und Zeitgrenzen noch lernen sie aus bisherigen Bewertungen, während sie gleichzeitig oft sehr ähnliche Gerichte untereinander auflisten.

## 2. Zielgruppe & Kern-Anwendungsfälle (Use Cases)

1. **Situativer Einstieg über Vorräte (Cold-Start):** Nutzer geben vorhandene Zutaten (z. B. Brokkoli, Hähnchen, Käse) ein und erhalten sofort passende Rezepte – auch ohne vorherige Bewertungen.
2. **Kontext- & Nährwert-Filter:** Optionale Einschränkung nach maximaler Zubereitungszeit (Minuten), maximalen Kalorien (`kcal`) und minimalem Proteingehalt (g).
3. **Personalisierung & Feedback-Schleife:** Nutzer können Rezepte auf einer 1–5-Sterne-Skala bewerten und als Favorit speichern. Das System passt zukünftige Empfehlungen an das gelernte Geschmacksprofil an und blendet bei Bedarf negativ bewertete Rezepte aus.
4. **Abwechslung & Erklärbarkeit:** Eine Diversitäts-Dämpfung verhindert, dass nahezu identische Rezepte die oberen Plätze dominieren. Jede Empfehlung zeigt verständliche Gründe (*„Passt zu 3 deiner Zutaten“*, *„Ähnlich zu deinen Favoriten“*).

## 3. Datenbasis & Datenhaltung

- **Rezept- & Bewertungsdaten:** All-Recipes-Datensatz (`all_recipe.csv` mit Zutaten, Nährwerten, Dauer, Schritten und `all_recipe_reviews.csv` mit Nutzerbewertungen).
- **Persistenz (SQLite):** Trennung zwischen einem kompakten, unveränderlichen Rezept-Katalog im Repository und einer persistenten Nutzer-Datenbank (`RECSYS_DATA_DIR/app.db`) für Profile, Bewertungen, Favoriten und Interaktionslogs (`search`, `view`, `rate`, `favorite`).

## 4. Ausbaupfad (Etappe 1 → Etappe 2)

- **Etappe 1 (Deployment-MVP, Dezember 2026):** Stabile Flask-Webanwendung mit Content-Based TF-IDF-Recommender, Kontextfiltern, SQLite-Persistenz und Lab-kompatibler Recommender-Schnittstelle (`fit`, `predict`, `recommend`).
- **Etappe 2 (Verteidigung, April 2027):** Erweiterung zum Hybrid-Recommender durch Einbindung von Collaborative Filtering aus den Review-Daten sowie systematische Offline-Evaluation (z. B. `NDCG@10`, `Recall@10`, `RMSE`) im Kurs-Benchmark gegen `TopPopular`, `UserKNN` und `FunkSVD`.

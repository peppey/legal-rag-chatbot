# ADR 0003: API-, Frontend- und Deployment-Schnittstellen

**Status:** Bestehend; aus Implementierung und Dokumentation abgeleitet.

## Kontext

Die React-Oberfläche benötigt Chat-, Quellen- und Dokumentfunktionen des Python-Backends. Eine lokale Vorschau soll ohne Backend oder Modellaufrufe möglich sein.

## Entscheidung

FastAPI stellt unter `/api` Dokument-Upload, Löschen und Dateiabruf sowie Chat als JSON oder NDJSON-Stream bereit. Das Frontend nutzt diese Schnittstellen mit Authentifizierung; lokal leitet Vite `/api` an das Backend weiter. Der standardmäßig aktive Demo-Modus liefert eine Beispielantwort ohne Dokumentanalyse und ohne Backendaufruf.

Für den Backend-Betrieb dokumentiert das Repository einen Uvicorn-Aufruf. CI baut auf `main` ein Docker-Image und lädt es in die Artifact Registry; der Standardbefehl des Images ist jedoch noch der Platzhalter `legal-rag-chatbot`, nicht der API-Server.

## Alternativen

Ein ausschließlich serverseitig gerendertes Frontend oder ein integrierter API-Start als Image-Standardbefehl wären Gegenoptionen. Ein historischer Vergleich oder eine Entscheidung für eine konkrete Produktions-Hostingplattform ist nicht belegt.

## Konsequenzen und offene Fragen

Demo-Ergebnisse sind keine Retrieval-Ergebnisse. Für den tatsächlichen Betrieb müssen Frontend, API, Authentifizierung und Cloud-Konfiguration passend verbunden werden; das Image allein belegt kein lauffähiges API-Deployment. Produktions-Routing, TLS und konkrete Betriebsumgebung bleiben offen.

## Referenzen

- [Technischer Leitfaden: Web frontend](../technical-guide.md#web-frontend) und [Development](../technical-guide.md#development)
- [API](../../src/legal_rag_chatbot/api.py), [Frontend-API](../../frontend/src/api.ts), [Vite-Konfiguration](../../frontend/vite.config.ts), [Dockerfile](../../Dockerfile), [CI](../../.github/workflows/ci.yml)
- [API-Tests](../../tests/test_api.py)

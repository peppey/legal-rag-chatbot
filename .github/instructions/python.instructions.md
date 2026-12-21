---
applyTo: "src/**/*.py"
---

# Python im Legal RAG Chatbot

- Unterstützte Mindestversion ist Python 3.10; CI testet Python 3.10 und 3.15, Docker verwendet Python 3.15. Bewahre die Kompatibilität mit Python 3.10.
- Das Projekt verwendet `uv`, Ruff und pytest. Ruff prüft derzeit `E4`, `E7`, `E9`, `F` und `I`; richte Imports und Formatierung danach aus.
- Folge den vorhandenen Typisierungsmustern. Nutze passende `dataclass`, Pydantic-Modelle und Enums statt unnötiger `Any`-Werte oder ungesicherter Casts.
- Für Berechtigungen `Access`, `access_for_roles` und die zentrale Rollenrichtlinie verwenden. `SYSTEM_ACCESS` ist ausschließlich für interne Skripte und Evaluationen bestimmt, nie für Request-basierte Zugriffe.
- API-Eingaben mit Pydantic validieren und Fehler gemäß den bestehenden HTTP-/Logging-Konventionen sichtbar behandeln. Keine stillen Fallbacks, die einen Fehler wie einen Erfolg aussehen lassen.
- GCP-, Vertex-, Document-AI- und Gemini-Clients über bestehende Schnittstellen nutzen und in Unit-Tests mocken; keine Cloud-Aufrufe nebenbei ausführen.
- Änderungen an RAG-Prompts gehören in eine neue Prompt-Version, nicht in eine bereits veröffentlichte Version. Änderungen an Retrieval oder Antwortverhalten müssen Quellenzuordnung, Abstinenz und Zugriffskontrolle erhalten.
- Nach Python-Änderungen mindestens den passenden Test ausführen; für umfassendere Änderungen zusätzlich:

  ```bash
  uv run ruff check .
  uv run ruff format --check .
  uv run pytest
  ```

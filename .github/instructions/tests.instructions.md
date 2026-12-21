---
applyTo: "tests/**/*.py"
---

# Tests

- Verwende pytest und orientiere dich an den vorhandenen Test-Fixtures und Testmustern.
- Ergänze wenige fokussierte Tests für neues oder geändertes Verhalten, einschließlich relevanter Negativfälle und Grenzwerte.
- Mocke Vertex AI, Gemini, Document AI, Cloud Storage und andere externe Dienste. Unit-Tests dürfen weder echte Cloud-Ressourcen benötigen noch unerwartete Kosten verursachen.
- Zugriffstests müssen erlaubte und nicht erlaubte Dokumentgruppen sowie Upload-Eigentümerschaft berücksichtigen. Verwende `SYSTEM_ACCESS` nur dort, wo interne Vollzugriffs-Szenarien ausdrücklich getestet werden.
- Bei Chat- und RAG-Änderungen prüfe, wo relevant, Quellenangaben, unbelegte Antworten, Abstinenz und Prompt-Injection-Abwehr.
- Bei Änderungen an Prompt-Versionen prüfe Pflichtdateien, Versionsauswahl und reproduzierbare Versions-/Hash-Angaben.
- Für Frontend-Verhalten vorhandene Frontend-Tests verwenden, falls vorhanden; Backend-Änderungen allein erfordern keinen Frontend-Build.
- Starte zunächst den kleinsten passenden Selektor, zum Beispiel:

  ```bash
  uv run pytest tests/test_chat.py
  ```

- Führe für umfassendere Änderungen zusätzlich `uv run pytest`, `uv run ruff check .` und `uv run ruff format --check .` aus.

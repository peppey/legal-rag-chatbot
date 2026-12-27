# ADR 0004: Evaluierung von der Implementierung trennen

**Status:** Bestehend; aus Implementierung und Dokumentation abgeleitet.

## Kontext

Retrieval, Antworten, Quellen und Abstention sollen überprüfbar sein, ohne öffentliche Entwicklungsdaten als unabhängigen Abschlusstest auszugeben.

## Entscheidung

Evaluierungslogik und CLI-Einstiege liegen getrennt vom RAG- und Chat-Code. Der öffentliche synthetische Evaluierungssatz dient Entwicklung und Validierung, nicht als unabhängiger Abschlusstest. Für einen finalen Vergleich beschreibt der Leitfaden einen privat und unabhängig erstellten Hold-out sowie vorab fixierte Konfigurationen; nach Einsicht in diesen Hold-out dürfen Prompts nicht mehr darauf abgestimmt werden.

Prompt-Versionen werden nicht nachträglich verändert; Evaluierungsberichte erfassen Version und Hash. Der experimentelle Benchmark unterstützt Offline-Mocks; sein eigenständiger CLI-Pfad konstruiert keinen Live-Provider.

## Alternativen

Eine Bewertung ausschließlich anhand des öffentlichen Entwicklungssatzes oder das nachträgliche Bearbeiten veröffentlichter Prompts wären Gegenoptionen, erlauben aber keine gleichwertige unabhängige Prüfung beziehungsweise Reproduzierbarkeit. Historische Auswahlgründe sind nicht belegt.

## Konsequenzen und offene Fragen

Vergleiche benötigen festgehaltene Korpus-, Modell-, Prompt- und Retrieval-Einstellungen; nicht verfügbare Messwerte sind nicht als null auszugeben. Der öffentliche Satz belegt keine unabhängige finale Qualität. Ein realer externer Vergleich und seine Autorisierung sind damit nicht beschlossen oder nachgewiesen.

## Referenzen

- [Technischer Leitfaden: Evaluation](../technical-guide.md#evaluation), [Independent comparison protocol](../technical-guide.md#independent-comparison-protocol) und [Prompt versions](../technical-guide.md#prompt-versions)
- [Evaluierungspaket](../../src/legal_rag_chatbot/evaluation/), [Retrieval-CLI](../../src/legal_rag_chatbot/scripts/evaluate_retrieval.py), [Antwort-CLI](../../src/legal_rag_chatbot/scripts/evaluate_answers.py), [Prompt-Versionierung](../../src/legal_rag_chatbot/prompts/__init__.py)
- [Evaluierungstests](../../tests/test_evaluation.py), [Benchmark-Tests](../../tests/test_benchmark_runner.py)

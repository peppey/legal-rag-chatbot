# ADR 0001: RAG-Pipeline und Modellgrenzen

**Status:** Bestehend; aus Implementierung und Dokumentation abgeleitet.

## Kontext

Der Assistent soll Antworten auf Dokumentauszüge stützen, Quellen nummerieren und bei fehlender Grundlage abstinieren. Der Bestand ist synthetisch; Antworten ersetzen keine juristische Prüfung.

## Entscheidung

Document AI liefert OCR-Text; strukturerhaltende Chunks werden über Cloud Storage in einen Vertex-AI-RAG-Korpus importiert. Das Embedding-Modell ist `text-embedding-005`. Im Standardpfad werden 20 Korpus-Chunks abgerufen, mit `semantic-ranker-512@latest` gerankt und bis zu fünf an `gemini-2.5-flash` übergeben. Uploads werden gesondert berücksichtigt. Daneben existiert ein Grounded-Modus mit `top_k=5`. Das Suchrouting kann insbesondere bei Smalltalk auf Retrieval verzichten.

## Alternativen

Ein rein generatives Modell ohne Dokument-Retrieval oder eine andere Kombination aus Embedding, Ranker und Generator wären Gegenoptionen. Der Grounded-Modus ist bereits eine implementierte Alternative. Historische Auswahlgründe oder ein Vergleich dieser Varianten sind nicht belegt.

## Konsequenzen und offene Fragen

Qualität und Aktualität hängen unter anderem von OCR, Korpus, Retrieval und Modellen ab; Quellenangaben sind keine Qualitätsgarantie. Modell- und Treffergrenzen beschreiben den gegenwärtigen Stand, keine universellen Garantien. Welche künftigen Modelle oder Grenzwerte gewählt werden, ist offen.

## Referenzen

- Technischer Leitfaden: [How it works](../technical-guide.md#how-it-works) und [Search routing](../technical-guide.md#search-routing)
- [Chunking](../../src/legal_rag_chatbot/ingestion/chunking.py), [Korpus](../../src/legal_rag_chatbot/rag/corpus.py), [Retrieval](../../src/legal_rag_chatbot/rag/query.py), [Chat](../../src/legal_rag_chatbot/llm/chat.py)
- [Chat-Tests](../../tests/test_chat.py)

# ADR 0002: Dokumentzugriff nach Gruppen und Upload-Eigentümerschaft

**Status:** Bestehend; aus Implementierung und Dokumentation abgeleitet.

## Kontext

Korpusdokumente verschiedener Gruppen und persönliche Uploads dürfen nicht allein aufgrund einer bekannten Dokument-ID zugänglich sein.

## Entscheidung

Dokumente gehören zu `A`, `B` oder `Geteilt`. Die Rollenrichtlinie erlaubt `a` die Gruppen `A` und `Geteilt`, `b` die Gruppen `B` und `Geteilt`, `admin` alle Gruppen. Der Korpus enthält je Gruppe eine RagFile; Retrieval übergibt nur erlaubte Datei-IDs und sucht ohne passende IDs nicht im gesamten Korpus. Der Datei-Endpunkt prüft die Gruppe; fremde oder unbekannte Dokumente liefern 404. Uploads werden anhand der Nutzer-ID getrennt und nicht in den Korpus importiert.

Die API prüft im normalen Modus Identity-Platform-ID-Tokens und den Rollen-Claim. `AUTH_MODE=dev` umgeht die Tokenprüfung und ist nur für lokale Arbeit vorgesehen. `SYSTEM_ACCESS` ist für interne Skripte und Evaluierungen vorgesehen, nicht für HTTP-Eingaben.

## Alternativen

Ein unbeschränkter Korpuszugriff oder ausschließlich clientseitige Filterung wären Gegenoptionen, würden die beschriebenen serverseitigen Grenzen jedoch nicht selbst durchsetzen. Historische Auswahlgründe sind nicht belegt.

## Konsequenzen und offene Fragen

Die Durchsetzung hängt von korrekten Gruppenmetadaten, RagFile-Zuordnung und Rollen-Claims ab. Nach einem Korpus-Neuimport muss das Backend wegen zwischengespeicherter RagFile-IDs neu gestartet werden. Uploads liegen im Speicher und gehen beim Neustart verloren; gescannte PDFs können zur OCR an Document AI gesendet werden. Die tatsächliche Betriebskonfiguration ist durch diese Entscheidung nicht belegt.

## Referenzen

- [Technischer Leitfaden: Access control](../technical-guide.md#access-control)
- [Rollenrichtlinie](../../src/legal_rag_chatbot/access_policy.json), [Authentifizierung](../../src/legal_rag_chatbot/auth.py), [Retrieval](../../src/legal_rag_chatbot/rag/query.py), [API](../../src/legal_rag_chatbot/api.py), [Upload-Speicher](../../src/legal_rag_chatbot/rag/session.py)
- [Zugriffstests](../../tests/test_access.py), [API-Tests](../../tests/test_api.py)

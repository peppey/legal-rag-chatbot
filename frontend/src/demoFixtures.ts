import lieferplan from "../demo-fixtures/lieferplan.txt?raw";
import vereinbarung from "../demo-fixtures/vereinbarung.txt?raw";
import protokoll from "../demo-fixtures/protokoll.txt?raw";

export const fixtures = [
  { id: "demo-lieferplan", name: "Lieferplan.txt", text: lieferplan },
  { id: "demo-vereinbarung", name: "Vereinbarung.txt", text: vereinbarung },
  { id: "demo-protokoll", name: "Besprechungsprotokoll.txt", text: protokoll }
];

export const examples = [
  {
    question: "Wann beginnt das Lieferfenster?",
    answer: "Das Lieferfenster beginnt am 14. April 2026 um 10:00 Uhr. [1]",
    documentId: "demo-lieferplan",
    excerpt: "Das Lieferfenster beginnt am 14. April 2026 um 10:00 Uhr."
  },
  {
    question: "Wann endet die vereinbarte Laufzeit?",
    answer: "Die vereinbarte Laufzeit endet am 30. September 2026. [1]",
    documentId: "demo-vereinbarung",
    excerpt: "Die vereinbarte Laufzeit endet am 30. September 2026."
  },
  {
    question: "Wann ist der nächste Projekttermin?",
    answer: "Der nächste Projekttermin ist für den 5. Mai 2026 vorgesehen. [1]",
    documentId: "demo-protokoll",
    excerpt: "Der nächste Projekttermin ist für den 5. Mai 2026 vorgesehen."
  }
];

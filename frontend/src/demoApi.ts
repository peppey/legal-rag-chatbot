import { examples, fixtures } from "./demoFixtures";
import type { ChatMessage, DocumentItem, Source } from "./types";

type StreamHandlers = {
  onSources: (sources: Source[]) => void;
  onDelta: (text: string) => void;
  onDone: (cited?: number[]) => void;
};

export type PdfSource = string | { url: string; httpHeaders: Record<string, string> };

export function isDemoMode(): boolean { return true; }
export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
export async function deleteDocument(_id: string): Promise<void> {}
export async function pdfSource(fileUrl: string): Promise<PdfSource> { return fileUrl; }
export async function openFile(fileUrl: string): Promise<void> {
  window.open(fileUrl, "_blank", "noreferrer");
}
export async function uploadDocument(_file: File): Promise<DocumentItem> {
  throw new Error("Die Mock-Demo verarbeitet keine hochgeladenen Dateien.");
}

export async function askQuestionStream(
  question: string,
  documents: DocumentItem[],
  _history: ChatMessage[],
  handlers: StreamHandlers
): Promise<void> {
  const example = examples.find(
    (item) => item.question.toLocaleLowerCase("de") === question.trim().toLocaleLowerCase("de")
      && documents.some((doc) => doc.id === item.documentId)
  );
  const fixture = fixtures.find((item) => item.id === example?.documentId);
  if (!example || !fixture) {
    handlers.onSources([]);
    handlers.onDelta("Dazu gibt es keine vorbereitete Antwort oder das zugehörige Beispieldokument fehlt. Diese Mock-Demo führt keine Suche durch.");
    handlers.onDone([]);
    return;
  }
  handlers.onSources([{
    number: 1,
    documentId: fixture.id,
    documentName: fixture.name,
    excerpt: example.excerpt
  }]);
  handlers.onDelta(example.answer);
  handlers.onDone([1]);
}

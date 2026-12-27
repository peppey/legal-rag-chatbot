import type { ChatMessage, DocumentItem, Source } from "./types";

type StreamHandlers = {
  onSources: (sources: Source[]) => void;
  onDelta: (text: string) => void;
  onDone: (cited?: number[]) => void;
};

export type PdfSource = string | {
  url: string;
  httpHeaders: Record<string, string>;
};

export function isDemoMode(): boolean {
  return true;
}

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export async function deleteDocument(_id: string): Promise<void> {}

export async function pdfSource(fileUrl: string): Promise<PdfSource> {
  return fileUrl;
}

export async function openFile(_fileUrl: string): Promise<void> {}

export async function uploadDocument(file: File): Promise<DocumentItem> {
  return {
    id: "synthetic-screenshot-document",
    name: file.name,
    type: file.type || "application/octet-stream",
    size: file.size,
    uploadedAt: "2026-04-01T00:00:00.000Z",
    fileUrl: URL.createObjectURL(file),
    file
  };
}

export async function askQuestionStream(
  _question: string,
  _documents: DocumentItem[],
  _history: ChatMessage[],
  handlers: StreamHandlers
): Promise<void> {
  handlers.onSources([
    {
      number: 1,
      documentId: "synthetic-screenshot-document",
      documentName: "Juniper Harbor — Sample Delivery Schedule",
      page: 2,
      excerpt: "Sample schedule: delivery window opens 14 April 2026 at 10:00 a.m."
    }
  ]);
  handlers.onDelta(
    "The synthetic schedule sets the delivery window to begin on 14 April 2026 at 10:00 a.m. [1]"
  );
  handlers.onDone([1]);
}

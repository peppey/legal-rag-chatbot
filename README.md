# Legal RAG Chatbot

Legal RAG Chatbot is a German-language research assistant for a fictional law firm. It helps legal teams search case files, contracts, and firm guidance, with answers grounded in numbered document citations and abstentions when the available material does not support an answer.

The backend retrieves only documents allowed for the user's role, reranks relevant excerpts, and uses Gemini to draft cited answers. The synthetic corpus is split into access groups; evaluation scripts check retrieval, citations, grounding, and abstention.

## See the interface

![The existing chat interface showing a synthetic offline mock question, answer, and cited source.](docs/assets/synthetic-offline-demo.png)

This is a **synthetic offline mock demonstration**, not a real retrieval result or model answer. The question, document, response, and citation were created for this screenshot.

## Interactive offline demo

With Node.js 18+, install the existing frontend dependencies once (`cd frontend && npm ci`). Then, from the repository root, run:

```bash
cd frontend
npm run demo
```

Open `http://127.0.0.1:5175/` if it does not open automatically. The server binds to loopback only. Three fictional text documents are preloaded: select an example question, send it, and click `[1]` or the source card to see the matching local text. The demo has only exact prepared answers (ignoring capitalization and surrounding whitespace); other questions or missing documents receive a fallback. Uploads are disabled. It performs no retrieval or LLM calls and is not legal advice. No backend, cloud credentials, or network access are needed after installation.

For the focused offline browser checks, run `npm run test:demo` from `frontend/`; this requires Node.js 22+ and locally installed Chromium (`CHROMIUM_PATH` can override its path). The separate screenshot capture below retains its own prerequisites and configuration.

## Run locally

For the React frontend, install Node.js 18 or newer. To run the backend against Google Cloud, also install Python 3.10 or newer, [uv](https://docs.astral.sh/uv/), and configure a Google Cloud project with Vertex AI and Cloud Storage enabled.

```bash
cd frontend
npm ci
npm run dev
```

The frontend is at `http://localhost:5173`. It starts in demo mode, so it makes no backend or model calls and its canned response does not analyze documents. To connect it to a configured backend, set `VITE_DEMO_MODE=false`, provide the Firebase configuration, and start the API:

```bash
uv sync
gcloud auth application-default login
uv run uvicorn legal_rag_chatbot.api:app --reload
```

The backend's project, region, bucket, corpus, and authentication settings are configured in code; see the [technical guide](docs/technical-guide.md) before connecting a project. To build the frontend without starting the backend, run `npm run build` from `frontend/`.

## Data, privacy, and cost

The checked-in corpus and evaluation data are synthetic. Do not add real client or personal data. The backend sends document content to Google Cloud Document AI for OCR and to Vertex AI/Gemini for retrieval and answers; these services may incur charges. Uploaded files use an in-memory store, but scanned PDFs can also be sent to Document AI. Use the local demo mode for an offline UI preview; its canned response does not analyze documents.

Role-based access limits retrieval to document groups `A`, `B`, and `Geteilt`. The development auth mode is for local use only, not production. Answers can be wrong and require review against their cited sources; this tool does not provide legal advice.

## More

- [Technical guide](docs/technical-guide.md): corpus and architecture details, cloud setup, OCR, authentication, uploads, evaluation, prompt versions, and deployment notes.
- [Offline screenshot capture](docs/capture_synthetic_screenshot.mjs): requires Node.js 22 or newer (the capture script uses the built-in WebSocket API) and a locally installed Chromium executable (`chromium` by default). From the repository root, run `cd frontend && npm ci && cd .. && node docs/capture_synthetic_screenshot.mjs`. For a custom Chromium path, use `CHROMIUM_PATH=/path/to/chromium node docs/capture_synthetic_screenshot.mjs`. The isolated fixture blocks external browser requests and writes `docs/assets/synthetic-offline-demo.png`.

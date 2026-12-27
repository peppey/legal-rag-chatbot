import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { examples, fixtures } from "./demoFixtures";
import "./styles.css";

const documents = fixtures.map(({ id, name, text }) => ({
  id,
  name,
  type: "text/plain",
  size: new Blob([text]).size,
  uploadedAt: "2026-01-01T00:00:00.000Z",
  fileUrl: URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }))
}));
const demo = {
  documents,
  texts: Object.fromEntries(fixtures.map(({ id, text }) => [id, text])),
  questions: examples.map(({ question }) => question)
};

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode><App demo={demo} /></React.StrictMode>
);

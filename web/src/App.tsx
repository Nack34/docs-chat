import { useEffect, useRef, useState } from "react";
import { api, splitCitations, type Answer, type DocumentInfo, type Source } from "./api";

interface Turn {
  question: string;
  answer?: Answer;
  error?: string;
}

export default function App() {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Source | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api.documents().then(setDocs, (e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  const upload = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const doc = await api.upload(file);
      setDocs((d) => [doc, ...d]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setUploading(false);
    }
  };

  const remove = async (doc: DocumentInfo) => {
    await api.remove(doc.id);
    setDocs((d) => d.filter((x) => x.id !== doc.id));
  };

  const ask = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (q.length < 3 || busy) return;
    setQuestion("");
    setBusy(true);
    setTurns((t) => [...t, { question: q }]);
    try {
      const answer = await api.ask(q);
      setTurns((t) => t.map((turn, i) => (i === t.length - 1 ? { ...turn, answer } : turn)));
    } catch (err) {
      setTurns((t) => t.map((turn, i) => (i === t.length - 1 ? { ...turn, error: (err as Error).message } : turn)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="layout">
      <aside>
        <h1>Docs Chat</h1>
        <p className="muted">Ask questions about your PDFs. Every answer cites its pages.</p>
        <label className="upload">
          {uploading ? "Reading PDF…" : "Upload PDF"}
          <input type="file" accept="application/pdf" disabled={uploading} onChange={(e) => upload(e.target.files?.[0])} />
        </label>
        {error && <p className="error" role="alert">{error}</p>}
        <ul className="docs">
          {docs.map((d) => (
            <li key={d.id}>
              <span>
                {d.filename}
                <small>{d.pages} pages</small>
              </span>
              <button className="link" onClick={() => remove(d)} aria-label={`Remove ${d.filename}`}>
                ×
              </button>
            </li>
          ))}
          {docs.length === 0 && <li className="muted">No documents yet.</li>}
        </ul>
      </aside>

      <main>
        <div className="thread">
          {turns.length === 0 && (
            <p className="empty">Upload a PDF and ask something like “What is the daily allowance?”</p>
          )}
          {turns.map((turn, i) => (
            <div key={i} className="turn">
              <p className="question">{turn.question}</p>
              {turn.error && <p className="error">{turn.error}</p>}
              {!turn.answer && !turn.error && <p className="muted">Thinking…</p>}
              {turn.answer && (
                <div className="answer">
                  <p>
                    {splitCitations(turn.answer.answer).map((part, j) =>
                      part.kind === "text" ? (
                        <span key={j}>{part.text}</span>
                      ) : (
                        <button
                          key={j}
                          className="cite"
                          onClick={() => setOpen(turn.answer!.sources.find((s) => s.number === part.number) ?? null)}
                        >
                          {part.number}
                        </button>
                      ),
                    )}
                  </p>
                  <div className="sources">
                    {turn.answer.sources
                      .filter((s) => s.cited)
                      .map((s) => (
                        <button key={s.number} className="chip" onClick={() => setOpen(s)}>
                          [{s.number}] {s.filename}, p. {s.page}
                        </button>
                      ))}
                  </div>
                  <small className="muted">Answered by {turn.answer.provider}</small>
                </div>
              )}
            </div>
          ))}
          <div ref={bottom} />
        </div>

        <form className="composer" onSubmit={ask}>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={docs.length ? "Ask about your documents…" : "Upload a PDF first"}
            disabled={!docs.length}
            aria-label="Question"
          />
          <button type="submit" disabled={busy || question.trim().length < 3}>
            Ask
          </button>
        </form>
      </main>

      {open && (
        <div className="drawer" role="dialog" aria-label="Source">
          <header>
            <strong>
              [{open.number}] {open.filename}, page {open.page}
            </strong>
            <button className="link" onClick={() => setOpen(null)} aria-label="Close">
              ×
            </button>
          </header>
          <p>{open.text}</p>
          <small className="muted">Similarity {open.score.toFixed(2)}</small>
        </div>
      )}
    </div>
  );
}

export interface DocumentInfo {
  id: number;
  filename: string;
  pages: number;
  chunks: number;
  created_at: string;
}

export interface Source {
  number: number;
  document_id: number;
  filename: string;
  page: number;
  text: string;
  score: number;
  cited: boolean;
}

export interface Answer {
  answer: string;
  sources: Source[];
  provider: string;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

export const api = {
  documents: () => call<DocumentInfo[]>("/documents"),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return call<DocumentInfo>("/documents", { method: "POST", body: form });
  },
  remove: (id: number) => call<void>(`/documents/${id}`, { method: "DELETE" }),
  ask: (question: string) =>
    call<Answer>("/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
    }),
};

export type Part = { kind: "text"; text: string } | { kind: "cite"; number: number };

/** Splits "foo [1] bar [2][3]" into text and citation parts so citations can be rendered as buttons. */
export function splitCitations(answer: string): Part[] {
  const parts: Part[] = [];
  let last = 0;
  for (const match of answer.matchAll(/\[(\d+)\]/g)) {
    if (match.index! > last) parts.push({ kind: "text", text: answer.slice(last, match.index) });
    parts.push({ kind: "cite", number: Number(match[1]) });
    last = match.index! + match[0].length;
  }
  if (last < answer.length) parts.push({ kind: "text", text: answer.slice(last) });
  return parts;
}

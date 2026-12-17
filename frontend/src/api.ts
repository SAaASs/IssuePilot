export type Label = "bug" | "feature" | "question";
export type Status =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";
export interface Repo {
  id: number;
  name: string;
  url: string;
  issues_count: number;
  docs_count: number;
  bugs: number;
  features: number;
  questions: number;
  synced_at: string | null;
  sync_status: Status | null;
  sync_task_id: string | null;
}
export interface Issue {
  number: number;
  title: string;
  url: string;
  label: Label;
  state: "open" | "closed";
  confidence: number;
  resolution: string | null;
  linked_pr: string | null;
  updated_at: string;
}
export interface Source {
  marker: string;
  title: string;
  source_url: string;
  evidence_type: string;
  issue_url: string;
  pr_url: string;
  text: string;
}
export interface Result {
  answer: string;
  predicted_label: Label;
  confidence: number;
  class_probabilities: Record<Label, number>;
  sources: Source[];
  warnings: string[];
  issue: { title: string; body: string };
}
export interface Task {
  id: string;
  repository_id: number;
  kind: "sync" | "analyze";
  status: Status;
  progress: number;
  stage: string;
  cancel_requested: boolean;
  result: Result | null;
  error: string | null;
  created_at: string;
}
export type IssuePage = {
  items: Issue[];
  total: number;
  page: number;
  page_size: number;
};
export async function api<T>(
  path: string,
  method = "GET",
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const res = await fetch("/api" + path, {
    method,
    signal,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    const detail = Array.isArray(data.detail)
      ? data.detail.map((x: { msg: string }) => x.msg).join(", ")
      : data.detail;
    throw new Error(detail || "Ошибка API · " + res.status);
  }
  return res.json();
}
export const date = (v: string | null) =>
  v
    ? new Date(v).toLocaleString("ru-RU", {
        day: "2-digit",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "—";
export const go = (hash: string) => {
  location.hash = hash;
};
export const statuses: Record<Status, string> = {
  queued: "В очереди",
  running: "В работе",
  completed: "Готово",
  failed: "Ошибка",
  cancelled: "Отменено",
};

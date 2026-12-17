import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import ReactMarkdown from "react-markdown";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Boxes,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleDot,
  ClipboardList,
  ExternalLink,
  FileSearch,
  FolderGit2,
  GitBranch,
  GitPullRequest,
  History,
  Layers3,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  Navigation,
  Plus,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Terminal,
  X,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { api, date, go, statuses } from "./api";
import type { IssuePage, Label, Repo, Task } from "./api";
import "./style.css";

const links: [string, string, LucideIcon][] = [
  ["dashboard", "Обзор", LayoutDashboard],
  ["repositories", "Репозитории", FolderGit2],
  ["issues", "Issues", CircleDot],
  ["analysis", "Анализ Issue", Sparkles],
  ["results", "Результаты", ClipboardList],
  ["health", "Диагностика", Activity],
];
const active = (t: Task) => t.status === "running" || t.status === "queued";
function useRoute() {
  const [route, set] = useState(location.hash.slice(1) || "dashboard");
  useEffect(() => {
    const cb = () => set(location.hash.slice(1) || "dashboard");
    window.addEventListener("hashchange", cb);
    return () => window.removeEventListener("hashchange", cb);
  }, []);
  return route.split("/");
}
function Badge({ value, label }: { value: string; label?: string }) {
  return (
    <span className={"badge " + value}>
      <i />
      {label || value}
    </span>
  );
}
function Empty({
  icon: Icon = FolderGit2,
  title,
  children,
}: {
  icon?: LucideIcon;
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="empty">
      <div className="emptyicon">
        <Icon size={25} />
      </div>
      <strong>{title}</strong>
      {children && <p>{children}</p>}
    </div>
  );
}
function Heading({
  title,
  sub,
  children,
}: {
  title: string;
  sub: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="heading">
      <div>
        <h1>{title}</h1>
        <p>{sub}</p>
      </div>
      {children}
    </div>
  );
}
function Panel({
  title,
  icon: Icon,
  action,
  children,
}: {
  title: string;
  icon: LucideIcon;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="panel">
      <div className="panelhead">
        <h2>
          <Icon size={18} />
          {title}
        </h2>
        {action}
      </div>
      {children}
    </section>
  );
}
function RepoSelect({
  repos,
  id,
  set,
}: {
  repos: Repo[];
  id: number;
  set: (v: number) => void;
}) {
  return (
    <select
      aria-label="Репозиторий"
      value={id || ""}
      onChange={(e) => set(Number(e.target.value))}
    >
      {!repos.length && <option value="">Нет репозиториев</option>}
      {repos.map((r) => (
        <option key={r.id} value={r.id}>
          {r.name}
        </option>
      ))}
    </select>
  );
}
function RepoTable({
  repos,
  sync,
  busy,
}: {
  repos: Repo[];
  sync: (r: Repo) => void;
  busy: boolean;
}) {
  return repos.length ? (
    <div className="tablewrap">
      <table>
        <thead>
          <tr>
            <th>Репозиторий</th>
            <th>Индекс</th>
            <th>Issues</th>
            <th>Обновление</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {repos.map((r) => (
            <tr key={r.id}>
              <td>
                <a className="repo-name" href={"#repositories/" + r.id}>
                  <GitBranch size={16} />
                  {r.name}
                </a>
              </td>
              <td>
                <Badge
                  value={r.sync_status || "idle"}
                  label={r.sync_status ? statuses[r.sync_status] : "Не запущен"}
                />
              </td>
              <td>{r.issues_count}</td>
              <td>{date(r.synced_at)}</td>
              <td>
                <button
                  className="iconbtn"
                  title="Обновить индекс"
                  disabled={
                    busy ||
                    r.sync_status === "running" ||
                    r.sync_status === "queued"
                  }
                  onClick={() => sync(r)}
                >
                  <RefreshCw size={15} />
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  ) : (
    <Empty title="Подключите первый репозиторий">
      Добавьте публичный GitHub-репозиторий для индексации документации и
      Issues.
    </Empty>
  );
}
function TaskList({
  tasks,
  repos,
  cancel,
}: {
  tasks: Task[];
  repos: Repo[];
  cancel: (id: string) => void;
}) {
  return tasks.length ? (
    <div>
      {tasks.map((t) => (
        <div className="taskrow" key={t.id}>
          <span className={"tile " + (t.kind === "sync" ? "mint" : "lilac")}>
            {t.kind === "sync" ? (
              <RefreshCw size={17} />
            ) : (
              <Sparkles size={17} />
            )}
          </span>
          <button className="tasklink" onClick={() => go("results/" + t.id)}>
            <b>{t.kind === "sync" ? "Синхронизация" : "Анализ Issue"}</b>
            <small>
              {repos.find((r) => r.id === t.repository_id)?.name} ·{" "}
              {date(t.created_at)}
            </small>
          </button>
          <Badge value={t.status} label={statuses[t.status]} />
          {active(t) && (
            <button
              className="iconbtn"
              title="Отменить задачу"
              disabled={t.cancel_requested}
              onClick={() => cancel(t.id)}
            >
              <X size={15} />
            </button>
          )}
          <a
            className="iconbtn"
            aria-label="Открыть задачу"
            href={"#results/" + t.id}
          >
            <ChevronRight size={16} />
          </a>
        </div>
      ))}
    </div>
  ) : (
    <Empty icon={History} title="История пока пуста">
      Здесь появятся запуски индексации и анализа.
    </Empty>
  );
}
function Dashboard({
  repos,
  tasks,
  sync,
  cancel,
  add,
  busy,
}: {
  repos: Repo[];
  tasks: Task[];
  sync: (r: Repo) => void;
  cancel: (id: string) => void;
  add: () => void;
  busy: boolean;
}) {
  const counts = [
    repos.reduce((a, r) => a + r.bugs, 0),
    repos.reduce((a, r) => a + r.features, 0),
    repos.reduce((a, r) => a + r.questions, 0),
  ];
  const sum = counts.reduce((a, b) => a + b, 0);
  const cards: [string, number, LucideIcon, string][] = [
    ["Репозитории", repos.length, FolderGit2, "mint"],
    ["Всего Issues", sum, CircleDot, "blue"],
    [
      "Документы",
      repos.reduce((a, r) => a + r.docs_count, 0),
      BookOpen,
      "lilac",
    ],
    [
      "Готовые индексы",
      repos.filter((r) => r.synced_at).length,
      Layers3,
      "amber",
    ],
  ];
  const ring = sum
    ? {
        background: `conic-gradient(#e47860 0 ${(100 * counts[0]) / sum}%,#479280 0 ${(100 * (counts[0] + counts[1])) / sum}%,#9982c5 0)`,
      }
    : undefined;
  return (
    <>
      <Heading
        title="Обзор"
        sub="Репозитории, индексы и задачи рабочей области."
      >
        <button className="primary" onClick={add}>
          <Plus />
          Добавить репозиторий
        </button>
      </Heading>
      <div className="stats">
        {cards.map(([label, value, Icon, color]) => (
          <div className="stat" key={label}>
            <span className={"tile " + color}>
              <Icon size={19} />
            </span>
            <strong>{value.toLocaleString("ru-RU")}</strong>
            <span>{label}</span>
          </div>
        ))}
      </div>
      <div className="overview-grid">
        <Panel
          title="Репозитории"
          icon={FolderGit2}
          action={
            <a className="textlink" href="#repositories">
              Все <ArrowRight size={14} />
            </a>
          }
        >
          <RepoTable repos={repos.slice(0, 5)} sync={sync} busy={busy} />
        </Panel>
        <Panel title="Классы Issues" icon={Boxes}>
          <div className="distribution">
            <div className="ring" style={ring}>
              <div>
                <strong>{sum}</strong>
                <small>Issues</small>
              </div>
            </div>
            <div className="legend">
              {["bug", "feature", "question"].map((l, i) => (
                <div key={l}>
                  <i className={l} />
                  <span>{l}</span>
                  <b>{counts[i]}</b>
                </div>
              ))}
            </div>
          </div>
        </Panel>
      </div>
      <Panel
        title="Последние задачи"
        icon={Activity}
        action={
          <a className="textlink" href="#results">
            История <ArrowRight size={14} />
          </a>
        }
      >
        <TaskList tasks={tasks.slice(0, 5)} repos={repos} cancel={cancel} />
      </Panel>
    </>
  );
}

function IndexHint({ repo }: { repo: Repo }) {
  const status = repo.sync_status;
  return <>
    {status ? "Индексация · " + statuses[status] : "Индексация ещё не запускалась."}{" "}
    <a className="textlink" href={"#repositories/" + repo.id}>К репозиторию →</a>
    {repo.sync_task_id && <> · <a className="textlink" href={"#results/" + repo.sync_task_id}>Задача →</a></>}
  </>;
}

function Issues({ repos, initial }: { repos: Repo[]; initial: number }) {
  const [picked, pick] = useState(initial),
    id = picked || repos[0]?.id || 0;
  const [q, setQ] = useState(""),
    [label, setLabel] = useState(""),
    [state, setState] = useState(""),
    [page, setPage] = useState(1);
  const [data, setData] = useState<IssuePage | null>(null),
    [error, setError] = useState("");
  const repo = repos.find((r) => r.id === id);
  const revision = repo?.synced_at;
  useEffect(() => {
    setData(null);
    setError("");
    if (!id || !revision) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      const params = new URLSearchParams({
        q,
        page: String(page),
        page_size: "15",
      });
      if (label) params.set("label", label);
      if (state) params.set("state", state);
      api<IssuePage>(
        `/repositories/${id}/issues?${params}`,
        "GET",
        undefined,
        ctrl.signal,
      )
        .then(setData)
        .catch((e) => {
          if (!ctrl.signal.aborted) setError(e.message);
        });
    }, 180);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [id, page, q, label, state, revision]);
  return (
    <>
      <Heading
        title="Issues"
        sub="Поиск по проиндексированным проблемам и запросам."
      />
      <div className="filters">
        <RepoSelect
          repos={repos}
          id={id}
          set={(v) => {
            pick(v);
            setPage(1);
          }}
        />
        <div className="search">
          <Search size={16} />
          <input
            aria-label="Поиск Issues"
            placeholder="Название или #номер"
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setPage(1);
            }}
          />
        </div>
        <select
          aria-label="Класс"
          value={label}
          onChange={(e) => {
            setLabel(e.target.value);
            setPage(1);
          }}
        >
          <option value="">Все классы</option>
          {["bug", "feature", "question"].map((x) => (
            <option key={x}>{x}</option>
          ))}
        </select>
        <select
          aria-label="Статус"
          value={state}
          onChange={(e) => {
            setState(e.target.value);
            setPage(1);
          }}
        >
          <option value="">Все статусы</option>
          <option value="open">Открытые</option>
          <option value="closed">Закрытые</option>
        </select>
      </div>
      <Panel title="Список Issues" icon={CircleDot}>
        {error ? (
          <p role="alert" className="error">
            {error}
          </p>
        ) : !repo ? (
          <Empty title="Нет подключённых репозиториев" />
        ) : !revision ? (
          <Empty title="Поиск будет доступен после индексации">
            <IndexHint repo={repo} />
          </Empty>
        ) : !data ? (
          <p className="note">Загрузка…</p>
        ) : !data.items.length ? (
          <Empty icon={Search} title="Issues не найдены">
            Попробуйте другой запрос или измените фильтры.
          </Empty>
        ) : (
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  <th>Issue</th>
                  <th>Класс</th>
                  <th>Статус</th>
                  <th>Обновление</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {data.items.map((i) => (
                  <tr key={i.number}>
                    <td>
                      <a
                        className="issue-title"
                        href={i.url}
                        target="_blank"
                        rel="noreferrer"
                      >
                        <small>#{i.number}</small> {i.title}
                      </a>
                    </td>
                    <td>
                      <Badge value={i.label} />
                    </td>
                    <td>{i.state === "open" ? "Открыт" : "Закрыт"}</td>
                    <td>{date(i.updated_at)}</td>
                    <td>
                      <a
                        className="textlink"
                        href={`#analysis/${id}/${i.number}`}
                      >
                        Анализ <ArrowUpRight size={15} />
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {data && data.total > 0 && (
          <div className="pager">
            <span>
              Страница {page} из {Math.ceil(data.total / data.page_size)} ·
              Всего {data.total}
            </span>
            <button
              className="iconbtn"
              disabled={page === 1}
              onClick={() => setPage(page - 1)}
              aria-label="Назад"
            >
              <ChevronLeft />
            </button>
            <button
              className="iconbtn"
              disabled={page * data.page_size >= data.total}
              onClick={() => setPage(page + 1)}
              aria-label="Далее"
            >
              <ChevronRight />
            </button>
          </div>
        )}
      </Panel>
    </>
  );
}

function Analysis({
  repos,
  repoId,
  number,
}: {
  repos: Repo[];
  repoId: number;
  number: number;
}) {
  const [picked, pick] = useState(repoId),
    ready = repos.filter((r) => r.synced_at),
    id = picked || ready[0]?.id || repos[0]?.id || 0,
    repo = repos.find(r => r.id === id);
  const [mode, setMode] = useState(number ? "issue" : "text"),
    [num, setNum] = useState(number ? String(number) : ""),
    [title, T] = useState(""),
    [body, B] = useState(""),
    [error, E] = useState(""),
    [busy, S] = useState(false);
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    S(true);
    E("");
    try {
      const task = await api<Task>("/analyze", "POST", {
        repository_id: id,
        ...(mode === "issue" ? { issue_number: Number(num) } : { title, body }),
      });
      go("results/" + task.id);
    } catch (err) {
      E((err as Error).message);
    } finally {
      S(false);
    }
  }
  return (
    <>
      <Heading
        title="Анализ Issue"
        sub="Классификация и рекомендации по источникам выбранного репозитория."
      />
      <div className="analysis-grid">
        <Panel title="Новый анализ" icon={FileSearch}>
          <form onSubmit={submit} className="form">
            <label>
              Репозиторий
              <RepoSelect repos={repos} id={id} set={pick} />
            </label>
            {!repo?.synced_at && (
              <p className="notice">
                Для анализа нужен готовый индекс.{" "}
                {repo ? <IndexHint repo={repo} /> : <a href="#repositories">К репозиториям →</a>}
              </p>
            )}
            <div className="tabs">
              {[
                ["text", "Свой текст"],
                ["issue", "Сохранённый Issue"],
              ].map(([v, l]) => (
                <button
                  type="button"
                  className={mode === v ? "selected" : ""}
                  key={v}
                  onClick={() => setMode(v)}
                >
                  {l}
                </button>
              ))}
            </div>
            {mode === "issue" ? (
              <label>
                Номер Issue
                <input
                  type="number"
                  min="1"
                  required
                  value={num}
                  onChange={(e) => setNum(e.target.value)}
                  placeholder="Например, 128"
                />
              </label>
            ) : (
              <>
                <label>
                  Заголовок
                  <input
                    maxLength={500}
                    value={title}
                    onChange={(e) => T(e.target.value)}
                    placeholder="Кратко опишите проблему"
                  />
                </label>
                <label>
                  Описание и traceback
                  <textarea
                    rows={8}
                    maxLength={65536}
                    value={body}
                    onChange={(e) => B(e.target.value)}
                    placeholder="Что произошло? Добавьте шаги воспроизведения и текст ошибки."
                  />
                </label>
              </>
            )}
            {error && (
              <p className="error" role="alert">
                {error}
              </p>
            )}
            <button
              className="primary"
              disabled={
                busy ||
                !repo?.synced_at ||
                (mode === "text" && !title.trim() && !body.trim())
              }
            >
              <Sparkles size={17} />
              Запустить анализ
            </button>
          </form>
        </Panel>
        <Panel title="Этапы анализа" icon={Layers3}>
          <ol className="steps">
            <li>
              <b>Классификация</b>
              <p>XLM-RoBERTa определяет класс Issue.</p>
            </li>
            <li>
              <b>Поиск источников</b>
              <p>BGE-M3 и BM25 находят документацию и похожие исправления.</p>
            </li>
            <li>
              <b>Рекомендации</b>
              <p>Ollama формирует ответ со ссылками на источники.</p>
            </li>
          </ol>
        </Panel>
      </div>
    </>
  );
}

function Detail({
  id,
  repos,
  cancel,
}: {
  id: string;
  repos: Repo[];
  cancel: (id: string) => void;
}) {
  const [t, set] = useState<Task | null>(null),
    [err, E] = useState("");
  useEffect(() => {
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function load() {
      try {
        const res = await api<Task>(
          "/tasks/" + id,
          "GET",
          undefined,
          ctrl.signal,
        );
        set(res);
        E("");
        if (active(res)) timer = setTimeout(load, 1300);
      } catch (e) {
        if (!ctrl.signal.aborted) {
          E((e as Error).message);
          timer = setTimeout(load, 4000);
        }
      }
    }
    load();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [id]);
  if (!t)
    return (
      <p className={err ? "error" : "note"}>{err || "Загрузка задачи…"}</p>
    );
  const r = t.kind === "analyze" && t.status === "completed" ? t.result : null;
  return (
    <>
      <Heading
        title={t.kind === "sync" ? "Индексация" : "Результат анализа"}
        sub={repos.find((repo) => repo.id === t.repository_id)?.name || ""}
      >
        <a className="secondary" href="#results">
          <History size={16} />
          История
        </a>
      </Heading>
      {err && <p className="error">{err}</p>}
      <div className="panel progressbox">
        <div>
          <Badge value={t.status} label={statuses[t.status]} />
          {t.stage !== statuses[t.status] && <span>{t.stage}</span>}
          {active(t) && (
            <button
              className="secondary"
              disabled={t.cancel_requested}
              onClick={() => cancel(t.id)}
            >
              {t.cancel_requested ? "Отменяется…" : "Отменить"}
            </button>
          )}
        </div>
        <progress value={t.progress} max={100} />
        {t.error && (
          <p role="alert" className="error">
            {t.error}
          </p>
        )}
      </div>
      {r && (
        <>
          <div className="resulttitle">
            <h2>{r.issue?.title || "Анализ текста"}</h2>
            <Badge value={r.predicted_label} />
            <strong>{(r.confidence * 100).toFixed(1)}%</strong>
          </div>
          <Panel title="Рекомендации" icon={Sparkles}>
            <article className="markdown">
              <ReactMarkdown>{r.answer}</ReactMarkdown>
              {r.warnings.map((x) => (
                <p className="notice" key={x}>
                  {x}
                </p>
              ))}
            </article>
          </Panel>
          <Panel
            title="Источники и связанные исправления"
            icon={GitPullRequest}
          >
            {r.sources.map((s) => (
              <div className="source" key={s.marker}>
                <small>
                  [{s.marker}] · {s.evidence_type}
                </small>
                <a href={s.source_url} target="_blank" rel="noreferrer">
                  {s.title} <ExternalLink size={13} />
                </a>
                <p>{s.text.slice(0, 300)}</p>
                {s.issue_url && (
                  <a href={s.issue_url} target="_blank" rel="noreferrer">
                    Issue ↗{" "}
                  </a>
                )}{" "}
                {s.pr_url && (
                  <a href={s.pr_url} target="_blank" rel="noreferrer">
                    Pull Request ↗
                  </a>
                )}
              </div>
            ))}
          </Panel>
        </>
      )}
      {t.kind === "sync" && t.status === "completed" && (
        <a className="primary" href={"#issues/" + t.repository_id}>
          Посмотреть Issues <ArrowRight size={16} />
        </a>
      )}
    </>
  );
}

function AddRepo({
  close,
  done,
}: {
  close: () => void;
  done: (r: Repo) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null),
    [url, U] = useState(""),
    [error, E] = useState(""),
    [busy, B] = useState(false);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  return (
    <dialog ref={dialog} onCancel={close}>
      <div className="panelhead">
        <h2>
          <FolderGit2 size={20} />
          Подключить репозиторий
        </h2>
        <button className="iconbtn" onClick={close} aria-label="Закрыть">
          <X />
        </button>
      </div>
      <form
        className="form"
        onSubmit={async (e) => {
          e.preventDefault();
          B(true);
          E("");
          try {
            done(await api<Repo>("/repositories", "POST", { url }));
          } catch (err) {
            E((err as Error).message);
          } finally {
            B(false);
          }
        }}
      >
        <label>
          URL публичного GitHub-репозитория
          <input
            autoFocus
            type="url"
            required
            value={url}
            onChange={(e) => U(e.target.value)}
            placeholder="https://github.com/owner/repository"
          />
        </label>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button className="primary" disabled={busy}>
          {busy ? <LoaderCircle className="spin" /> : <Plus />}Подключить
        </button>
      </form>
    </dialog>
  );
}

type Service = { name: string; ok: boolean; detail: string };
function App() {
  const [page, arg, sub] = useRoute(),
    [repos, R] = useState<Repo[]>([]),
    [tasks, T] = useState<Task[]>([]),
    [error, E] = useState(""),
    [actionError, AE] = useState(""),
    [loaded, L] = useState(false),
    [dialog, D] = useState(false),
    [menu, M] = useState(false),
    [busy, B] = useState(false);
  const version = useRef(0);
  const [services, setServices] = useState<Service[]>([]);
  const [checking, setChecking] = useState(false);
  const unhealthy = services.some(s => !s.ok);
  async function checkServices() {
    setChecking(true);
    try {
      setServices(await api<Service[]>("/health"));
    } catch {
      setServices([{ name: "API", ok: false, detail: "Не удалось получить состояние сервисов." }]);
    } finally {
      setChecking(false);
    }
  }
  useEffect(() => {
    checkServices();
    const timer = setInterval(checkServices, 120000);
    return () => clearInterval(timer);
  }, []);
  async function refresh() {
    const req = ++version.current;
    try {
      const [rs, ts] = await Promise.all([
        api<Repo[]>("/repositories"),
        api<Task[]>("/tasks"),
      ]);
      if (req === version.current) {
        R(rs);
        T(ts);
        E("");
        L(true);
      }
    } catch (e) {
      if (req === version.current) E((e as Error).message);
    }
  }
  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 4000);
    return () => clearInterval(id);
  }, []);
  useEffect(() => {
    M(false);
    AE("");
  }, [page, arg]);
  async function run(path: string) {
    B(true);
    AE("");
    try {
      const t = await api<Task>(path, "POST");
      await refresh();
      return t;
    } catch (e) {
      AE((e as Error).message);
    } finally {
      B(false);
    }
  }
  const sync = async (r: Repo) => {
    const t = await run("/repositories/" + r.id + "/sync");
    if (t) go("results/" + t.id);
  };
  const cancel = (id: string) => {
    void run("/tasks/" + id + "/cancel");
  };
  const selected = repos.find((r) => String(r.id) === arg);
  const route = links.find((l) => l[0] === page);
  return (
    <div className="shell">
      {menu && (
        <button
          className="scrim"
          aria-label="Закрыть меню"
          onClick={() => M(false)}
        />
      )}
      <aside className={menu ? "open" : ""}>
        <a className="brand" href="#dashboard">
          <span>
            <Navigation size={23} strokeWidth={2.5} />
          </span>
          IssuePilot
        </a>
        <div className="workspace">
          <span className="workspaceicon">
            <Layers3 size={16} />
          </span>
          <div>
            Рабочая область<small>Локальный проект</small>
          </div>
        </div>
        <div className="navlabel">НАВИГАЦИЯ</div>
        <nav>
          {links.map(([key, title, Icon]) => (
            <a
              key={key}
              href={"#" + key}
              className={page === key ? "current" : ""}
            >
              <Icon size={18} />
              {title}
              {page === key && <i />}
            </a>
          ))}
        </nav>
        <div className="sidefoot">
          <Terminal size={16} />
          <a href="/docs" target="_blank" rel="noreferrer">
            Документация API
          </a>
          <ArrowUpRight size={14} />
        </div>
      </aside>
      <div className="main">
        <header>
          <button
            className="mobile iconbtn"
            onClick={() => M(true)}
            aria-label="Меню"
          >
            <Menu />
          </button>
          <span>Рабочая область</span>
          <ChevronRight size={13} />
          <b>{route?.[1] || "Страница"}</b>
          <a href="#health" className={"connection " + (error || unhealthy ? "offline" : "")}>
            <i />
            {error
              ? "Ошибка загрузки"
              : checking || !services.length ? "Проверка…"
              : unhealthy ? "Есть проблемы" : "Сервисы доступны"}
          </a>
          <button className="iconbtn" onClick={() => { refresh(); checkServices(); }} title="Обновить данные">
            <RefreshCw size={15} />
          </button>
        </header>
        <main>
          {(error || actionError) && (
            <div className="error" role="alert">
              {actionError || error}{" "}
              <button
                onClick={() => {
                  AE("");
                  refresh();
                }}
              >
                Обновить
              </button>
            </div>
          )}
          {page === "health" ? (
            <>
              <Heading title="Диагностика" sub="Проверка соединений и файлов моделей без загрузки в память.">
                <button className="secondary" disabled={checking} onClick={checkServices}>
                  <RefreshCw size={16} className={checking ? "spin" : ""} />Проверить
                </button>
              </Heading>
              <Panel title="Состояние сервисов" icon={Activity}>
                <div className="tablewrap"><table>
                  <thead><tr><th>Компонент</th><th>Статус</th><th>Подробности</th></tr></thead>
                  <tbody>{services.map(s => <tr key={s.name}>
                    <td>{s.name}</td>
                    <td><Badge value={s.ok ? "completed" : "failed"} label={s.ok ? "Готов" : "Проверить"} /></td>
                    <td>{s.detail}</td>
                  </tr>)}</tbody>
                </table></div>
              </Panel>
              <p className="note">GitHub нужен для индексации, Ollama — для анализа. При отсутствии локальных весов BGE они загружаются при первом запуске.</p>
            </>
          ) : !loaded ? (
            <div className="note">
              {error
                ? "Не удалось загрузить рабочую область."
                : "Загрузка рабочей области…"}
            </div>
          ) : page === "dashboard" ? (
            <Dashboard
              repos={repos}
              tasks={tasks}
              sync={sync}
              cancel={cancel}
              add={() => D(true)}
              busy={busy}
            />
          ) : page === "repositories" ? (
            <>
              <Heading
                title={
                  arg
                    ? selected?.name || "Репозиторий не найден"
                    : "Репозитории"
                }
                sub={
                  arg
                    ? "Документация, Issues и состояние индекса."
                    : "Подключение публичных GitHub-репозиториев и управление индексами."
                }
              >
                {arg && selected ? (
                  <button
                    className="primary"
                    disabled={
                      busy ||
                      selected.sync_status === "running" ||
                      selected.sync_status === "queued"
                    }
                    onClick={() => sync(selected)}
                  >
                    <RefreshCw />
                    Обновить индекс
                  </button>
                ) : (
                  <button className="primary" onClick={() => D(true)}>
                    <Plus />
                    Добавить репозиторий
                  </button>
                )}
              </Heading>
              <Panel
                title={
                  arg ? "Состояние репозитория" : "Подключённые репозитории"
                }
                icon={FolderGit2}
              >
                <RepoTable
                  repos={arg ? (selected ? [selected] : []) : repos}
                  sync={sync}
                  busy={busy}
                />
              </Panel>
              {selected && (
                <>
                  <div className="filters">
                    <a
                      className="secondary"
                      href={selected.url}
                      target="_blank"
                      rel="noreferrer"
                    >
                      GitHub <ExternalLink size={15} />
                    </a>
                    <a className="secondary" href={"#issues/" + selected.id}>
                      Открыть Issues <ArrowRight size={15} />
                    </a>
                  </div>
                  <Panel title="Операции репозитория" icon={History}>
                    <TaskList
                      tasks={tasks.filter(
                        (t) => t.repository_id === selected.id,
                      )}
                      repos={repos}
                      cancel={cancel}
                    />
                  </Panel>
                </>
              )}
            </>
          ) : page === "issues" ? (
            <Issues key={arg} repos={repos} initial={Number(arg) || 0} />
          ) : page === "analysis" ? (
            <Analysis
              key={arg + "/" + sub}
              repos={repos}
              repoId={Number(arg) || 0}
              number={Number(sub) || 0}
            />
          ) : page === "results" ? (
            arg ? (
              <Detail key={arg} id={arg} repos={repos} cancel={cancel} />
            ) : (
              <>
                <Heading
                  title="Результаты"
                  sub="История последних анализов и синхронизаций."
                />
                <Panel title="Последние задачи" icon={History}>
                  <TaskList tasks={tasks} repos={repos} cancel={cancel} />
                </Panel>
              </>
            )
          ) : (
            <Empty title="Страница не найдена">
              <a href="#dashboard">На обзор</a>
            </Empty>
          )}
        </main>
      </div>
      {dialog && (
        <AddRepo
          close={() => D(false)}
          done={(r) => {
            D(false);
            refresh();
            go("repositories/" + r.id);
          }}
        />
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);

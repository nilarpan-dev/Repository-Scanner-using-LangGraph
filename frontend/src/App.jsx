import { useEffect, useState } from "react";

function parseEvidenceRef(ref) {
  const match = String(ref).match(/^(.+?):L(\d+)(?:-L(\d+))?$/);
  if (!match) return null;
  const start = Number(match[2]);
  const end = match[3] ? Number(match[3]) : start;
  return { path: match[1], start, end };
}

export default function App() {
  const [repoPath, setRepoPath] = useState(".");
  const [rebuild, setRebuild] = useState(false);
  const [threads, setThreads] = useState([]);
  const [activeThreadId, setActiveThreadId] = useState(null);

  const [messages, setMessages] = useState([]);
  const [toolCalls, setToolCalls] = useState([]);
  const [toolResults, setToolResults] = useState([]);
  const [evidenceRefs, setEvidenceRefs] = useState([]);

  const [input, setInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [indexBusy, setIndexBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const [inspectorTab, setInspectorTab] = useState("evidence");
  const [health, setHealth] = useState(null);
  const [indexReport, setIndexReport] = useState(null);
  const [filePreview, setFilePreview] = useState(null);

  async function loadHealth(currentRepo = repoPath) {
    try {
      const qs = currentRepo ? `?repo=${encodeURIComponent(currentRepo)}` : "";
      const res = await fetch(`/api/health${qs}`);
      const data = await res.json();
      if (res.ok) setHealth(data);
    } catch {
      setHealth(null);
    }
  }

  async function loadThreads() {
    try {
      const res = await fetch("/api/threads");
      const data = await res.json();
      if (res.ok) {
        setThreads(data.threads || []);
      }
    } catch {
      // Ignore transient load error
    }
  }

  async function selectThread(threadId) {
    setErrorMsg("");
    setActiveThreadId(threadId);
    setFilePreview(null);
    try {
      const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load thread.");
      setMessages(data.messages || []);
      setToolCalls(data.tool_calls || []);
      setToolResults(data.tool_results || []);
      setEvidenceRefs(data.evidence_refs || []);
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function handleNewThread() {
    setErrorMsg("");
    setFilePreview(null);
    try {
      const res = await fetch("/api/threads", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to create thread.");
      setActiveThreadId(data.thread_id);
      setMessages([]);
      setToolCalls([]);
      setToolResults([]);
      setEvidenceRefs([]);
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function handleDeleteThread(e, threadId) {
    e.stopPropagation();
    setErrorMsg("");
    try {
      const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}`, {
        method: "DELETE",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to delete thread.");

      if (activeThreadId === threadId) {
        setActiveThreadId(null);
        setMessages([]);
        setToolCalls([]);
        setToolResults([]);
        setEvidenceRefs([]);
        setFilePreview(null);
      }
      await loadThreads();
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function handleIndexRepo() {
    setErrorMsg("");
    setIndexBusy(true);
    try {
      const res = await fetch("/api/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo_path: repoPath, rebuild }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Indexing failed.");
      setIndexReport(data);
      setInspectorTab("system");
      await loadHealth(repoPath);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setIndexBusy(false);
    }
  }

  async function handleSendMessage(e) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || chatBusy) return;

    setErrorMsg("");
    setChatBusy(true);
    setInput("");

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          repo_path: repoPath,
          message: trimmed,
          thread_id: activeThreadId,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Chat request failed.");

      setActiveThreadId(data.thread_id);
      setMessages(data.messages || []);
      setToolCalls(data.tool_calls || []);
      setToolResults(data.tool_results || []);
      setEvidenceRefs(data.evidence_refs || []);
      await loadThreads();
    } catch (err) {
      setErrorMsg(err.message);
      setInput(trimmed);
    } finally {
      setChatBusy(false);
    }
  }

  async function handleOpenEvidence(ref) {
    const parsed = parseEvidenceRef(ref);
    if (!parsed) return;
    setErrorMsg("");
    try {
      const res = await fetch(
        `/api/file?repo_path=${encodeURIComponent(repoPath)}&path=${encodeURIComponent(parsed.path)}`
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not read file.");
      setFilePreview({
        ...data,
        highlightStart: parsed.start,
        highlightEnd: parsed.end,
      });
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  useEffect(() => {
    loadHealth(".");
    loadThreads();
  }, []);

  const visibleMessages = messages.filter((m) => m.role !== "tool");

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Codebase Detective</h1>
          <span className="badge">Read-Only</span>
          {health && (
            <span className={`badge ${health.groq_api_key_configured ? "ok" : "err"}`}>
              {health.groq_api_key_configured ? "Groq Ready" : "GROQ_API_KEY Missing"}
            </span>
          )}
        </div>

        <div className="repo-controls">
          <input
            type="text"
            value={repoPath}
            onChange={(e) => setRepoPath(e.target.value)}
            placeholder="Repository path (e.g. . or /path/to/repo)"
            aria-label="Repository path"
          />
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={rebuild}
              onChange={(e) => setRebuild(e.target.checked)}
            />
            Rebuild
          </label>
          <button onClick={handleIndexRepo} disabled={indexBusy} className="primary">
            {indexBusy ? "Indexing..." : "Index Repo"}
          </button>
          <button onClick={() => { loadHealth(repoPath); setInspectorTab("system"); }}>
            Health
          </button>
        </div>
      </header>

      {errorMsg && <div className="banner-error">{errorMsg}</div>}

      <div className="workspace">
        <aside className="sidebar">
          <div className="panel-header">
            <strong>Conversations</strong>
            <button onClick={handleNewThread}>+ New</button>
          </div>
          <div className="thread-list">
            {threads.length === 0 && (
              <div className="thread-meta" style={{ padding: 8 }}>
                No saved conversations yet.
              </div>
            )}
            {threads.map((t) => (
              <div
                key={t.thread_id}
                className={`thread-row ${activeThreadId === t.thread_id ? "active" : ""}`}
              >
                <button
                  className="thread-item"
                  onClick={() => selectThread(t.thread_id)}
                >
                  <div className="thread-preview">{t.preview}</div>
                  <div className="thread-meta">
                    {t.thread_id.slice(0, 14)} · {t.message_count} msgs · {t.evidence_count} refs
                  </div>
                </button>
                <button
                  className="thread-delete-btn"
                  title="Delete conversation"
                  aria-label={`Delete conversation ${t.thread_id}`}
                  onClick={(e) => handleDeleteThread(e, t.thread_id)}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        </aside>

        <main className="chat-pane">
          <div className="chat-header">
            <span>
              Thread:{" "}
              <code>{activeThreadId || "New conversation (created on first message)"}</code>
            </span>
            <span>{toolCalls.length} tool calls</span>
          </div>

          <div className="messages">
            {visibleMessages.length === 0 && (
              <div className="card">
                Ask a question about the repository—e.g.{" "}
                <em>"Where is scan_repository implemented and where is it called?"</em>
              </div>
            )}
            {visibleMessages.map((msg, i) => (
              <div key={i} className={`msg ${msg.role}`}>
                <div className="msg-role">{msg.role}</div>
                {msg.content || (msg.tool_calls ? "[Requested repository tools]" : "")}
              </div>
            ))}
          </div>

          <form className="chat-input-bar" onSubmit={handleSendMessage}>
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about architecture, functions, references, or flows..."
              disabled={chatBusy}
            />
            <button type="submit" className="primary" disabled={chatBusy || !input.trim()}>
              {chatBusy ? "Thinking..." : "Send"}
            </button>
          </form>
        </main>

        <aside className="inspector">
          <div className="tabs">
            <button
              className={`tab-btn ${inspectorTab === "evidence" ? "active" : ""}`}
              onClick={() => setInspectorTab("evidence")}
            >
              Evidence ({evidenceRefs.length})
            </button>
            <button
              className={`tab-btn ${inspectorTab === "tools" ? "active" : ""}`}
              onClick={() => setInspectorTab("tools")}
            >
              Tools ({toolResults.length})
            </button>
            <button
              className={`tab-btn ${inspectorTab === "system" ? "active" : ""}`}
              onClick={() => setInspectorTab("system")}
            >
              Index & Health
            </button>
          </div>

          <div className="inspector-body">
            {inspectorTab === "evidence" && (
              <>
                {evidenceRefs.length === 0 && (
                  <div className="card">No evidence references recorded yet.</div>
                )}
                {evidenceRefs.map((ev, idx) => (
                  <button
                    key={`${ev.tool_call_id}-${idx}`}
                    className="evidence-link"
                    onClick={() => handleOpenEvidence(ev.evidence_ref)}
                  >
                    <div>{ev.evidence_ref}</div>
                    <div className="thread-meta">tool: {ev.tool_name}</div>
                  </button>
                ))}
                {filePreview && (
                  <div className="card">
                    <div style={{ marginBottom: 6 }}>
                      <strong>{filePreview.relative_path}</strong> ({filePreview.language})
                    </div>
                    <div className="code-preview">
                      {filePreview.content.split("\n").map((line, idx) => {
                        const lineNo = idx + 1;
                        const hl =
                          lineNo >= filePreview.highlightStart &&
                          lineNo <= filePreview.highlightEnd;
                        return (
                          <div key={lineNo} className={`code-line ${hl ? "highlight" : ""}`}>
                            <span className="line-num">{lineNo}</span>
                            <span>{line || " "}</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </>
            )}

            {inspectorTab === "tools" && (
              <>
                {toolResults.length === 0 && (
                  <div className="card">No tool executions recorded yet.</div>
                )}
                {toolResults.map((res, idx) => {
                  const call = toolCalls.find((c) => c.tool_call_id === res.tool_call_id);
                  return (
                    <div key={`${res.record_id}-${idx}`} className="card">
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <strong>{res.tool_name}</strong>
                        <span className={`badge ${res.status === "success" ? "ok" : "err"}`}>
                          {res.status}
                        </span>
                      </div>
                      {call && (
                        <pre className="code-preview" style={{ marginTop: 6 }}>
                          {JSON.stringify(call.arguments, null, 2)}
                        </pre>
                      )}
                    </div>
                  );
                })}
              </>
            )}

            {inspectorTab === "system" && (
              <>
                {indexReport && (
                  <div className="card">
                    <strong>Last Index Report</strong>
                    <div className="thread-meta">Repo: {indexReport.repo_root}</div>
                    <div>Scanned: {indexReport.total_scanned}</div>
                    <div>Indexed: {indexReport.files_indexed} | Unchanged: {indexReport.files_unchanged}</div>
                    <div>Deleted: {indexReport.files_deleted} | Chunks added: {indexReport.chunks_added}</div>
                    <div>Total stored chunks: {indexReport.total_stored_chunks}</div>
                    <div>Duration: {indexReport.duration_seconds}s</div>
                  </div>
                )}
                {health && (
                  <div className="card">
                    <strong>System Health</strong>
                    <div className="thread-meta">Python: {health.python_version}</div>
                    <div>Indexed chunks: {health.indexed_chunks}</div>
                    <div className="thread-meta">Checkpoint DB: {health.checkpoint_db}</div>
                    {health.repository && (
                      <div className="thread-meta">
                        Repo files: {health.repository.total_files}
                      </div>
                    )}
                  </div>
                )}
              </>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

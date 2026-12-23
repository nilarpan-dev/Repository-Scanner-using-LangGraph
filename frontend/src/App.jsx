import { useEffect, useState } from "react";

function parseEvidenceRef(ref) {
  const match = String(ref).match(/^(.+?):L(\d+)(?:-L(\d+))?$/);
  if (!match) return null;
  const start = Number(match[2]);
  const end = match[3] ? Number(match[3]) : start;
  return { path: match[1], start, end };
}

const STARTER_QUERIES = [
  "Where is scan_repository defined and called?",
  "How does record_tool_results extract and deduplicate evidence_ref?",
  "How are sensitive files and symlinks blocked?",
];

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
  const [selectedRef, setSelectedRef] = useState("");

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
    setSelectedRef("");
    try {
      const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load case file.");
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
    setSelectedRef("");
    try {
      const res = await fetch("/api/threads", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to open new case.");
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
      if (!res.ok) throw new Error(data.detail || "Failed to close case.");

      if (activeThreadId === threadId) {
        setActiveThreadId(null);
        setMessages([]);
        setToolCalls([]);
        setToolResults([]);
        setEvidenceRefs([]);
        setFilePreview(null);
        setSelectedRef("");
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
      if (!res.ok) throw new Error(data.detail || "Archive indexing failed.");
      setIndexReport(data);
      setInspectorTab("system");
      await loadHealth(repoPath);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setIndexBusy(false);
    }
  }

  async function sendQuery(queryText) {
    const trimmed = queryText.trim();
    if (!trimmed || chatBusy) return;

    const previousMessages = messages;
    setErrorMsg("");
    setChatBusy(true);
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);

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
      if (!res.ok) throw new Error(data.detail || "Investigation failed.");

      setActiveThreadId(data.thread_id);
      setMessages(data.messages || []);
      setToolCalls(data.tool_calls || []);
      setToolResults(data.tool_results || []);
      setEvidenceRefs(data.evidence_refs || []);
      await loadThreads();
    } catch (err) {
      setMessages(previousMessages);
      setErrorMsg(err.message);
      setInput(trimmed);
    } finally {
      setChatBusy(false);
    }
  }

  async function handleSendMessage(e) {
    e.preventDefault();
    await sendQuery(input);
  }

  async function handleOpenEvidence(ref) {
    const parsed = parseEvidenceRef(ref);
    if (!parsed) return;
    setErrorMsg("");
    setSelectedRef(ref);
    try {
      const res = await fetch(
        `/api/file?repo_path=${encodeURIComponent(repoPath)}&path=${encodeURIComponent(parsed.path)}`
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not inspect exhibit.");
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
          <div className="brand-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="11" cy="11" r="7" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </div>
          <div className="brand-text">
            <h1>Codebase Detective</h1>
            <span className="brand-sub">Special Investigation Unit</span>
          </div>
          <span className="stamp brass">Read-Only</span>
          {health && (
            <span className={`stamp ${health.groq_api_key_configured ? "ok" : "err"}`}>
              {health.groq_api_key_configured ? "HQ Link: Online" : "HQ Key Missing"}
            </span>
          )}
        </div>

        <div className="repo-controls">
          <input
            type="text"
            value={repoPath}
            onChange={(e) => setRepoPath(e.target.value)}
            placeholder="Local path or GitHub URL (e.g. https://github.com/owner/repo)"
            aria-label="Repository path or GitHub URL"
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
            {indexBusy ? "Cataloging..." : "Index Archive"}
          </button>
          <button onClick={() => { loadHealth(repoPath); setInspectorTab("system"); }}>
            Diagnostics
          </button>
        </div>
      </header>

      {errorMsg && <div className="banner-error">{errorMsg}</div>}

      <div className="workspace">
        <aside className="sidebar">
          <div className="panel-header">
            <span className="panel-title">Case Files</span>
            <button onClick={handleNewThread}>+ New Case</button>
          </div>
          <div className="thread-list">
            {threads.length === 0 && (
              <div className="thread-meta" style={{ padding: 8 }}>
                No open case files yet.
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
                    #{t.thread_id.slice(0, 12)} · {t.message_count} logs · {t.evidence_count} clues
                  </div>
                </button>
                <button
                  className="thread-delete-btn"
                  title="Delete case file"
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
              CASE FILE:{" "}
              <code>{activeThreadId || "Unassigned (opens on first query)"}</code>
            </span>
            <span className="stamp">
              {toolCalls.length} {toolCalls.length === 1 ? "gadget" : "gadgets"} deployed
            </span>
          </div>

          <div className="messages">
            {visibleMessages.length === 0 && (
              <div className="briefing-card">
                <h2>Case Briefing</h2>
                <p>
                  Point the desk at any local repository, catalog the archive, and interrogate
                  the codebase. Every finding is backed by verified file and line clues.
                </p>
                <div className="starter-prompts">
                  {STARTER_QUERIES.map((q) => (
                    <button
                      key={q}
                      type="button"
                      className="starter-btn"
                      onClick={() => sendQuery(q)}
                      disabled={chatBusy}
                    >
                      &rarr; {q}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {visibleMessages.map((msg, i) => (
              <div key={i} className={`msg ${msg.role}`}>
                <div className="msg-role">
                  {msg.role === "user" ? "Investigator Query" : "Detective Findings"}
                </div>
                {msg.content || (msg.tool_calls ? "[Deploying repository inspection gadgets]" : "")}
              </div>
            ))}
            {chatBusy && (
              <div className="msg assistant thinking-msg">
                <div className="msg-role">Detective Findings</div>
                <span className="thinking-text">Thinking...</span>
              </div>
            )}
          </div>

          <form className="chat-input-bar" onSubmit={handleSendMessage}>
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Interrogate the codebase (functions, call chains, architecture)..."
              disabled={chatBusy}
            />
            <button type="submit" className="primary" disabled={chatBusy || !input.trim()}>
              {chatBusy ? "Investigating..." : "Investigate"}
            </button>
          </form>
        </main>

        <aside className="inspector">
          <div className="tabs">
            <button
              className={`tab-btn ${inspectorTab === "evidence" ? "active" : ""}`}
              onClick={() => setInspectorTab("evidence")}
            >
              Clues ({evidenceRefs.length})
            </button>
            <button
              className={`tab-btn ${inspectorTab === "tools" ? "active" : ""}`}
              onClick={() => setInspectorTab("tools")}
            >
              Gadgets ({toolResults.length})
            </button>
            <button
              className={`tab-btn ${inspectorTab === "system" ? "active" : ""}`}
              onClick={() => setInspectorTab("system")}
            >
              Archive & HQ
            </button>
          </div>

          <div className="inspector-body">
            {inspectorTab === "evidence" && (
              <>
                {evidenceRefs.length === 0 && (
                  <div className="card">
                    No clues logged yet. Ask a question to collect file &amp; line evidence.
                  </div>
                )}
                {evidenceRefs.map((ev, idx) => (
                  <button
                    key={`${ev.tool_call_id}-${idx}`}
                    className={`evidence-link ${selectedRef === ev.evidence_ref ? "selected" : ""}`}
                    onClick={() => handleOpenEvidence(ev.evidence_ref)}
                  >
                    <div className="tag-header">
                      <span>{ev.evidence_ref}</span>
                      <span className="tag-number">TAG #{String(idx + 1).padStart(2, "0")}</span>
                    </div>
                    <div className="thread-meta">gadget: {ev.tool_name}</div>
                  </button>
                ))}
                {filePreview && (
                  <div className="card">
                    <div className="tag-header" style={{ marginBottom: 8 }}>
                      <strong>Exhibit: {filePreview.relative_path}</strong>
                      <span className="stamp brass">{filePreview.language}</span>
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
                  <div className="card">No field gadgets have been deployed yet.</div>
                )}
                {toolResults.map((res, idx) => {
                  const call = toolCalls.find((c) => c.tool_call_id === res.tool_call_id);
                  return (
                    <div key={`${res.record_id}-${idx}`} className="card">
                      <div className="tag-header">
                        <strong>{res.tool_name}</strong>
                        <span className={`stamp ${res.status === "success" ? "ok" : "err"}`}>
                          {res.status === "success" ? "Verified" : "Failed"}
                        </span>
                      </div>
                      {call && (
                        <pre className="code-preview" style={{ marginTop: 8 }}>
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
                    <div className="tag-header" style={{ marginBottom: 6 }}>
                      <strong>Archive Index Report</strong>
                      <span className="stamp ok">Cataloged</span>
                    </div>
                    <div className="thread-meta">Repo: {indexReport.repo_root}</div>
                    <div>Scanned: {indexReport.total_scanned}</div>
                    <div>
                      Indexed: {indexReport.files_indexed} | Unchanged: {indexReport.files_unchanged}
                    </div>
                    <div>
                      Deleted: {indexReport.files_deleted} | Chunks added: {indexReport.chunks_added}
                    </div>
                    <div>Total stored chunks: {indexReport.total_stored_chunks}</div>
                    <div>Duration: {indexReport.duration_seconds}s</div>
                  </div>
                )}
                {health && (
                  <div className="card">
                    <div className="tag-header" style={{ marginBottom: 6 }}>
                      <strong>HQ Diagnostics</strong>
                      <span className="stamp ok">Operational</span>
                    </div>
                    <div className="thread-meta">Python: {health.python_version}</div>
                    <div>Indexed chunks: {health.indexed_chunks}</div>
                    <div className="thread-meta">Case Notebook: {health.checkpoint_db}</div>
                    {health.repository && (
                      <div className="thread-meta">
                        Target files: {health.repository.total_files}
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

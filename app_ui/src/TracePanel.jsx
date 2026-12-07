// Shows how the selected answer was produced: each tool call, its arguments,
// and the evidence it returned (SQL rows as a table, filing hits as cards).

const TOOL_LABELS = {
  query_sql: "Database query",
  search_filings: "Filing search",
  read_section: "Read filing section",
};

export default function TracePanel({ message }) {
  if (!message) {
    return (
      <aside className="trace">
        <h2>Trace &amp; evidence</h2>
        <p className="muted">Tool calls and the evidence behind each answer appear here.</p>
      </aside>
    );
  }

  const evidenceByCall = Object.fromEntries(message.evidence.map((e) => [e.call_id, e]));
  const { usage } = message;

  return (
    <aside className="trace">
      <h2>Trace &amp; evidence</h2>
      {message.steps.length === 0 && (
        <p className="muted">
          {message.status === "streaming" ? "Waiting for the agent…" : "No tools were called for this answer."}
        </p>
      )}
      <ol className="steps">
        {message.steps.map((step, i) => {
          const ev = evidenceByCall[step.call_id];
          return (
            <li key={step.call_id || i} className="step">
              <div className="step-head">
                <span>
                  <span className="step-num">{i + 1}</span>
                  <span className="step-label">{TOOL_LABELS[step.tool] || step.tool}</span>
                </span>
                {!ev && message.status === "streaming" ? (
                  <span className="muted small">running…</span>
                ) : (
                  <span className="tool muted">{step.tool}</span>
                )}
              </div>
              <Arguments tool={step.tool} value={step.arguments} />
              {ev && <Output tool={step.tool} value={ev.output} truncated={ev.truncated} />}
            </li>
          );
        })}
      </ol>
      {usage && <Usage usage={usage} />}
    </aside>
  );
}

// Run metrics: everything the backend measured for this answer (sent with `done`).
function Usage({ usage }) {
  const m = usage.metrics || {};
  const n = (x) => (x ?? 0).toLocaleString();
  const sec = (ms) => (ms == null ? "—" : `${(ms / 1000).toFixed(2)}s`);
  const cachedPct = usage.input_tokens ? Math.round((100 * (usage.cached_tokens ?? 0)) / usage.input_tokens) : 0;
  const r = m.retrieval || {};
  const byTool = Object.entries(m.by_tool || {});
  return (
    <div className="metrics">
      <h3>Run metrics</h3>
      <dl className="usage small">
        <dt>Status</dt>
        <dd>{usage.status}</dd>
        <dt>Latency</dt>
        <dd>{sec(usage.latency_ms)} total · {usage.turns} turn{usage.turns === 1 ? "" : "s"}</dd>
        <dt>First token</dt>
        <dd>{sec(usage.ttft_ms)} <span className="muted">(answer started at {sec(m.answer_start_ms)})</span></dd>
        {m.model_ms != null && (
          <>
            <dt>Time split</dt>
            <dd>model {sec(m.model_ms)} · tools {sec(m.tool_ms)}</dd>
          </>
        )}
        <dt>Calls</dt>
        <dd>
          {n(m.llm_calls)} model · {n(m.tool_calls)} tool
          {byTool.length > 0 && (
            <span className="muted"> ({byTool.map(([name, t]) => `${name} ${t.calls}× ${sec(t.ms)}`).join(", ")})</span>
          )}
        </dd>
        {r.searches > 0 && (
          <>
            <dt>Retrieval</dt>
            <dd>
              {n(r.searches)} search{r.searches === 1 ? "" : "es"} · {n(r.filings_searched)} filings · {n(r.hits_returned)} hits
              {r.sections_read ? ` · ${n(r.sections_read)} sections read` : ""}
            </dd>
          </>
        )}
        {(m.repeated_tool_calls > 0 || m.repeated_search_hits > 0 || m.tool_errors > 0) && (
          <>
            <dt>Waste</dt>
            <dd>
              {n(m.repeated_tool_calls)} repeated calls · {n(m.repeated_search_hits)} repeated hits · {n(m.tool_errors)} tool errors
            </dd>
          </>
        )}
        <dt>Input tokens</dt>
        <dd>
          {n(usage.input_tokens)} <span className="muted">({n(usage.cached_tokens)} cached, {cachedPct}% · {n(m.uncached_input_tokens)} uncached)</span>
        </dd>
        <dt>Output tokens</dt>
        <dd>
          {n(usage.output_tokens)} <span className="muted">({n(usage.reasoning_tokens)} reasoning · {n(m.answer_output_tokens)} in the answer)</span>
        </dd>
        {m.tool_output_tokens_est > 0 && (
          <>
            <dt>Tool output</dt>
            <dd>~{n(m.tool_output_tokens_est)} tokens{r.rerank_tokens_est ? <span className="muted"> · rerank ~{n(r.rerank_tokens_est)}</span> : null}</dd>
          </>
        )}
      </dl>
      {Array.isArray(m.llm) && m.llm.length > 0 && (
        <div className="table-wrap">
          <table className="calls">
            <thead>
              <tr><th>Model call</th><th>start</th><th>first token</th><th>duration</th><th>in / cached</th><th>out</th></tr>
            </thead>
            <tbody>
              {m.llm.map((c, i) => (
                <tr key={i}>
                  <td>{i + 1}</td>
                  <td>{sec(c.start_ms)}</td>
                  <td>{sec(c.ttft_ms)}</td>
                  <td>{sec(c.ms)}</td>
                  <td>{n(c.input_tokens)} / {n(c.cached_tokens)}</td>
                  <td>{n(c.output_tokens)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function Arguments({ tool, value }) {
  if (tool === "search_filings" && value && typeof value === "object") {
    const chips = [...(value.companies || []), ...(value.fiscal_years || []).map((y) => `FY${y}`),
      ...(value.items || []).map((it) => `Item ${String(it).replace(/^item\s*/i, "")}`)];
    return (
      <div className="args">
        <div className="query">“{value.query}”</div>
        <div className="chips">
          {chips.length ? chips.map((c) => <span key={c} className="chip">{c}</span>) : <span className="muted small">all filings</span>}
        </div>
      </div>
    );
  }
  if (tool === "read_section" && value && typeof value === "object") {
    return <div className="muted small">section {value.section_id}</div>;
  }
  // SQL reads better on its own than inside JSON.
  if (value && typeof value === "object" && typeof value.sql === "string") {
    const { sql, ...rest } = value;
    return (
      <>
        <pre className="code">{sql}</pre>
        {Object.keys(rest).length > 0 && <pre className="code">{JSON.stringify(rest, null, 2)}</pre>}
      </>
    );
  }
  return <pre className="code">{typeof value === "string" ? value : JSON.stringify(value, null, 2)}</pre>;
}

function Output({ tool, value, truncated }) {
  if (value && typeof value === "object" && typeof value.error === "string") {
    return <div className="error small">{value.error}</div>;
  }
  if (tool === "search_filings" && value && Array.isArray(value.results)) {
    return <SearchResults value={value} truncated={truncated} />;
  }
  if (tool === "read_section" && value && typeof value === "object" && value.section) {
    return <SectionResult value={value} truncated={truncated} />;
  }
  const table = asTable(value);
  return (
    <div className="output">
      {table ? (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>{table.columns.map((c) => <th key={c}>{c}</th>)}</tr>
            </thead>
            <tbody>
              {table.rows.map((row, i) => (
                <tr key={i}>{row.map((cell, j) => <td key={j}>{formatCell(cell)}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <pre className="code">{typeof value === "string" ? value : JSON.stringify(value, null, 2)}</pre>
      )}
      {truncated && <div className="note small">Output truncated.</div>}
    </div>
  );
}

function SearchResults({ value, truncated }) {
  return (
    <div className="output">
      {value.results.map((filing) => (
        <div key={filing.filing} className="filing">
          <div className="filing-name">{filing.filing}</div>
          {filing.hits.length === 0 && <div className="muted small">No passages.</div>}
          {filing.hits.map((hit, i) => (
            <details key={i} className="hit">
              <summary>
                <span className="chip">{hit.pages}</span>
                {hit.type === "table" && <span className="chip table-chip">table</span>}
                <span className="hit-section">{shortPath(hit.section)}</span>
              </summary>
              <div className="hit-text">{hit.text}</div>
            </details>
          ))}
        </div>
      ))}
      {value.note && <div className="note small">{value.note}</div>}
      {truncated && <div className="muted small">Passages shortened for display; the agent saw the full text.</div>}
    </div>
  );
}

function SectionResult({ value, truncated }) {
  return (
    <div className="output">
      <div className="filing-name">
        {value.filing} · <span className="chip">{value.pages}</span>
      </div>
      <div className="hit-section">{value.section}</div>
      {value.subsections ? (
        <ul className="subsections">
          {value.subsections.map((s) => (
            <li key={s.section_id}>
              <span className="chip">{s.pages}</span> {s.title}
            </li>
          ))}
        </ul>
      ) : (
        <details className="hit">
          <summary className="muted small">Show text</summary>
          <div className="hit-text">{value.text}</div>
        </details>
      )}
      {(truncated || value.truncated) && <div className="muted small">Text shortened for display.</div>}
    </div>
  );
}

// "Item 7. Management's Discussion … › Financial Results › Google Cloud" -> the last two parts.
function shortPath(path) {
  const parts = String(path || "").split(" › ");
  return parts.length > 2 ? `… › ${parts.slice(-2).join(" › ")}` : parts.join(" › ");
}

// Accepts {columns, rows} or a list of flat objects.
function asTable(value) {
  if (value && Array.isArray(value.columns) && Array.isArray(value.rows)) {
    return { columns: value.columns, rows: value.rows };
  }
  if (Array.isArray(value) && value.length && value.every((r) => r && typeof r === "object" && !Array.isArray(r))) {
    const columns = [...new Set(value.flatMap(Object.keys))];
    return { columns, rows: value.map((r) => columns.map((c) => r[c])) };
  }
  return null;
}

function formatCell(cell) {
  if (cell === null || cell === undefined) return "—";
  // Separators only on large numbers, so years stay "2025" while revenue gets "416,161,000,000".
  if (typeof cell === "number") return Math.abs(cell) >= 10000 ? cell.toLocaleString() : String(cell);
  if (typeof cell === "object") return JSON.stringify(cell);
  return String(cell);
}

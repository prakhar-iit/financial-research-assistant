import { useEffect, useRef, useState } from "react";
import { streamChat } from "./sse.js";
import TracePanel from "./TracePanel.jsx";
import Markdown from "./Markdown.jsx";

let nextId = 1;
const newId = () => `m${nextId++}`;

// Streamed text is shown only once it is this long, so the short sentence a model
// sometimes writes before calling a tool never flashes on screen.
const MIN_VISIBLE_DRAFT = 120;

// Typewriter reveal: streamed text appears at a steady reading pace instead of as fast
// as the model writes. If it falls behind, it speeds up so the backlog clears in about
// CATCH_UP_SECONDS, so long answers still finish soon after the model does.
const REVEAL_CHARS_PER_SECOND = 220;
const CATCH_UP_SECONDS = 3;

function useTypewriter(target, animate) {
  const [shown, setShown] = useState(animate ? 0 : target.length);
  const shownRef = useRef(shown);
  useEffect(() => {
    if (target.length < shownRef.current) shownRef.current = 0; // draft was replaced
    if (!animate) {
      shownRef.current = target.length;
      setShown(target.length);
      return;
    }
    let frame;
    let last = performance.now();
    const tick = (now) => {
      const backlog = target.length - shownRef.current;
      if (backlog <= 0) return;
      const speed = Math.max(REVEAL_CHARS_PER_SECOND, backlog / CATCH_UP_SECONDS);
      shownRef.current = Math.min(target.length, shownRef.current + Math.max(1, (speed * (now - last)) / 1000));
      last = now;
      setShown(Math.floor(shownRef.current));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, animate]);
  return target.slice(0, shown);
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [conversationId, setConversationId] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [showTrace, setShowTrace] = useState(false); // the trace panel opens only from its button
  const abortRef = useRef(null);
  const endRef = useRef(null);

  // Braces matter: newer browsers return a Promise from scrollIntoView, and React
  // would try to call any returned value as an effect cleanup.
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const updateMessage = (id, patch) =>
    setMessages((all) => all.map((m) => (m.id === id ? { ...m, ...patch(m) } : m)));

  async function send(text) {
    const question = (text ?? input).trim();
    if (!question || busy) return;
    const assistantId = newId();
    setMessages((all) => [
      ...all,
      { id: newId(), role: "user", content: question },
      { id: assistantId, role: "assistant", content: "", steps: [], evidence: [], status: "streaming" },
    ]);
    setSelectedId(assistantId);
    setInput("");
    setBusy(true);

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await streamChat({ question, conversationId, signal: controller.signal }, (event, data) => {
        switch (event) {
          case "meta":
            setConversationId(data.conversation_id);
            break;
          case "step":
            // Text written before a tool call is not the answer; drop that draft.
            updateMessage(assistantId, (m) => ({ steps: [...m.steps, data], content: "" }));
            break;
          case "token":
            updateMessage(assistantId, (m) => ({ content: m.content + data.delta }));
            break;
          case "evidence":
            updateMessage(assistantId, (m) => ({ evidence: [...m.evidence, data] }));
            break;
          case "answer":
            // The full answer replaces the streamed draft (it is the source of truth).
            updateMessage(assistantId, () => ({ content: data.content }));
            break;
          case "error":
            updateMessage(assistantId, () => ({ status: "error", error: data.message }));
            break;
          case "done":
            updateMessage(assistantId, (m) => ({
              status: m.status === "error" ? "error" : data.status,
              usage: data,
            }));
            break;
        }
      });
    } catch (err) {
      const stopped = err.name === "AbortError";
      updateMessage(assistantId, () => ({
        status: stopped ? "stopped" : "error",
        error: stopped ? "Stopped." : err.message,
      }));
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  }

  function newChat() {
    abortRef.current?.abort();
    setMessages([]);
    setConversationId(null);
    setSelectedId(null);
  }

  function onKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  const selected = messages.find((m) => m.id === selectedId);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <strong>10-K Research Assistant</strong>
          <span className="muted">Apple · Microsoft · Alphabet · FY2024–FY2025</span>
        </div>
        <div className="topbar-actions">
          <button className="secondary" onClick={newChat}>New chat</button>
          <button
            className={showTrace ? "" : "secondary"}
            aria-pressed={showTrace}
            onClick={() => setShowTrace((v) => !v)}
          >
            {showTrace ? "Hide trace" : "Trace"}
          </button>
        </div>
      </header>

      <main className={`layout ${showTrace ? "with-trace" : ""}`}>
        <section className="chat">
          <div className="messages">
            {messages.length === 0 && (
              <div className="empty muted">
                Ask about revenue, segments, regions, balance sheets, or anything in the 10-K filings.
              </div>
            )}
            {messages.map((m) =>
              m.role === "user" ? (
                <div key={m.id} className="msg user">{m.content}</div>
              ) : (
                <AssistantMessage
                  key={m.id}
                  message={m}
                  selected={m.id === selectedId}
                  onSelect={() => setSelectedId(m.id)}
                />
              )
            )}
            <div ref={endRef} />
          </div>

          <div className="composer">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKeyDown}
              placeholder="Ask a question… (Enter to send, Shift+Enter for a new line)"
              rows={2}
            />
            {busy ? (
              <button className="secondary" onClick={() => abortRef.current?.abort()}>Stop</button>
            ) : (
              <button onClick={() => send()} disabled={!input.trim()}>Send</button>
            )}
          </div>
        </section>

        {showTrace && <TracePanel message={selected} />}
      </main>
    </div>
  );
}

function AssistantMessage({ message, selected, onSelect }) {
  const { status, error, steps } = message;
  const target = status === "streaming" && message.content.length < MIN_VISIBLE_DRAFT ? "" : message.content;
  // Animate answers that arrive live in this session; stopped or failed runs show at once.
  const live = useRef(status === "streaming").current;
  const content = useTypewriter(target, live && status !== "error" && status !== "stopped");
  const revealing = status === "streaming" || content.length < target.length;
  return (
    <div className={`msg assistant ${selected ? "selected" : ""}`} onClick={onSelect}>
      {status === "streaming" && !content && (
        <div className="muted thinking">{steps.length ? "Working…" : "Thinking…"}</div>
      )}
      {content && (
        <div className={`answer markdown ${revealing ? "streaming" : ""}`}>
          <Markdown>{content}</Markdown>
        </div>
      )}
      {error && <div className="error">{error}</div>}
      {status === "max_turns" && <div className="note">Reached the step limit; answered from the evidence gathered.</div>}
    </div>
  );
}

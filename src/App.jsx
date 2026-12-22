import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowDown, ArrowRight, ArrowUp, BookOpen, Check, ChevronDown, Copy, FileText,
  ExternalLink, GraduationCap, History, Menu, MessageCircle, Moon, Plus, Search, ShieldCheck,
  Sparkles, Sun, ThumbsDown, ThumbsUp, X, Zap,
} from "lucide-react";
import { askAssistant, getHealth, getSourceUrl } from "./services/api";



const newConversation = () => ({
  id: crypto.randomUUID(),
  title: "New conversation",
  messages: [],
  updatedAt: Date.now(),
});

function App() {
  const [chats, setChats] = useState(() => {
    try { return JSON.parse(localStorage.getItem("academia-chats") || "[]"); } catch { return []; }
  });
  const [activeId, setActiveId] = useState(() => chats[0]?.id || null);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState(null);
  const suggestedQuestions = health?.questions || [];
  const [theme, setTheme] = useState(() => localStorage.getItem("academia-theme") || "dark");
  const [feedback, setFeedback] = useState(() => {
    try { return JSON.parse(localStorage.getItem("academia-feedback") || "{}"); } catch { return {}; }
  });
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [source, setSource] = useState(null);
  const [toast, setToast] = useState("");
  const messagesEnd = useRef(null);
  const inputRef = useRef(null);
  const activeChat = chats.find((chat) => chat.id === activeId);

  useEffect(() => {
    try { localStorage.setItem("academia-chats", JSON.stringify(chats)); }
    catch { setToast("Storage full. New messages are only available in this tab."); }
  }, [chats]);
  useEffect(() => {
    localStorage.setItem("academia-theme", theme);
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    localStorage.setItem("academia-feedback", JSON.stringify(feedback));
  }, [feedback]);
  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: "offline" }));
  }, []);
  useEffect(() => {
    const last = activeChat?.messages.at(-1);
    if (last?.sourceReply || last?.sources?.length) {
      document.getElementById(`sources-${last.id}`)?.scrollIntoView({ block: "start" });
      return;
    }
    messagesEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [activeChat?.messages, loading]);
  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(""), 2600);
    return () => clearTimeout(timer);
  }, [toast]);

  function startNewChat() {
    const chat = newConversation();
    setChats((previous) => [chat, ...previous]);
    setActiveId(chat.id);
    setDraft("");
    setError("");
    setSidebarOpen(false);
    setTimeout(() => inputRef.current?.focus(), 80);
  }

  function updateMessages(id, updater) {
    setChats((previous) => previous.map((chat) => chat.id === id
      ? { ...chat, messages: updater(chat.messages), updatedAt: Date.now() }
      : chat));
  }

  async function sendQuestion(value = draft) {
    const question = value.trim();
    if (!question || loading) return;
    const chat = activeChat || newConversation();
    if (!activeChat) {
      setChats((previous) => [chat, ...previous]);
      setActiveId(chat.id);
    }
    const userMessage = { id: crypto.randomUUID(), role: "user", content: question };
    const assistantId = crypto.randomUUID();
    const assistantMessage = { id: assistantId, role: "assistant", content: "", pending: true };
    const currentChat = activeChat || chat;
    setChats((previous) => previous.map((item) => item.id === currentChat.id
      ? {
          ...item,
          title: item.messages.length ? item.title : question.slice(0, 38),
          messages: [...item.messages, userMessage, assistantMessage],
          updatedAt: Date.now(),
        }
      : item));
    setDraft("");
    setError("");
    setLoading(true);
    try {
      const result = asksForSources(question) ? previousSources(currentChat.messages) : await askAssistant(question);
      updateMessages(currentChat.id, (messages) => messages.map((message) => message.id === assistantId
        ? {
            ...message,
            content: result.answer,
            sourceReply: !!result.sourceReply,
            answerType: result.answer_type || "document",
            answerNote: result.answer_note || "",
            sources: result.sources || [],
            followups: result.follow_up_questions || [],
            pending: false,
          }
        : message));
    } catch (requestError) {
      setError(requestError.message || "Something went wrong. Please try again.");
      updateMessages(currentChat.id, (messages) => messages.filter((message) => message.id !== assistantId));
    } finally {
      setLoading(false);
    }
  }

  function clearChat() {
    if (!activeChat) return;
    updateMessages(activeChat.id, () => []);
    setError("");
    setToast("Conversation cleared");
  }

  async function copyAnswer(text) {
    try {
      await navigator.clipboard.writeText(text);
      setToast("Answer copied");
    } catch {
      setToast("Could not copy to clipboard");
    }
  }

  function rateAnswer(messageId, rating) {
    setFeedback((previous) => ({
      ...previous,
      [messageId]: previous[messageId] === rating ? null : rating,
    }));
    setToast("Feedback saved on this device");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <button className="icon-btn mobile-menu" aria-label="Toggle conversation list" onClick={() => setSidebarOpen(!sidebarOpen)}><Menu size={19} /></button>
        <a className="brand" href="#home" onClick={() => setSidebarOpen(false)}>
          <span className="brand-mark"><GraduationCap size={19} strokeWidth={2.2} /></span>
          <span>ACADEMIA <b>AI</b></span>
        </a>
        <nav className="main-nav">
          <a href="#home">Home</a><a href="#ask">Ask AI</a><a href="#how-it-works">How it works</a><a href="#about">About</a>
        </nav>
        <div className="topbar-actions">
          <span className={`service-status ${health?.status === "ready" ? "online" : ""}`}><i />{health?.status === "ready" ? "PDF online" : "Service setup"}</span>
          <button className="icon-btn" aria-label="Toggle color theme" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}</button>
          <a href="#ask" className="topbar-cta" onClick={() => inputRef.current?.focus()}>Open assistant <ArrowRight size={15} /></a>
        </div>
      </header>

      <main>
        <section className="hero-section" id="home">
          <div className="hero-glow glow-one" /><div className="hero-glow glow-two" />
          <div className="hero-copy">
            <motion.div className="eyebrow" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}><span className="eyebrow-dot" /> YOUR ACADEMIC COMPANION</motion.div>
            <motion.h1 initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.08 }}>
              Your university rules.<br /><span>Simplified by AI.</span>
            </motion.h1>
            <motion.p initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.16 }}>
              Get clear, instant answers from official KLH academic regulations — with the source pages to back them up.
            </motion.p>
            <motion.div className="hero-actions" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.24 }}>
              <a className="primary-btn" href="#ask" onClick={() => setTimeout(() => inputRef.current?.focus(), 100)}>Start asking <ArrowRight size={17} /></a>
              <a className="text-link" href="#how-it-works">See how it works <ArrowDown size={15} /></a>
            </motion.div>
            <motion.div className="trust-line" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.32 }}>
              <span className="trust-icon"><ShieldCheck size={16} /></span> Grounded in official regulations <i /> Citations on every answer
            </motion.div>
          </div>
          <HeroVisual />
          <div className="hero-bottom">
            <span>BUILT FOR STUDENTS, GROUNDED IN POLICY</span>
            <span className="hero-bottom-line" />
            <span>Explore the KLH academic regulations</span>
          </div>
        </section>

        <section className="assistant-section" id="ask">
          <div className={`chat-sidebar-backdrop ${sidebarOpen ? "shown" : ""}`} onClick={() => setSidebarOpen(false)} />
          <aside className={`chat-sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
            <button className="new-chat-btn" onClick={startNewChat}><Plus size={17} /> New conversation</button>
            <div className="sidebar-label"><History size={14} /> RECENT CONVERSATIONS</div>
            <div className="history-list">
              {chats.filter((chat) => chat.messages.length).length ? chats.filter((chat) => chat.messages.length).map((chat) => (
                <button key={chat.id} className={`history-item ${activeId === chat.id ? "active" : ""}`} onClick={() => { setActiveId(chat.id); setSidebarOpen(false); }}>
                  <MessageCircle size={15} /><span>{chat.title}</span><ChevronDown size={13} className="history-arrow" />
                </button>
              )) : <p className="history-empty">Your conversations will appear here.</p>}
            </div>
            <div className="sidebar-footer">
              <div className="sidebar-doc"><div className="doc-icon"><FileText size={17} /></div><div><b>KLH Regulations</b><span>Official source document</span></div><ShieldCheck size={15} className="doc-verified" /></div>
              {health?.status === "setup_required" && <p className="setup-notice">The PDF is temporarily unavailable.</p>}
            </div>
          </aside>

          <div className="chat-main">
            <div className="chat-heading">
              <div className="chat-title-group">
                <span className="assistant-avatar"><Sparkles size={18} /></span>
                <div><h2>Ask Academia</h2><p><span className="live-dot" /> Search the full KLH PDF</p></div>
              </div>
              <div className="chat-heading-actions">
                {activeChat?.messages.length > 0 && <button className="quiet-btn" onClick={clearChat}>Clear chat</button>}
                <button className="icon-btn history-mobile" aria-label="Show conversation history" onClick={() => setSidebarOpen(true)}><History size={17} /></button>
              </div>
            </div>
            <div className="conversation">
              {!activeChat?.messages.length ? (
                <div className="welcome-state">
                  <motion.div className="welcome-orb" initial={{ scale: 0.8, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}><Sparkles size={24} /></motion.div>
                  <h3>What would you like to know?</h3>
                  <p>Select a question or type its number. Open a numbered citation to see the highlighted PDF lines.</p>
                  <div className="suggestion-grid">
                    {suggestedQuestions.map((question, index) => (
                      <motion.button key={question} style={{ gridColumn: "auto", fontSize: 12 }} className="suggestion-card" onClick={() => sendQuestion(question)} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.06 * index }}>
                        <span>{index + 1}. {question}</span><ArrowUp size={15} />
                      </motion.button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="messages-list">
                  <AnimatePresence initial={false}>
                    {activeChat.messages.map((message) => (
                      <motion.article id={`sources-${message.id}`} style={{ scrollMarginTop: 18 }} key={message.id} className={`message-row ${message.role}`} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.22 }}>
                        {message.role === "assistant" && <span className="message-avatar"><Sparkles size={15} /></span>}
                        <div className="message-content">
                          {message.role === "user" ? <div className="user-bubble">{message.content}</div> : (
                            <>
                              <div className="assistant-bubble">
                                {message.pending ? <div className="typing-state"><span /><span /><span /><em>Searching the KLH PDF…</em></div> : <p style={{ whiteSpace: "pre-line" }}>{message.content.split(/(\[\d+\])/g).map((part, idx) => {
                                  const match = /^\[(\d+)\]$/.exec(part);
                                  const ref = match && message.sources?.[Number(match[1])-1];
                                  if (!ref?.faq_id) return part;
                                  return <button key={idx} type="button" aria-label={`Open citation ${match[1]}, PDF page ${ref.page}`} onClick={() => setSource(ref)}
                                    style={{ color: "var(--accent-light)", background: "transparent", border: 0, padding: "0 3px", cursor: "pointer", fontWeight: 700, fontSize: "inherit", textDecoration: "underline" }}>{part}</button>;
                                })}</p>}
                              </div>
                              {!message.pending && (message.answerNote || message.answerType === 'external_unverified') && <div className={`answer-provenance ${message.answerType === "external_unverified" ? "unverified" : "external"}`}><ShieldCheck size={14} />{message.answerType === 'external_unverified' || /quota/i.test(message.answerNote || '') ? 'Unverified · Outside the KLH PDF' : message.answerNote}</div>}
                              {!message.pending && message.sources?.length > 0 && <div className="sources-label"><ShieldCheck size={13} /> {message.answerType === "external" ? "EXTERNAL SOURCES" : "KLH DOCUMENT SOURCES"}</div>}
                              {!message.pending && message.sources?.map((item, index) => <SourceCard key={`${item.url || item.page}-${index}`} expanded={message.sourceReply || item.pinpoint} source={item} onOpen={() => setSource(item)} />)}
                              {!message.pending && <div className="answer-tools">
                                <button onClick={() => copyAnswer(message.content)}><Copy size={13} /> Copy</button>
                                <span className="feedback-label">Helpful?</span>
                                <button className={feedback[message.id] === "up" ? "selected" : ""} aria-label="Thumbs up feedback" aria-pressed={feedback[message.id] === "up"} onClick={() => rateAnswer(message.id, "up")}><ThumbsUp size={13} /></button>
                                <button className={feedback[message.id] === "down" ? "selected" : ""} aria-label="Thumbs down feedback" aria-pressed={feedback[message.id] === "down"} onClick={() => rateAnswer(message.id, "down")}><ThumbsDown size={13} /></button>
                              </div>}
                              {!message.pending && message.followups?.length > 0 && <div className="followups"><span>KEEP EXPLORING</span>{message.followups.map((item) => <button key={item} onClick={() => sendQuestion(item)}>{item}<ArrowRight size={13} /></button>)}</div>}
                            </>
                          )}
                        </div>
                      </motion.article>
                    ))}
                  </AnimatePresence>
                  <div ref={messagesEnd} />
                </div>
              )}
            </div>
            <div className="composer-wrap">
              {error && <div className="inline-error"><span>{error}</span><button aria-label="Dismiss error" onClick={() => setError("")}><X size={14} /></button></div>}
              {activeChat?.messages.length > 0 && <select aria-label="Ask another question in this chat" disabled={loading} value="" onChange={e => sendQuestion(e.target.value)} style={{ width: "90%", minWidth: 0, margin: "4px 5%", padding: 8, background: "var(--panel-solid)", color: "var(--text)", border: "1px solid var(--line)", borderRadius: 8 }}>
                <option value="" disabled>Ask another question here · 1–10</option>
                {suggestedQuestions.map((q, i) => <option key={q} value={q}>{i+1}. {q}</option>)}
              </select>}
              <form className="composer" onSubmit={(event) => { event.preventDefault(); sendQuestion(); }}>
                <textarea ref={inputRef} value={draft} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendQuestion(); } }} placeholder="Type 1–10 or ask a question about the PDF…" rows={1} maxLength={1200} />
                <div className="composer-bottom"><span>KLH PDF · View highlighted lines to verify</span><button className="send-btn" type="submit" disabled={!draft.trim() || loading} aria-label="Send question">{loading ? <span className="send-spinner" /> : <ArrowUp size={18} />}</button></div>
              </form>
              <p className="disclaimer"><ShieldCheck size={12} /> AI can make mistakes. Always verify important decisions with the university.</p>
            </div>
          </div>
        </section>

        <section className="how-section" id="how-it-works">
          <div className="section-kicker"><span /> SIMPLE BY DESIGN</div>
          <div className="section-heading"><h2>From question to <em>confidence.</em></h2><p>Academic policies can be hard to navigate. We make the answers easier to find — and easier to trust.</p></div>
          <div className="steps-grid">
            <StepCard number="01" icon={<MessageCircle size={19} />} title="Ask a question" text="Type a question or select a suggested FAQ." />
            <StepCard number="02" icon={<Search size={19} />} title="We find the rule" text="Your question is matched to relevant passages in the official KLH regulations." />
            <StepCard number="03" icon={<BookOpen size={19} />} title="Get a grounded answer" text="Receive a clear explanation with source excerpts and page references you can inspect." />
          </div>
          <div className="feature-strip" id="about">
            <Feature icon={<Zap size={17} />} title="Fast clarity" text="Skip the document hunt" />
            <Feature icon={<ShieldCheck size={17} />} title="Policy-grounded" text="Answers tied to official text" />
            <Feature icon={<FileText size={17} />} title="Visible citations" text="See the page behind the answer" />
            <Feature icon={<Sparkles size={17} />} title="PDF search" text="Original passages and FAQs" />
          </div>
        </section>
      </main>
      <footer className="footer"><a className="brand" href="#home"><span className="brand-mark"><GraduationCap size={17} /></span><span>ACADEMIA <b>AI</b></span></a><span>Clarity for your academic journey.</span><span>KLH academic regulations · AI-assisted, source-grounded</span></footer>

      <AnimatePresence>
        {source && <motion.div className="modal-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setSource(null)}>
          <motion.div className="source-modal" initial={{ opacity: 0, y: 18, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 14 }} onClick={(event) => event.stopPropagation()}>
            <div className="modal-heading"><div><span className="doc-icon"><FileText size={17} /></span><div><b>{source.document}</b><span>{source.section} · Page {source.page}</span></div></div><button className="icon-btn" aria-label="Close source viewer" onClick={() => setSource(null)}><X size={18} /></button></div>
            {source.faq_id && <div style={{ padding: 16, overflow: "auto", flexShrink: 0, maxHeight: "46%" }}>
              <img src={`${import.meta.env.VITE_API_BASE_URL || ""}/api/evidence/${source.faq_id}.png`} alt={source.chunk} style={{ display: "block", width: "100%", background: "white" }} />
              <a style={{ display: "inline-block", marginTop: 10, color: "var(--accent-light)" }} href={getSourceUrl(source.page)} target="_blank" rel="noreferrer">Open full PDF · Page {source.page} ↗</a>
            </div>}
            <iframe style={{ minHeight: 0 }} title={`Source document page ${source.page}`} src={getSourceUrl(source.page)} />
          </motion.div>
        </motion.div>}
      </AnimatePresence>
      <AnimatePresence>{toast && <motion.div className="toast" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }}><Check size={15} />{toast}</motion.div>}</AnimatePresence>
    </div>
  );
}

function HeroVisual() {
  return <motion.div className="hero-art" initial={{ opacity: 0, scale: 0.94, x: 16 }} animate={{ opacity: 1, scale: 1, x: 0 }} transition={{ duration: 0.7, delay: 0.18 }}>
    <div className="art-halo" /><div className="art-grid" />
    <motion.div className="float-card float-document" animate={{ y: [0, -7, 0] }} transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}><span className="float-icon"><FileText size={16} /></span><span><b>Academic rules</b><small>Official document</small></span><ShieldCheck size={15} className="mini-check" /></motion.div>
    <motion.div className="float-card float-match" animate={{ y: [0, 6, 0] }} transition={{ duration: 4.6, repeat: Infinity, ease: "easeInOut" }}><span className="match-icon"><Search size={15} /></span><span><b>Policy passage found</b><small>Page-matched citations</small></span></motion.div>
    <div className="orb-core"><div className="orb-core-inner"><Sparkles size={43} strokeWidth={1.2} /></div><div className="orb-ring ring-one" /><div className="orb-ring ring-two" /><i className="orbit-dot dot-a" /><i className="orbit-dot dot-b" /><i className="orbit-dot dot-c" /></div>
    <div className="art-caption"><span className="caption-line" /><span>RETRIEVAL-AUGMENTED INTELLIGENCE</span></div>
  </motion.div>;
}

function asksForSources(text) {
  const q = text.toLowerCase().replace(/[?!.]+$/, "").replace(/\s+/g, " ").trim()
    .replace(/^(?:please |can you |could you )+/, "");
  return /^(?:(?:show|give|display|provide|list|share|open)(?: me)? )?(?:all )?(?:the |your |its )?(?:original |full |retrieved |pdf |citation |source )*(?:sources?|citations?|chunks?|passages?|references?|evidence)(?: for (?:this|that|it|the (?:previous )?answer))?$/.test(q)
    || /^(?:from )?where (?:(?:it|this|that|this answer) (?:is|was) (?:retrieved|taken|found)|did you (?:get|retrieve|find)|(?:is|was) (?:it|this|that|this answer|the answer) (?:retrieved|taken|found)|(?:is|was) (?:it|this|that))(?: (?:it|this|that|this answer|the answer|this information))?(?: from)?$/.test(q)
    || /^(?:what(?:'s| is) (?:the |your )?source|which page|what page is (?:it|this|that) on)$/.test(q);
}

function previousSources(messages) {
  const previous = [...messages].reverse().find(m => m.role === "assistant" && !m.pending && !m.sourceReply);
  const sources = previous?.sources || [];
  const answer = !previous ? "Ask a question first, then I can show its sources."
    : !sources.length ? "The previous answer has no saved sources."
    : sources[0].type === "web" ? "These are the external links from the previous answer."
    : sources[0].chunk ? "These are the PDF passages retrieved for the previous answer, in retrieval order."
    : "This older answer only saved excerpts. Ask the original question again to see full passages.";
  return { answer, sources, answer_type: previous?.answerType, sourceReply: true };
}

function SourceCard({ source, onOpen, expanded }) {
  const isExternal = source.type === "web";
  return <div className={`source-card ${isExternal ? "external-source-card" : ""}`}>
    <div className="source-card-icon">{isExternal ? <ExternalLink size={16} /> : <FileText size={17} />}</div>
    <div className="source-card-copy">
      <div><b>{isExternal ? source.title : source.section}</b><span>{isExternal ? source.domain : `PAGE ${source.page}`}</span></div>
      {source.chunk ? <details open={expanded || undefined} style={{ margin: "8px 0" }}>
        <summary style={{ cursor: "pointer", color: "var(--accent-light)", fontSize: 13, lineHeight: 1.6 }}>
          {source.pinpoint ? `[${source.source_number}] PDF extract` : `Chunk ${source.source_number} · Full retrieved text`}
        </summary>
        <blockquote style={{ margin: "8px 0", paddingLeft: 12, borderLeft: "2px solid var(--accent-light)", whiteSpace: "pre-wrap", overflowWrap: "anywhere", fontSize: 14, lineHeight: 1.65 }}>{source.chunk}</blockquote>
      </details> : null}
      {!expanded || !source.chunk ? <p>{source.excerpt || "Web source used to research this answer."}</p> : null}
      <small>{isExternal ? "External reference · not KLH policy" : source.document}</small>
    </div>
    {isExternal
      ? <a href={source.url} target="_blank" rel="noreferrer" className="view-source">Open source <ExternalLink size={13} /></a>
      : <button onClick={onOpen} className="view-source">{source.faq_id ? "View answer lines" : "View source"} <ArrowRight size={13} /></button>}
  </div>;
}

function StepCard({ number, icon, title, text }) {
  return <motion.div className="step-card" whileHover={{ y: -4 }} transition={{ duration: 0.2 }}><div className="step-card-top"><span className="step-icon">{icon}</span><span>{number}</span></div><h3>{title}</h3><p>{text}</p></motion.div>;
}

function Feature({ icon, title, text }) {
  return <div className="feature-item"><span>{icon}</span><div><b>{title}</b><small>{text}</small></div></div>;
}

export default App;

import React, { useState } from "react";

type ChatResponse = {
  answer: string;
};

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const App: React.FC = () => {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lang, setLang] = useState<"en-US" | "hi-IN">("en-US");
  const [isListening, setIsListening] = useState(false);
  const [file, setFile] = useState<File | null>(null);

  const handleMic = () => {
    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SpeechRecognition) {
      alert("Speech recognition is not supported in this browser.");
      return;
    }
    
    if (isListening) return; // Prevent multiple instances

    const recognition = new SpeechRecognition();
    recognition.lang = lang;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => setIsListening(true);
    recognition.onresult = (event: any) => {
      const transcript = event.results[0][0].transcript;
      setQuestion(prev => prev ? prev + " " + transcript : transcript);
    };
    recognition.onerror = () => setIsListening(false);
    recognition.onend = () => setIsListening(false);

    try {
      recognition.start();
    } catch (err) {
      setIsListening(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;

    setLoading(true);
    setError(null);
    setAnswer(null);

    try {
      const formData = new FormData();
      formData.append("question", question);
      formData.append("session_id", "default_session");
      if (file) {
        formData.append("file", file);
      }

      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error(`Backend error: ${res.status}`);
      }

      const data: ChatResponse = await res.json();
      setAnswer(data.answer);
    } catch (err: any) {
      setError(err.message ?? "Unexpected error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>Startup Mentor AI</h1>
          <p className="subtitle">
            Ask deep questions about your startup and get advice grounded in
            real startup case studies.
          </p>
        </div>
      </header>

      <main className="content">
        <section className="card input-card">
          <h2>Your Question</h2>
          <p className="helper-text">
            Describe your situation in detail: stage, product, target
            customers, current traction, and the main challenge you&apos;re
            facing.
          </p>
          <form onSubmit={handleSubmit} className="form">
            <div style={{ marginBottom: "10px", display: "flex", gap: "15px", alignItems: "center" }}>
              <strong>Speech Language:</strong>
              <label style={{ display: "flex", alignItems: "center", gap: "4px", cursor: "pointer" }}>
                <input
                  type="radio"
                  name="lang"
                  value="en-US"
                  checked={lang === "en-US"}
                  onChange={() => setLang("en-US")}
                />
                English
              </label>
              <label style={{ display: "flex", alignItems: "center", gap: "4px", cursor: "pointer" }}>
                <input
                  type="radio"
                  name="lang"
                  value="hi-IN"
                  checked={lang === "hi-IN"}
                  onChange={() => setLang("hi-IN")}
                />
                Hindi
              </label>
            </div>
            {file && (
              <div style={{ fontSize: "14px", color: "green", marginBottom: "8px" }}>
                📎 Attached: {file.name}
              </div>
            )}
            <div style={{ position: "relative" }}>
              <textarea
                className="textarea"
                rows={6}
                placeholder="Example: We're a B2B SaaS startup at $5k MRR struggling to move from founder-led sales to a repeatable sales process..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
              <label
                style={{
                  position: "absolute",
                  bottom: "16px",
                  right: "70px",
                  padding: "10px",
                  borderRadius: "50%",
                  background: "#e5e7eb",
                  color: "#374151",
                  cursor: "pointer",
                  boxShadow: "0 2px 4px rgba(0,0,0,0.1)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center"
                }}
                title="Attach PDF or Image"
              >
                📎
                <input
                  type="file"
                  accept=".pdf,image/png,image/jpeg,image/jpg"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      setFile(e.target.files[0]);
                    }
                  }}
                />
              </label>
              <button
                type="button"
                onClick={handleMic}
                title="Use Microphone"
                style={{
                  position: "absolute",
                  bottom: "16px",
                  right: "16px",
                  padding: "10px",
                  borderRadius: "50%",
                  border: "none",
                  background: isListening ? "#ef4444" : "#e5e7eb",
                  color: isListening ? "#fff" : "#374151",
                  cursor: "pointer",
                  boxShadow: "0 2px 4px rgba(0,0,0,0.1)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center"
                }}
              >
                {isListening ? "Listening..." : "🎤"}
              </button>
            </div>
            <div className="actions">
              <button
                type="submit"
                className="primary-button"
                disabled={loading}
              >
                {loading ? "Thinking like a mentor..." : "Get Mentor Advice"}
              </button>
            </div>
          </form>
          {error && <p className="error">{error}</p>}
        </section>

        <section className="card answer-card">
          <h2>Mentor Response</h2>
          {!answer && !loading && (
            <p className="placeholder">
              Your structured mentor answer will appear here, broken down into
              sections like <span>Understanding the Problem</span>,{" "}
              <span>Relevant Startup Case Study</span>, and{" "}
              <span>Action Plan</span>.
            </p>
          )}
          {answer && (
            <article
              className="answer-markdown"
              // We trust our own backend to send markdown; this keeps headings/styling.
              dangerouslySetInnerHTML={{ __html: markdownToHtml(answer) }}
            />
          )}
        </section>
      </main>

      <footer className="footer">
        <span className="badge">RAG over startup case studies</span>
      </footer>
    </div>
  );
};

// Minimal markdown renderer for the specific structure we expect.
function markdownToHtml(markdown: string): string {
  const lines = markdown.split("\n");
  const htmlLines: string[] = [];

  for (const line of lines) {
    if (line.startsWith("### ")) {
      htmlLines.push(`<h3>${escapeHtml(line.slice(4).trim())}</h3>`);
    } else if (line.startsWith("## ")) {
      htmlLines.push(`<h2>${escapeHtml(line.slice(3).trim())}</h2>`);
    } else if (line.startsWith("# ")) {
      htmlLines.push(`<h1>${escapeHtml(line.slice(2).trim())}</h1>`);
    } else if (line.match(/^\d+\.\s+/)) {
      // Convert numbered lists
      // Simple approach: wrap each line as <li> and let CSS style; not grouping into <ol> for simplicity
      const text = line.replace(/^\d+\.\s+/, "").trim();
      htmlLines.push(`<p class="list-item"><span class="list-bullet">•</span>${escapeHtml(text)}</p>`);
    } else if (line.startsWith("- ")) {
      const text = line.slice(2).trim();
      htmlLines.push(`<p class="list-item"><span class="list-bullet">•</span>${escapeHtml(text)}</p>`);
    } else if (line.trim() === "") {
      htmlLines.push("<br />");
    } else {
      htmlLines.push(`<p>${escapeHtml(line)}</p>`);
    }
  }

  return htmlLines.join("\n");
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

export default App;


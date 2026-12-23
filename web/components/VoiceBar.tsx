"use client";

import { useEffect, useRef, useState } from "react";

import { askChat } from "@/lib/api";
import { cleanForSpeech, resolveFocus, type Focus } from "@/lib/voice";
import { stripMarkdown } from "@/lib/text";

// Web Speech API chưa có trong lib DOM của TypeScript: khai báo phần dùng tới.
type Recognition = {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  onresult: ((e: { results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal: boolean }> }) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
};

function createRecognition(): Recognition | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { SpeechRecognition?: new () => Recognition; webkitSpeechRecognition?: new () => Recognition };
  const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
  return Ctor ? new Ctor() : null;
}

function speak(text: string) {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(cleanForSpeech(text));
  u.lang = "vi-VN";
  const vi = window.speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith("vi"));
  if (vi) u.voice = vi;
  window.speechSynthesis.speak(u);
}

type Status = "idle" | "listening" | "thinking";

export default function VoiceBar({ items, onFocus }: {
  items: { symbol: string; sector?: string | null }[];
  onFocus: (focus: Focus | null) => void;
}) {
  const [status, setStatus] = useState<Status>("idle");
  const [text, setText] = useState("");
  const [answer, setAnswer] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [supported, setSupported] = useState(false);
  const [speakOn, setSpeakOn] = useState(true);
  const rec = useRef<Recognition | null>(null);
  const session = useRef<string | undefined>(undefined);
  const itemsRef = useRef(items);
  itemsRef.current = items;

  useEffect(() => { setSupported(createRecognition() !== null); }, []);

  const ask = (question: string) => {
    const q = question.trim();
    if (!q) return;
    onFocus(resolveFocus(q, itemsRef.current));
    setStatus("thinking");
    setError(null);
    setAnswer(null);
    askChat(q, session.current)
      .then((r) => {
        session.current = r.session_id;
        setAnswer(r.answer);
        if (speakOn) speak(r.answer);
      })
      .catch((e: Error) => setError(e.message))
      .finally(() => setStatus("idle"));
  };

  const listen = () => {
    if (status === "listening") { rec.current?.stop(); return; }
    const r = createRecognition();
    if (!r) return;
    window.speechSynthesis?.cancel();
    r.lang = "vi-VN";
    r.interimResults = true;
    r.maxAlternatives = 1;
    let finalText = "";
    r.onresult = (e) => {
      let interim = "";
      for (let i = 0; i < e.results.length; i++) {
        const res = e.results[i];
        if (res.isFinal) finalText = res[0].transcript; else interim = res[0].transcript;
      }
      setText(finalText || interim);
    };
    r.onerror = (e) => setError(e.error === "not-allowed" ? "Trình duyệt chưa cho dùng micro." : `Lỗi nhận giọng nói: ${e.error}`);
    r.onend = () => {
      rec.current = null;
      setStatus("idle");
      if (finalText) ask(finalText);
    };
    rec.current = r;
    setText("");
    setError(null);
    setStatus("listening");
    r.start();
  };

  return (
    <section className="voice">
      {(answer || error || status === "thinking") && (
        <div className="voice-answer">
          {status === "thinking" && <p className="muted">Đang hỏi trợ lý…</p>}
          {error && <p className="error">{error}</p>}
          {answer && <p>{stripMarkdown(answer)}</p>}
        </div>
      )}
      <form onSubmit={(e) => { e.preventDefault(); ask(text); }}>
        {supported && (
          <button type="button" className={`mic ${status}`} onClick={listen}
            aria-label={status === "listening" ? "Dừng nghe" : "Hỏi bằng giọng nói"}>
            {status === "listening" ? "■" : "🎤"}
          </button>
        )}
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={supported ? "Bấm micro và hỏi, vd: ngân hàng hôm nay sao?" : "Hỏi trợ lý, vd: ngân hàng hôm nay sao?"}
        />
        <button type="button" className="speak" onClick={() => { setSpeakOn(!speakOn); window.speechSynthesis?.cancel(); }}
          aria-pressed={speakOn} title="Đọc câu trả lời">
          {speakOn ? "🔊" : "🔇"}
        </button>
      </form>
    </section>
  );
}

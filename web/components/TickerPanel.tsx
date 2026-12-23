"use client";

import { useEffect, useState } from "react";

import { explainMove, fetchHistory, summarizeNews, type HistoryRow } from "@/lib/api";
import type { MoveExplanation } from "@/lib/live";
import { formatBillion, type Tile } from "@/lib/mapLayout";
import { stripMarkdown } from "@/lib/text";
import { chartGeometry, lineColor, type Point } from "@/lib/intraday";

function Sparkline({ rows }: { rows: HistoryRow[] }) {
  if (rows.length < 2) return null;
  const closes = rows.map((r) => r.close);
  const min = Math.min(...closes);
  const max = Math.max(...closes);
  const w = 280;
  const h = 70;
  const pts = closes
    .map((c, i) => `${(i / (closes.length - 1)) * w},${h - ((c - min) / (max - min || 1)) * h}`)
    .join(" ");
  const up = closes[closes.length - 1] >= closes[0];
  return (
    <svg width={w} height={h} role="img" aria-label="Giá đóng cửa 30 phiên">
      <polyline points={pts} fill="none" stroke={up ? "#22c55e" : "#ef4444"} strokeWidth={2} />
    </svg>
  );
}

/** Đường giá trong phiên (thang gồm cả giá tham chiếu, vạch đứt là tham chiếu). */
function IntradayChart({ points, reference }: { points: Point[]; reference: number | null }) {
  const w = 280;
  const h = 80;
  const { line, ref } = chartGeometry(points, reference, w, h);
  if (line.length < 2) return null;
  const pts = line.map(([x, y]) => `${x + w / 2},${h - y}`).join(" ");
  return (
    <svg width={w} height={h} role="img" aria-label="Giá trong phiên">
      {ref !== null && (
        <line x1={0} x2={w} y1={h - ref} y2={h - ref} stroke="#6b7280" strokeDasharray="4 4" strokeWidth={1} />
      )}
      <polyline points={pts} fill="none" stroke={lineColor(points, reference)} strokeWidth={2} />
    </svg>
  );
}

function WhyMoved({ symbol, pushed }: { symbol: string; pushed: MoveExplanation | null }) {
  const [move, setMove] = useState<MoveExplanation | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "error">("idle");
  useEffect(() => { setMove(null); setState("idle"); }, [symbol]);
  const shown = move ?? pushed;
  const ask = () => {
    setState("loading");
    explainMove(symbol)
      .then((m) => { setMove(m); setState("idle"); })
      .catch(() => setState("error"));
  };
  return (
    <>
      <h3>Vì sao biến động?</h3>
      {shown && <div className="summary">{stripMarkdown(shown.text)}</div>}
      {shown && shown.news.length > 0 && (
        <ul className="sources">
          {shown.news.slice(0, 3).map((n, i) => (
            <li key={i}><a href={n.url} target="_blank" rel="noreferrer">{n.title}</a></li>
          ))}
        </ul>
      )}
      {state === "error" && <p className="error">Không giải thích được lúc này.</p>}
      <button className="link" onClick={ask} disabled={state === "loading"}>
        {state === "loading" ? "Đang phân tích…" : shown ? "Phân tích lại" : `Hỏi vì sao ${symbol} tăng/giảm`}
      </button>
      <p className="muted small">Dựa trên diễn biến VN30, cùng ngành và tin CafeF; không phải khuyến nghị.</p>
    </>
  );
}

export default function TickerPanel({ tile, intraday, watched, pushedMove, onToggleWatch, onClose }: {
  tile: Tile;
  intraday?: Point[];
  watched: boolean;
  pushedMove: MoveExplanation | null;
  onToggleWatch: () => void;
  onClose: () => void;
}) {
  const [history, setHistory] = useState<HistoryRow[]>([]);
  const [summary, setSummary] = useState<string | null>(null);
  const [sources, setSources] = useState<{ title?: string; url?: string }[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setHistory([]); setSummary(null); setSources([]); setError(null);
    fetchHistory(tile.symbol)
      .then((r) => alive && setHistory(r.history ?? []))
      .catch(() => {});
    summarizeNews(tile.symbol)
      .then((r) => { if (alive) { setSummary(r.answer); setSources(r.sources ?? []); } })
      .catch((e: Error) => alive && setError(e.message));
    return () => { alive = false; };
  }, [tile.symbol]);

  const pct = tile.percent_change;
  return (
    <aside className="panel">
      <header>
        <h2>{tile.symbol}</h2>
        <button className="watch" onClick={onToggleWatch} aria-pressed={watched}
          title="Nhận cảnh báo tin mới của mã này">
          {watched ? "★ Đang theo dõi" : "☆ Theo dõi"}
        </button>
        <button onClick={onClose} aria-label="Đóng">×</button>
      </header>
      <p className="stats">
        Giá {tile.close?.toLocaleString("vi-VN", { maximumFractionDigits: 0 }) ?? "—"} ·{" "}
        <span className={pct !== null && pct >= 0 ? "up" : "down"}>
          {pct === null ? "—" : `${pct > 0 ? "+" : ""}${pct.toFixed(2)}%`}
        </span>{" "}
        · GTGD {formatBillion(tile.trading_value)}
      </p>
      {intraday && intraday.length > 1 && (
        <>
          <h3>Trong phiên</h3>
          <IntradayChart points={intraday} reference={tile.reference} />
          <h3>30 phiên gần nhất</h3>
        </>
      )}
      <Sparkline rows={history} />
      <WhyMoved symbol={tile.symbol} pushed={pushedMove} />
      <h3>Tin tức CafeF</h3>
      {error && <p className="error">Không tóm tắt được: {error}</p>}
      {!error && summary === null && <p className="muted">Chatbot đang đọc tin…</p>}
      {summary && <div className="summary">{stripMarkdown(summary)}</div>}
      {sources.length > 0 && (
        <ul className="sources">
          {sources.slice(0, 5).map((s, i) => (
            <li key={i}>{s.url ? <a href={s.url} target="_blank" rel="noreferrer">{s.title || s.url}</a> : s.title}</li>
          ))}
        </ul>
      )}
    </aside>
  );
}

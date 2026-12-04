"use client";

import { useEffect, useState } from "react";

import { fetchHistory, summarizeNews, type HistoryRow } from "@/lib/api";
import { formatBillion, type Tile } from "@/lib/mapLayout";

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

export default function TickerPanel({ tile, watched, onToggleWatch, onClose }: {
  tile: Tile;
  watched: boolean;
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
      <Sparkline rows={history} />
      <h3>Tin tức CafeF</h3>
      {error && <p className="error">Không tóm tắt được: {error}</p>}
      {!error && summary === null && <p className="muted">Chatbot đang đọc tin…</p>}
      {summary && <div className="summary">{summary}</div>}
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

import type { IntradaySnapshot } from "./intraday.ts";
import type { MoveExplanation } from "./live.ts";
import type { Vn30Item } from "./mapLayout.ts";
import type { Holding, PortfolioAnalysis } from "./portfolio.ts";

const BASE = (process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8080").replace(/\/$/, "");
const KEY = process.env.NEXT_PUBLIC_API_KEY;

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (KEY) headers["X-API-Key"] = KEY;
  const res = await fetch(`${BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export type HistoryRow = { date: string; close: number; pct_change: number };

export type Vn30Snapshot = {
  group: string;
  items: Vn30Item[];
  source?: "live" | "daily";
  updated_at?: string;
  trading?: boolean;
};

export const fetchVn30 = () => call<Vn30Snapshot>("/market/vn30");

export const fetchIntraday = () => call<IntradaySnapshot>("/market/vn30/intraday");

/** URL luồng SSE; EventSource không gửi được header nên API key đi qua query. */
export function liveStreamUrl(since = 0): string {
  const params = new URLSearchParams({ since: String(since) });
  if (KEY) params.set("api_key", KEY);
  return `${BASE}/live/stream?${params}`;
}

export const fetchHistory = (symbol: string, days = 30) =>
  call<{ symbol: string; history: HistoryRow[] }>(`/stocks/${symbol}/history?days=${days}`);

export const summarizeNews = (symbol: string) =>
  call<{ answer: string; sources: { title?: string; url?: string }[] }>("/chat", {
    method: "POST",
    body: JSON.stringify({
      message: `Tóm tắt các tin tức CafeF mới nhất về mã ${symbol} và ảnh hưởng có thể tới giá.`,
      history: [],
    }),
  });

export const explainMove = (symbol: string) =>
  call<MoveExplanation>(`/stocks/${symbol}/explain-move`);

export const analyzePortfolio = (holdings: Holding[], summary = false) =>
  call<PortfolioAnalysis>("/portfolio/analyze", {
    method: "POST",
    body: JSON.stringify({ holdings, summary }),
  });

export const askChat = (message: string, sessionId?: string) =>
  call<{ session_id: string; answer: string; mode: string }>("/chat", {
    method: "POST",
    body: JSON.stringify({ message, session_id: sessionId }),
  });

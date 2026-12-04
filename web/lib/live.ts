// Hàm thuần cho phần thời gian thực: gộp cảnh báo tin, lọc theo danh sách theo dõi, ô nhấp nháy.

export type Direction = "tích cực" | "tiêu cực" | "trung tính";

export type Impact = {
  direction: Direction;
  strength: "mạnh" | "vừa" | "yếu";
  reason: string;
  by: "llm" | "sentiment";
};

export type NewsAlert = {
  id: number;
  url: string;
  title: string;
  symbols: string[];
  time_ts: number;
  collected_at_ts: number;
  impact: Impact;
};

export const PULSE_MS = 10 * 60_000;
export const MAX_ALERTS = 50;

export type MoveExplanation = {
  id?: number;
  symbol: string;
  text: string;
  by: "llm" | "template";
  generated_at: string;
  context: { percent_change: number | null; sector: string; sector_avg_pct: number | null; vn30_avg_pct: number | null };
  news: { title: string; url: string; time_ts: number; label: string }[];
};

/** Gộp phần tử mới (cảnh báo tin, giải thích biến động) theo id, mới nhất lên đầu. */
export function mergeAlerts<T extends { id?: number }>(current: T[], incoming: T[], max = MAX_ALERTS): T[] {
  const byId = new Map<number, T>();
  for (const a of [...current, ...incoming]) byId.set(a.id ?? 0, a);
  return [...byId.values()].sort((a, b) => (b.id ?? 0) - (a.id ?? 0)).slice(0, max);
}

/** Danh sách theo dõi rỗng nghĩa là theo dõi tất cả. */
export function matchesWatchlist(alert: NewsAlert, watchlist: string[]): boolean {
  return watchlist.length === 0 || alert.symbols.some((s) => watchlist.includes(s));
}

/** Mã nào đang nhấp nháy: có tin thu thập trong PULSE_MS gần nhất. Giữ tin mới nhất của mỗi mã. */
export function activePulses(
  alerts: NewsAlert[], nowMs: number, windowMs = PULSE_MS,
): Map<string, { direction: Direction; untilMs: number }> {
  const out = new Map<string, { direction: Direction; untilMs: number }>();
  const sorted = [...alerts].sort((a, b) => a.collected_at_ts - b.collected_at_ts);
  for (const a of sorted) {
    const untilMs = a.collected_at_ts * 1000 + windowMs;
    if (untilMs <= nowMs) continue;
    for (const s of a.symbols) out.set(s, { direction: a.impact.direction, untilMs });
  }
  return out;
}

export function impactColor(direction: Direction): string {
  if (direction === "tích cực") return "#22c55e";
  if (direction === "tiêu cực") return "#ef4444";
  return "#eab308";
}

/** Chỉ báo thông báo hệ thống cho tin vừa thu thập, không báo lại tin cũ khi mới mở trang. */
export function shouldNotify(alert: NewsAlert, watchlist: string[], nowMs: number, maxAgeMs = 5 * 60_000): boolean {
  return matchesWatchlist(alert, watchlist) && nowMs - alert.collected_at_ts * 1000 <= maxAgeMs;
}

/** Giải thích mới nhất của một mã trong danh sách đẩy qua luồng trực tiếp. */
export function latestMoveFor(moves: MoveExplanation[], symbol: string): MoveExplanation | null {
  return moves.filter((m) => m.symbol === symbol).sort((a, b) => (b.id ?? 0) - (a.id ?? 0))[0] ?? null;
}

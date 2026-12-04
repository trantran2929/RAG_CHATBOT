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

/** Gộp cảnh báo mới vào danh sách, bỏ trùng theo id, mới nhất lên đầu. */
export function mergeAlerts(current: NewsAlert[], incoming: NewsAlert[], max = MAX_ALERTS): NewsAlert[] {
  const byId = new Map<number, NewsAlert>();
  for (const a of [...current, ...incoming]) byId.set(a.id, a);
  return [...byId.values()].sort((a, b) => b.id - a.id).slice(0, max);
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

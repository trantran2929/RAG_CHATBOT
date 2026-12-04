// Danh mục ảo lưu trong trình duyệt (localStorage); backend chỉ tính toán, không lưu.

export type Holding = { symbol: string; quantity: number; avg_cost: number };

export type HoldingRow = Holding & {
  sector: string;
  price: number | null;
  market_value: number | null;
  pnl: number | null;
  pnl_pct: number | null;
  day_pnl: number | null;
  day_pct: number | null;
  weight: number | null;
};

export type PortfolioAnalysis = {
  holdings: HoldingRow[];
  total_value: number;
  total_cost: number;
  total_pnl: number;
  total_pnl_pct: number | null;
  day_pnl: number;
  day_pct: number | null;
  sector_weights: Record<string, number>;
  warnings: string[];
  updated_at: string;
  summary?: { text: string; by: "llm" | "template" };
};

export const PORTFOLIO_KEY = "vn30-portfolio";

/** Đọc ô nhập: mã 2–10 ký tự, số lượng > 0, giá vốn > 0 (chấp nhận "46,8" và "46.800"). */
export function parseHolding(symbol: string, quantity: string, cost: string): Holding | null {
  const sym = symbol.trim().toUpperCase();
  const toNum = (s: string) => {
    const t = s.trim();
    // "46.800" hoặc "1.000.000" là phân tách hàng nghìn kiểu VN; "46,8" là thập phân.
    const normalized = /^\d{1,3}(\.\d{3})+$/.test(t) ? t.replace(/\./g, "") : t.replace(",", ".");
    return Number(normalized);
  };
  const qty = toNum(quantity);
  const avg = toNum(cost);
  if (!/^[A-Z0-9]{2,10}$/.test(sym) || !(qty > 0) || !(avg > 0)) return null;
  return { symbol: sym, quantity: qty, avg_cost: avg };
}

/** Thêm mã; nếu đã có thì cộng số lượng và tính lại giá vốn bình quân. */
export function upsertHolding(list: Holding[], h: Holding): Holding[] {
  const cur = list.find((x) => x.symbol === h.symbol);
  if (!cur) return [...list, h];
  const qty = cur.quantity + h.quantity;
  const avg = (cur.quantity * cur.avg_cost + h.quantity * h.avg_cost) / qty;
  return list.map((x) => (x.symbol === h.symbol ? { symbol: h.symbol, quantity: qty, avg_cost: avg } : x));
}

export function removeHolding(list: Holding[], symbol: string): Holding[] {
  return list.filter((x) => x.symbol !== symbol);
}

export function formatVnd(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${(v / 1e9).toLocaleString("vi-VN", { maximumFractionDigits: 2 })} tỷ`;
  if (abs >= 1e6) return `${(v / 1e6).toLocaleString("vi-VN", { maximumFractionDigits: 1 })} tr`;
  return v.toLocaleString("vi-VN", { maximumFractionDigits: 0 });
}

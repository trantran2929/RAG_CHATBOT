// Hàm thuần cho bản đồ VN30 3D: xếp lưới, chiều cao theo giá trị giao dịch, màu theo % thay đổi.

export type Vn30Item = {
  symbol: string;
  sector?: string | null;
  close: number | null;
  reference: number | null;
  percent_change: number | null;
  volume: number | null;
  trading_value: number | null;
  trading_date: string | null;
};

export type Tile = Vn30Item & {
  x: number;
  z: number;
  height: number;
  color: string;
};

export const MIN_HEIGHT = 0.3;
export const MAX_HEIGHT = 6;
export const SPACING = 1.4;

/** Chiều cao theo căn bậc hai giá trị giao dịch để mã lớn không lấn hết các mã khác. */
export function tileHeight(value: number | null, maxValue: number): number {
  if (!value || value <= 0 || !maxValue || maxValue <= 0) return MIN_HEIGHT;
  const ratio = Math.sqrt(Math.min(value, maxValue) / maxValue);
  return MIN_HEIGHT + ratio * (MAX_HEIGHT - MIN_HEIGHT);
}

/** Xanh tăng, đỏ giảm, vàng đứng giá (|%| < 0.05), xám khi thiếu dữ liệu. Đậm dần tới ±4%. */
export function tileColor(pct: number | null): string {
  if (pct === null || pct === undefined || Number.isNaN(pct)) return "#6b7280";
  if (Math.abs(pct) < 0.05) return "#eab308";
  const t = Math.min(Math.abs(pct) / 4, 1);
  const light = Math.round(62 - t * 27); // 62% -> 35%
  return pct > 0 ? `hsl(142, 70%, ${light}%)` : `hsl(0, 75%, ${light}%)`;
}

/** Xếp các mã vào lưới gần vuông, giữ thứ tự giá trị giao dịch giảm dần, tâm lưới ở gốc tọa độ. */
export function layoutTiles(items: Vn30Item[]): Tile[] {
  const sorted = [...items].sort(
    (a, b) => (b.trading_value ?? 0) - (a.trading_value ?? 0),
  );
  const cols = Math.max(1, Math.ceil(Math.sqrt(sorted.length)));
  const rows = Math.ceil(sorted.length / cols);
  const maxValue = Math.max(0, ...sorted.map((i) => i.trading_value ?? 0));
  return sorted.map((item, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    return {
      ...item,
      x: (col - (cols - 1) / 2) * SPACING,
      z: (row - (rows - 1) / 2) * SPACING,
      height: tileHeight(item.trading_value, maxValue),
      color: tileColor(item.percent_change),
    };
  });
}

export function formatBillion(value: number | null): string {
  if (!value) return "—";
  return `${(value / 1e9).toLocaleString("vi-VN", { maximumFractionDigits: 1 })} tỷ`;
}

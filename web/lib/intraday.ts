// Hàm thuần cho "dòng chạy" giá trong phiên vẽ trên từng ô của bản đồ 3D.

/** Một điểm: [epoch giây, giá VNĐ]. */
export type Point = [number, number];

export type IntradaySnapshot = {
  group: string;
  step_min: number;
  session_date: string | null;
  updated_at?: string;
  series: Record<string, Point[]>;
};

export const CHART_WIDTH = 1.0;
export const CHART_HEIGHT = 0.65;
/** Hai điểm cách nhau quá khoảng này coi như khác phiên (qua đêm), không nối tiếp. */
const SAME_SESSION_SEC = 6 * 3600;

/** Nối giá mới nhất từ luồng trực tiếp vào cuối đường giá; trong cùng bước thì thay điểm cuối. */
export function appendLive(points: Point[], tsSec: number, price: number | null, stepSec = 300): Point[] {
  if (price === null || !Number.isFinite(price) || points.length === 0) return points;
  const [lastTs] = points[points.length - 1];
  if (tsSec <= lastTs || tsSec - lastTs > SAME_SESSION_SEC) return points;
  const prevTs = points.length > 1 ? points[points.length - 2][0] : -Infinity;
  if (tsSec - prevTs < stepSec) return [...points.slice(0, -1), [tsSec, price]];
  return [...points, [tsSec, price]];
}

/**
 * Tọa độ cục bộ [x, y, 0] của đường giá trong khung rộng `width`, cao `height`
 * (x từ -width/2 tới width/2 theo thứ tự điểm, y từ 0 tới height). Thang giá gồm
 * cả giá tham chiếu để đường tham chiếu nằm trong khung. Trả `ref` là y của giá tham chiếu.
 */
export function chartGeometry(
  points: Point[], reference: number | null, width = CHART_WIDTH, height = CHART_HEIGHT,
): { line: [number, number, number][]; ref: number | null } {
  if (points.length < 2) return { line: [], ref: null };
  const prices = points.map((p) => p[1]);
  const hasRef = reference !== null && Number.isFinite(reference) && reference > 0;
  const lo = Math.min(...prices, ...(hasRef ? [reference as number] : []));
  const hi = Math.max(...prices, ...(hasRef ? [reference as number] : []));
  const span = hi - lo || 1;
  const y = (px: number) => (hi === lo ? height / 2 : ((px - lo) / span) * height);
  const line = points.map((p, i): [number, number, number] => [
    (i / (points.length - 1) - 0.5) * width, y(p[1]), 0,
  ]);
  return { line, ref: hasRef ? y(reference as number) : null };
}

/** Màu đường: xanh khi giá cuối trên tham chiếu, đỏ khi dưới, vàng khi bằng/thiếu tham chiếu. */
export function lineColor(points: Point[], reference: number | null): string {
  if (!points.length || reference === null || !Number.isFinite(reference)) return "#facc15";
  const last = points[points.length - 1][1];
  if (last > reference) return "#4ade80";
  if (last < reference) return "#f87171";
  return "#facc15";
}

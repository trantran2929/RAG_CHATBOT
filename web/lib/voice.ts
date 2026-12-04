// Hàm thuần cho hỏi đáp bằng giọng nói: nhận ra mã/ngành trong câu hỏi, tính điểm camera bay tới,
// làm sạch câu trả lời trước khi đọc.

export type Focus = { label: string; symbols: string[] };
type TileLike = { symbol: string; sector?: string | null; x: number; z: number; height: number };

// Từ khóa nói (đã bỏ dấu) -> tên ngành như backend trả về trong trường `sector`.
const SECTOR_WORDS: [RegExp, string][] = [
  [/ngan hang|bank/, "Ngân hàng"],
  [/bat dong san|dia oc|nha dat|bds|du lich/, "Bất động sản, du lịch"],
  [/chung khoan|cong ty chung khoan/, "Chứng khoán"],
  [/thep|vat lieu/, "Thép, vật liệu"],
  [/cao su|khu cong nghiep/, "Cao su, khu công nghiệp"],
  [/dau khi|xang dau|nang luong|khi dot/, "Dầu khí, năng lượng"],
  [/ban le|tieu dung|thuc pham|sua/, "Tiêu dùng, bán lẻ"],
  [/cong nghe|phan mem/, "Công nghệ"],
  [/hang khong|van tai|may bay/, "Hàng không, vận tải"],
  [/bao hiem/, "Bảo hiểm"],
];

export function stripAccents(text: string): string {
  return text.normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/g, "d").replace(/Đ/g, "D").toLowerCase();
}

/** Mã VN30 được nhắc tên (ưu tiên) hoặc ngành được nhắc; null nếu câu hỏi không nhắm vào mã nào. */
export function resolveFocus(text: string, items: { symbol: string; sector?: string | null }[]): Focus | null {
  const upper = text.toUpperCase();
  const named = items
    .map((i) => i.symbol)
    .filter((s) => new RegExp(`(^|[^A-Z0-9])${s}([^A-Z0-9]|$)`).test(upper));
  if (named.length > 0) return { label: named.join(", "), symbols: named };
  const plain = stripAccents(text);
  for (const [re, sector] of SECTOR_WORDS) {
    if (!re.test(plain)) continue;
    const symbols = items.filter((i) => i.sector === sector).map((i) => i.symbol);
    if (symbols.length > 0) return { label: sector, symbols };
  }
  return null;
}

/** Điểm nhìn (tâm nhóm ô) và vị trí camera đủ xa để thấy cả nhóm; null nếu không có ô nào. */
export function focusTarget(tiles: TileLike[], symbols: string[]) {
  const group = tiles.filter((t) => symbols.includes(t.symbol));
  if (group.length === 0) return null;
  const cx = group.reduce((s, t) => s + t.x, 0) / group.length;
  const cz = group.reduce((s, t) => s + t.z, 0) / group.length;
  const cy = group.reduce((s, t) => s + t.height, 0) / group.length / 2;
  const spread = Math.max(...group.map((t) => Math.hypot(t.x - cx, t.z - cz)));
  const dist = Math.max(6, spread * 2.2 + 5);
  return {
    target: [cx, cy, cz] as [number, number, number],
    camera: [cx + dist * 0.45, cy + dist * 0.75, cz + dist * 0.7] as [number, number, number],
  };
}

/** Bỏ markdown, link, ký hiệu để giọng đọc không đọc "sao sao", "thăng". */
export function cleanForSpeech(text: string): string {
  return text
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/[*_`#>|]/g, "")
    .replace(/^\s*[-•]\s+/gm, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 1200);
}

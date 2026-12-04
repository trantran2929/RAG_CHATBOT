"use client";

import { useEffect, useState } from "react";

import { analyzePortfolio } from "@/lib/api";
import {
  PORTFOLIO_KEY, formatVnd, parseHolding, removeHolding, upsertHolding,
  type Holding, type PortfolioAnalysis,
} from "@/lib/portfolio";

function Pct({ v }: { v: number | null }) {
  if (v === null) return <span>—</span>;
  return <span className={v >= 0 ? "up" : "down"}>{`${v > 0 ? "+" : ""}${v.toFixed(2)}%`}</span>;
}

function Money({ v }: { v: number | null }) {
  if (v === null) return <span>—</span>;
  return <span className={v >= 0 ? "up" : "down"}>{`${v > 0 ? "+" : ""}${formatVnd(v)}`}</span>;
}

export default function PortfolioPanel({ refreshKey, onSelect, onClose }: {
  refreshKey: string | undefined; // đổi mỗi khi có giá mới qua luồng trực tiếp
  onSelect: (symbol: string) => void;
  onClose: () => void;
}) {
  const [holdings, setHoldings] = useState<Holding[]>([]);
  const [form, setForm] = useState({ symbol: "", quantity: "", cost: "" });
  const [formError, setFormError] = useState<string | null>(null);
  const [data, setData] = useState<PortfolioAnalysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<string | null>(null);
  const [summarizing, setSummarizing] = useState(false);

  useEffect(() => {
    try { setHoldings(JSON.parse(localStorage.getItem(PORTFOLIO_KEY) ?? "[]")); } catch { /* bỏ qua */ }
  }, []);

  const save = (next: Holding[]) => {
    setHoldings(next);
    localStorage.setItem(PORTFOLIO_KEY, JSON.stringify(next));
  };

  useEffect(() => {
    if (holdings.length === 0) { setData(null); return; }
    let alive = true;
    analyzePortfolio(holdings)
      .then((r) => { if (alive) { setData(r); setError(null); } })
      .catch((e: Error) => alive && setError(e.message));
    return () => { alive = false; };
  }, [holdings, refreshKey]);

  const add = (e: React.FormEvent) => {
    e.preventDefault();
    const h = parseHolding(form.symbol, form.quantity, form.cost);
    if (!h) { setFormError("Nhập mã, số lượng và giá vốn hợp lệ."); return; }
    setFormError(null);
    save(upsertHolding(holdings, h));
    setForm({ symbol: "", quantity: "", cost: "" });
  };

  const summarize = () => {
    setSummarizing(true);
    analyzePortfolio(holdings, true)
      .then((r) => { setData(r); setSummary(r.summary?.text ?? null); })
      .catch((e: Error) => setSummary(`Không tóm tắt được: ${e.message}`))
      .finally(() => setSummarizing(false));
  };

  return (
    <aside className="panel portfolio">
      <header>
        <h2>Danh mục của tôi</h2>
        <button onClick={onClose} aria-label="Đóng">×</button>
      </header>
      <p className="muted small">Lưu trên trình duyệt này, không gửi lên máy chủ để lưu.</p>

      {data && (
        <div className="totals">
          <div><span className="muted">Giá trị</span><strong>{formatVnd(data.total_value)}</strong></div>
          <div><span className="muted">Trong phiên</span><strong><Money v={data.day_pnl} /> (<Pct v={data.day_pct} />)</strong></div>
          <div><span className="muted">So với vốn</span><strong><Money v={data.total_pnl} /> (<Pct v={data.total_pnl_pct} />)</strong></div>
        </div>
      )}
      {error && <p className="error">Không tính được: {error}</p>}

      {holdings.length > 0 && (
        <table className="holdings">
          <thead>
            <tr><th>Mã</th><th>SL</th><th>Giá</th><th>Phiên</th><th>Lãi/lỗ</th><th>TT</th><th /></tr>
          </thead>
          <tbody>
            {holdings.map((h) => {
              const r = data?.holdings.find((x) => x.symbol === h.symbol);
              return (
                <tr key={h.symbol}>
                  <td><button className="sym" onClick={() => onSelect(h.symbol)}>{h.symbol}</button></td>
                  <td>{h.quantity.toLocaleString("vi-VN")}</td>
                  <td>{r?.price ? formatVnd(r.price) : "—"}</td>
                  <td><Pct v={r?.day_pct ?? null} /></td>
                  <td><Pct v={r?.pnl_pct ?? null} /></td>
                  <td>{r?.weight === null || r?.weight === undefined ? "—" : `${Math.round(r.weight * 100)}%`}</td>
                  <td><button className="remove" onClick={() => save(removeHolding(holdings, h.symbol))} aria-label={`Xóa ${h.symbol}`}>×</button></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      <form className="add" onSubmit={add}>
        <input placeholder="Mã" value={form.symbol} onChange={(e) => setForm({ ...form, symbol: e.target.value })} />
        <input placeholder="Số lượng" inputMode="numeric" value={form.quantity} onChange={(e) => setForm({ ...form, quantity: e.target.value })} />
        <input placeholder="Giá vốn (vd 46,8)" inputMode="decimal" value={form.cost} onChange={(e) => setForm({ ...form, cost: e.target.value })} />
        <button type="submit">Thêm</button>
      </form>
      {formError && <p className="error small">{formError}</p>}

      {data && data.warnings.length > 0 && (
        <>
          <h3>Rủi ro tập trung</h3>
          <ul className="warnings">{data.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
        </>
      )}

      {holdings.length > 0 && (
        <>
          <h3>Tóm tắt phiên</h3>
          {summary && <div className="summary">{summary}</div>}
          <button className="link" onClick={summarize} disabled={summarizing}>
            {summarizing ? "Đang tóm tắt…" : summary ? "Tóm tắt lại" : "Tóm tắt phiên hôm nay"}
          </button>
        </>
      )}
      <p className="muted small">Theo dõi tham khảo, không phải khuyến nghị mua/bán hay cơ cấu danh mục.</p>
    </aside>
  );
}

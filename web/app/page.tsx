"use client";

import dynamic from "next/dynamic";
import { useEffect, useMemo, useState } from "react";

import TickerPanel from "@/components/TickerPanel";
import { fetchVn30 } from "@/lib/api";
import { layoutTiles, type Vn30Item } from "@/lib/mapLayout";

const Vn30Map = dynamic(() => import("@/components/Vn30Map"), { ssr: false });

const REFRESH_MS = 60_000;

export default function Home() {
  const [items, setItems] = useState<Vn30Item[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    const load = () =>
      fetchVn30()
        .then((r) => { setItems(r.items ?? []); setError(null); })
        .catch((e: Error) => setError(e.message))
        .finally(() => setLoaded(true));
    load();
    const id = setInterval(load, REFRESH_MS);
    return () => clearInterval(id);
  }, []);

  const tiles = useMemo(() => layoutTiles(items), [items]);
  const tile = tiles.find((t) => t.symbol === selected) ?? null;
  const date = items.find((i) => i.trading_date)?.trading_date?.slice(0, 10);

  return (
    <main>
      <div className="title">
        <h1>Bản đồ VN30</h1>
        <p>Chiều cao: giá trị giao dịch phiên · Màu: % thay đổi {date ? `· ${date}` : ""}</p>
        {error && <p className="error">Không tải được dữ liệu: {error}</p>}
        {!loaded && <p>Đang tải dữ liệu VN30 từ backend…</p>}
        {!error && loaded && items.length === 0 && (
          <p className="error">Backend trả về danh sách VN30 rỗng.</p>
        )}
      </div>
      <Vn30Map tiles={tiles} selected={selected} onSelect={setSelected} />
      {tile && <TickerPanel tile={tile} onClose={() => setSelected(null)} />}
      <p className="disclaimer">Thông tin tham khảo, không phải khuyến nghị đầu tư.</p>
    </main>
  );
}

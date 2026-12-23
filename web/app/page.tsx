"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import AlertFeed from "@/components/AlertFeed";
import PortfolioPanel from "@/components/PortfolioPanel";
import TickerPanel from "@/components/TickerPanel";
import VoiceBar from "@/components/VoiceBar";
import { fetchIntraday, fetchVn30, liveStreamUrl, type Vn30Snapshot } from "@/lib/api";
import { appendLive, type IntradaySnapshot, type Point } from "@/lib/intraday";
import { activePulses, latestMoveFor, mergeAlerts, shouldNotify, type MoveExplanation, type NewsAlert } from "@/lib/live";
import { layoutTiles, type Vn30Item } from "@/lib/mapLayout";
import { focusTarget, type Focus } from "@/lib/voice";

const Vn30Map = dynamic(() => import("@/components/Vn30Map"), { ssr: false });

const WATCHLIST_KEY = "vn30-watchlist";
const INTRADAY_REFRESH_MS = 60_000;
type LiveState = "connecting" | "live" | "retrying";

function notifySupport(): NotificationPermission | "unsupported" {
  return typeof window !== "undefined" && "Notification" in window ? Notification.permission : "unsupported";
}

export default function Home() {
  const [items, setItems] = useState<Vn30Item[]>([]);
  const [meta, setMeta] = useState<Omit<Vn30Snapshot, "items" | "group">>({});
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [showPortfolio, setShowPortfolio] = useState(false);
  const [voiceFocus, setVoiceFocus] = useState<Focus | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [liveState, setLiveState] = useState<LiveState>("connecting");
  const [alerts, setAlerts] = useState<NewsAlert[]>([]);
  const [moves, setMoves] = useState<MoveExplanation[]>([]);
  const [watchlist, setWatchlist] = useState<string[]>([]);
  const [onlyWatched, setOnlyWatched] = useState(false);
  const [notifyState, setNotifyState] = useState<NotificationPermission | "unsupported">("unsupported");
  const [now, setNow] = useState(() => Date.now());
  const [intraday, setIntraday] = useState<IntradaySnapshot | null>(null);
  const [intradayError, setIntradayError] = useState<string | null>(null);
  const watchRef = useRef<string[]>([]);
  watchRef.current = watchlist;

  useEffect(() => {
    try { setWatchlist(JSON.parse(localStorage.getItem(WATCHLIST_KEY) ?? "[]")); } catch { /* bỏ qua */ }
    setNotifyState(notifySupport());
    const id = setInterval(() => setNow(Date.now()), 30_000);
    return () => clearInterval(id);
  }, []);

  const applySnapshot = useCallback((r: Vn30Snapshot) => {
    setItems(r.items ?? []);
    setMeta({ source: r.source, updated_at: r.updated_at, trading: r.trading });
    setError(null);
  }, []);

  // Tải lần đầu qua REST cho nhanh, sau đó nhận cập nhật qua SSE.
  useEffect(() => {
    fetchVn30().then(applySnapshot).catch((e: Error) => setError(e.message)).finally(() => setLoaded(true));

    let lastAlert = 0;
    const es = new EventSource(liveStreamUrl());
    es.onopen = () => setLiveState("live");
    es.onerror = () => setLiveState("retrying"); // EventSource tự kết nối lại
    es.addEventListener("vn30", (ev) => {
      applySnapshot(JSON.parse((ev as MessageEvent).data));
      setLoaded(true);
    });
    es.addEventListener("status", (ev) => {
      const s = JSON.parse((ev as MessageEvent).data);
      if (!s.ok) setError(s.detail);
    });
    es.addEventListener("alert", (ev) => {
      const a: NewsAlert = JSON.parse((ev as MessageEvent).data);
      if (a.id <= lastAlert) return;
      lastAlert = a.id;
      setAlerts((cur) => mergeAlerts(cur, [a]));
      setNow(Date.now());
      if (notifySupport() === "granted" && shouldNotify(a, watchRef.current, Date.now())) {
        new Notification(`${a.symbols.join(", ")}: tin ${a.impact.direction} (${a.impact.strength})`, {
          body: a.title, tag: `alert-${a.id}`,
        });
      }
    });
    es.addEventListener("move", (ev) => {
      const m: MoveExplanation = JSON.parse((ev as MessageEvent).data);
      setMoves((cur) => mergeAlerts(cur, [m], 20));
    });
    return () => es.close();
  }, [applySnapshot]);

  // Đường giá trong phiên: tải lại mỗi phút (backend cache 60 giây); giữa hai lần tải,
  // giá mới từ luồng trực tiếp được nối vào cuối đường.
  useEffect(() => {
    // Bản đồ vẫn chạy khi thiếu đường giá, chỉ hiện dòng báo lỗi.
    const load = () => fetchIntraday()
      .then((r) => { setIntraday(r); setIntradayError(null); })
      .catch((e: Error) => setIntradayError(e.message));
    load();
    const id = setInterval(load, INTRADAY_REFRESH_MS);
    return () => clearInterval(id);
  }, []);

  const toggleWatch = (symbol: string) => {
    setWatchlist((cur) => {
      const next = cur.includes(symbol) ? cur.filter((s) => s !== symbol) : [...cur, symbol];
      localStorage.setItem(WATCHLIST_KEY, JSON.stringify(next));
      return next;
    });
  };

  const tiles = useMemo(() => layoutTiles(items), [items]);
  const series = useMemo(() => {
    if (!intraday) return undefined;
    const out: Record<string, Point[]> = {};
    const ts = meta.updated_at ? Math.floor(new Date(meta.updated_at).getTime() / 1000) : 0;
    const stepSec = (intraday.step_min || 5) * 60;
    for (const [sym, pts] of Object.entries(intraday.series)) {
      const close = items.find((i) => i.symbol === sym)?.close ?? null;
      out[sym] = meta.trading && ts ? appendLive(pts, ts, close, stepSec) : pts;
    }
    return out;
  }, [intraday, items, meta.updated_at, meta.trading]);
  const pulses = useMemo(() => activePulses(alerts, now), [alerts, now]);
  const tile = tiles.find((t) => t.symbol === selected) ?? null;
  // Chỉ tính lại điểm bay khi câu hỏi đổi, không phải mỗi lần giá cập nhật.
  const tilesRef = useRef(tiles);
  tilesRef.current = tiles;
  const cameraFocus = useMemo(
    () => (voiceFocus ? focusTarget(tilesRef.current, voiceFocus.symbols) : null),
    [voiceFocus],
  );
  const updated = meta.updated_at
    ? new Date(meta.updated_at).toLocaleTimeString("vi-VN", { timeZone: "Asia/Ho_Chi_Minh" })
    : null;

  return (
    <main>
      <div className="title">
        <h1>Bản đồ VN30</h1>
        <button className="open-portfolio" onClick={() => { setSelected(null); setShowPortfolio(true); }}>
          Danh mục của tôi
        </button>
        <p>
          Chiều cao: giá trị giao dịch phiên · Màu: % thay đổi · Rê chuột/bấm vào ô: đường giá trong phiên
          {intraday?.session_date ? ` (${intraday.session_date.split("-").reverse().join("/")})` : ""}
        </p>
        <p>
          <span className={`dot ${liveState}`} />{" "}
          {liveState === "live" ? (meta.trading ? "Trực tiếp" : "Đã kết nối (ngoài giờ giao dịch)")
            : liveState === "retrying" ? "Mất kết nối, đang thử lại…" : "Đang kết nối…"}
          {updated ? ` · cập nhật ${updated}` : ""}
          {meta.source === "daily" ? " · giá theo nến ngày" : ""}
        </p>
        {error && <p className="error">Không tải được dữ liệu: {error}</p>}
        {intradayError && <p className="error">Chưa tải được đường giá trong phiên: {intradayError}</p>}
        {!loaded && <p>Đang tải dữ liệu VN30 từ backend…</p>}
        {!error && loaded && items.length === 0 && (
          <p className="error">Backend trả về danh sách VN30 rỗng.</p>
        )}
      </div>
      <Vn30Map tiles={tiles} selected={selected} onSelect={(s) => { setShowPortfolio(false); setSelected(s); }}
        pulses={pulses} focus={cameraFocus} highlighted={voiceFocus?.symbols} series={series} />
      <VoiceBar items={items} onFocus={(f) => { setVoiceFocus(f); if (f?.symbols.length === 1) { setShowPortfolio(false); setSelected(f.symbols[0]); } }} />
      <AlertFeed
        alerts={alerts}
        moves={moves}
        watchlist={watchlist}
        onlyWatched={onlyWatched}
        setOnlyWatched={setOnlyWatched}
        onSelect={(s) => { setShowPortfolio(false); setSelected(s); }}
        notifyState={notifyState}
        onEnableNotify={() => Notification.requestPermission().then(setNotifyState)}
      />
      {showPortfolio && !tile && (
        <PortfolioPanel
          refreshKey={meta.updated_at}
          onSelect={(s) => { setShowPortfolio(false); setSelected(s); }}
          onClose={() => setShowPortfolio(false)}
        />
      )}
      {tile && (
        <TickerPanel
          tile={tile}
          intraday={series?.[tile.symbol]}
          watched={watchlist.includes(tile.symbol)}
          pushedMove={latestMoveFor(moves, tile.symbol)}
          onToggleWatch={() => toggleWatch(tile.symbol)}
          onClose={() => setSelected(null)}
        />
      )}
      <p className="disclaimer">Thông tin tham khảo, không phải khuyến nghị đầu tư.</p>
    </main>
  );
}

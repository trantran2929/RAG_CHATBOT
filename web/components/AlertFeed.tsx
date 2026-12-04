"use client";

import { impactColor, matchesWatchlist, type NewsAlert } from "@/lib/live";

function timeLabel(ts: number): string {
  return new Date(ts * 1000).toLocaleTimeString("vi-VN", {
    hour: "2-digit", minute: "2-digit", timeZone: "Asia/Ho_Chi_Minh",
  });
}

export default function AlertFeed({ alerts, watchlist, onlyWatched, setOnlyWatched, onSelect, notifyState, onEnableNotify }: {
  alerts: NewsAlert[];
  watchlist: string[];
  onlyWatched: boolean;
  setOnlyWatched: (v: boolean) => void;
  onSelect: (symbol: string) => void;
  notifyState: NotificationPermission | "unsupported";
  onEnableNotify: () => void;
}) {
  const shown = onlyWatched ? alerts.filter((a) => matchesWatchlist(a, watchlist)) : alerts;
  return (
    <section className="alerts">
      <header>
        <h3>Tin mới theo mã</h3>
        <label>
          <input type="checkbox" checked={onlyWatched} onChange={(e) => setOnlyWatched(e.target.checked)} />
          {" "}Chỉ mã theo dõi{watchlist.length === 0 ? " (tất cả)" : ` (${watchlist.length})`}
        </label>
      </header>
      {notifyState === "default" && (
        <button className="link" onClick={onEnableNotify}>Bật thông báo trên máy</button>
      )}
      {shown.length === 0 && <p className="muted">Chưa có tin mới. Tin CafeF được thu thập mỗi 15 phút.</p>}
      <ul>
        {shown.map((a) => (
          <li key={a.id} style={{ borderLeftColor: impactColor(a.impact.direction) }}>
            <div className="meta">
              {a.symbols.slice(0, 4).map((s) => (
                <button key={s} className="sym" onClick={() => onSelect(s)}>{s}</button>
              ))}
              <span style={{ color: impactColor(a.impact.direction) }}>
                {a.impact.direction} · {a.impact.strength}
              </span>
              <span className="muted">{timeLabel(a.collected_at_ts)}</span>
            </div>
            <a href={a.url} target="_blank" rel="noreferrer">{a.title}</a>
            {a.impact.reason && <p className="reason">{a.impact.reason}</p>}
          </li>
        ))}
      </ul>
      <p className="muted small">Mức tác động là đánh giá nội dung tin, không phải khuyến nghị mua/bán.</p>
    </section>
  );
}

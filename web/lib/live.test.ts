import assert from "node:assert/strict";
import { test } from "node:test";

import { activePulses, impactColor, latestMoveFor, matchesWatchlist, mergeAlerts, shouldNotify, type MoveExplanation, type NewsAlert } from "./live.ts";

const alert = (id: number, symbols: string[], collected: number, direction: NewsAlert["impact"]["direction"] = "tích cực"): NewsAlert => ({
  id, url: `u${id}`, title: `t${id}`, symbols, time_ts: collected, collected_at_ts: collected,
  impact: { direction, strength: "mạnh", reason: "", by: "llm" },
});

test("gộp cảnh báo: bỏ trùng, mới nhất lên đầu, giới hạn số lượng", () => {
  const merged = mergeAlerts([alert(1, ["FPT"], 0), alert(2, ["VCB"], 0)], [alert(2, ["VCB"], 0), alert(3, ["HPG"], 0)], 2);
  assert.deepEqual(merged.map((a) => a.id), [3, 2]);
});

test("danh sách theo dõi rỗng là theo dõi tất cả", () => {
  assert.ok(matchesWatchlist(alert(1, ["FPT"], 0), []));
  assert.ok(matchesWatchlist(alert(1, ["FPT", "VCB"], 0), ["VCB"]));
  assert.ok(!matchesWatchlist(alert(1, ["FPT"], 0), ["VCB"]));
});

test("ô nhấp nháy trong 10 phút sau khi có tin, theo hướng của tin mới nhất", () => {
  const now = 1_000_000 * 1000;
  const pulses = activePulses([
    alert(1, ["FPT"], 1_000_000 - 120, "tiêu cực"),
    alert(2, ["FPT"], 1_000_000 - 60, "tích cực"),
    alert(3, ["VCB"], 1_000_000 - 11 * 60),
  ], now);
  assert.equal(pulses.get("FPT")?.direction, "tích cực");
  assert.ok(!pulses.has("VCB"));
});

test("chỉ báo thông báo cho tin mới, đúng danh sách theo dõi", () => {
  const now = 1_000_000 * 1000;
  assert.ok(shouldNotify(alert(1, ["FPT"], 1_000_000 - 30), ["FPT"], now));
  assert.ok(!shouldNotify(alert(1, ["FPT"], 1_000_000 - 3600), ["FPT"], now));
  assert.ok(!shouldNotify(alert(1, ["FPT"], 1_000_000 - 30), ["VCB"], now));
  assert.equal(impactColor("tiêu cực"), "#ef4444");
});

test("giải thích biến động mới nhất theo mã", () => {
  const move = (id: number, symbol: string) => ({ id, symbol, text: `t${id}` }) as MoveExplanation;
  const moves = mergeAlerts([move(1, "VCB"), move(2, "FPT")], [move(3, "VCB")]);
  assert.equal(latestMoveFor(moves, "VCB")?.text, "t3");
  assert.equal(latestMoveFor(moves, "HPG"), null);
});

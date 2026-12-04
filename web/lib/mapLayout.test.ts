import assert from "node:assert/strict";
import { test } from "node:test";

import { MAX_HEIGHT, MIN_HEIGHT, layoutTiles, tileColor, tileHeight } from "./mapLayout.ts";

const item = (symbol: string, value: number | null, pct: number | null) => ({
  symbol, close: 1, reference: 1, percent_change: pct, volume: 1,
  trading_value: value, trading_date: null,
});

test("chiều cao: mã lớn nhất cao tối đa, thiếu dữ liệu thì thấp nhất", () => {
  assert.equal(tileHeight(100, 100), MAX_HEIGHT);
  assert.equal(tileHeight(null, 100), MIN_HEIGHT);
  assert.equal(tileHeight(0, 100), MIN_HEIGHT);
  assert.ok(tileHeight(25, 100) > MIN_HEIGHT && tileHeight(25, 100) < MAX_HEIGHT);
});

test("màu: tăng xanh, giảm đỏ, đứng giá vàng, thiếu dữ liệu xám", () => {
  assert.match(tileColor(2), /^hsl\(142/);
  assert.match(tileColor(-2), /^hsl\(0,/);
  assert.equal(tileColor(0), "#eab308");
  assert.equal(tileColor(null), "#6b7280");
  assert.equal(tileColor(Number.NaN), "#6b7280");
});

test("lưới: sắp theo giá trị giảm dần, tâm ở gốc tọa độ", () => {
  const tiles = layoutTiles([item("A", 10, 1), item("B", 30, -1), item("C", 20, 0), item("D", null, null)]);
  assert.deepEqual(tiles.map((t) => t.symbol), ["B", "C", "A", "D"]);
  const sumX = tiles.reduce((s, t) => s + t.x, 0);
  const sumZ = tiles.reduce((s, t) => s + t.z, 0);
  assert.ok(Math.abs(sumX) < 1e-9 && Math.abs(sumZ) < 1e-9);
  assert.equal(tiles[0].height, MAX_HEIGHT);
});

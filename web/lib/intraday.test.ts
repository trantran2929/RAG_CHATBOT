import assert from "node:assert/strict";
import { test } from "node:test";

import { appendLive, chartGeometry, lineColor, type Point } from "./intraday.ts";

const pts: Point[] = [[1000, 10], [1300, 12], [1600, 11]];

test("appendLive: thêm điểm mới, rồi cập nhật điểm đó khi giá tiếp theo còn trong cùng bước", () => {
  const once = appendLive(pts, 1700, 13);
  assert.equal(once.length, 4);
  const twice = appendLive(once, 1750, 14);
  assert.equal(twice.length, 4);
  assert.deepEqual(twice.at(-1), [1750, 14]);
  assert.equal(appendLive(twice, 1750 + 400, 15).length, 5);
});

test("appendLive: bỏ qua giá thiếu, điểm cũ hơn và khác phiên", () => {
  assert.equal(appendLive(pts, 1700, null), pts);
  assert.equal(appendLive(pts, 900, 13), pts);
  assert.equal(appendLive(pts, 1600 + 20 * 3600, 13), pts);
  assert.deepEqual(appendLive([], 1700, 13), []);
});

test("chartGeometry: trải đều theo x, thang y gồm giá tham chiếu", () => {
  const { line, ref } = chartGeometry(pts, 9, 1, 1);
  assert.deepEqual(line.map((p) => p[0]), [-0.5, 0, 0.5]);
  assert.equal(ref, 0);
  assert.equal(line[1][1], 1);
  assert.ok(Math.abs(line[0][1] - 1 / 3) < 1e-9);
});

test("chartGeometry: giá đi ngang nằm giữa khung, ít hơn 2 điểm thì rỗng", () => {
  const { line } = chartGeometry([[1, 5], [2, 5]], null, 1, 1);
  assert.deepEqual(line.map((p) => p[1]), [0.5, 0.5]);
  assert.deepEqual(chartGeometry([[1, 5]], 5).line, []);
});

test("lineColor theo giá cuối so với tham chiếu", () => {
  assert.equal(lineColor(pts, 10), "#4ade80");
  assert.equal(lineColor(pts, 12), "#f87171");
  assert.equal(lineColor(pts, 11), "#facc15");
  assert.equal(lineColor(pts, null), "#facc15");
});

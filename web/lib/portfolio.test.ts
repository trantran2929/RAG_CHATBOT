import assert from "node:assert/strict";
import { test } from "node:test";

import { formatVnd, parseHolding, removeHolding, upsertHolding } from "./portfolio.ts";

test("đọc ô nhập danh mục", () => {
  assert.deepEqual(parseHolding(" fpt ", "100", "46,8"), { symbol: "FPT", quantity: 100, avg_cost: 46.8 });
  assert.deepEqual(parseHolding("VCB", "1.000", "60.500"), { symbol: "VCB", quantity: 1000, avg_cost: 60500 });
  assert.equal(parseHolding("F", "100", "1"), null);
  assert.equal(parseHolding("FPT", "0", "1"), null);
  assert.equal(parseHolding("FPT", "10", "abc"), null);
});

test("thêm trùng mã thì cộng số lượng, giá vốn bình quân", () => {
  let list = upsertHolding([], { symbol: "FPT", quantity: 100, avg_cost: 100 });
  list = upsertHolding(list, { symbol: "FPT", quantity: 300, avg_cost: 120 });
  assert.deepEqual(list, [{ symbol: "FPT", quantity: 400, avg_cost: 115 }]);
  assert.deepEqual(removeHolding(list, "FPT"), []);
});

test("định dạng tiền", () => {
  assert.equal(formatVnd(null), "—");
  assert.match(formatVnd(1_500_000_000), /tỷ$/);
  assert.match(formatVnd(-2_500_000), /^-2,5 tr$/);
});

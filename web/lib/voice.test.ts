import assert from "node:assert/strict";
import { test } from "node:test";

import { cleanForSpeech, focusTarget, resolveFocus, stripAccents } from "./voice.ts";

const items = [
  { symbol: "VCB", sector: "Ngân hàng" },
  { symbol: "BID", sector: "Ngân hàng" },
  { symbol: "FPT", sector: "Công nghệ" },
  { symbol: "VHM", sector: "Bất động sản, du lịch" },
];

test("nhận ra mã được nhắc tên, ưu tiên hơn ngành", () => {
  assert.deepEqual(resolveFocus("FPT hôm nay thế nào?", items), { label: "FPT", symbols: ["FPT"] });
  assert.deepEqual(resolveFocus("so sánh vcb với ngân hàng khác", items)?.symbols, ["VCB"]);
  assert.equal(resolveFocus("XFPTX ra sao", items), null);
});

test("nhận ra ngành khi nói không dấu hoặc có dấu", () => {
  assert.deepEqual(resolveFocus("Ngân hàng hôm nay sao?", items), { label: "Ngân hàng", symbols: ["VCB", "BID"] });
  assert.deepEqual(resolveFocus("nhom bat dong san", items)?.symbols, ["VHM"]);
  assert.equal(resolveFocus("thời tiết Hà Nội", items), null);
  assert.equal(stripAccents("Đường"), "duong");
});

test("camera nhìn vào tâm nhóm ô", () => {
  const tiles = [
    { symbol: "VCB", x: -1, z: 0, height: 4 },
    { symbol: "BID", x: 1, z: 0, height: 2 },
    { symbol: "FPT", x: 5, z: 5, height: 1 },
  ];
  const f = focusTarget(tiles, ["VCB", "BID"]);
  assert.deepEqual(f?.target, [0, 1.5, 0]);
  assert.ok(f && f.camera[1] > f.target[1]);
  assert.equal(focusTarget(tiles, ["XYZ"]), null);
});

test("làm sạch câu trả lời trước khi đọc", () => {
  assert.equal(cleanForSpeech("**VCB** tăng. Xem [CafeF](https://cafef.vn/a)\n- ý 1"), "VCB tăng. Xem CafeF ý 1");
});

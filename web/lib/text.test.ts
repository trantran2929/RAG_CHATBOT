import { test } from "node:test";
import assert from "node:assert/strict";

import { stripMarkdown } from "./text.ts";

test("bỏ dấu ** và __ quanh chữ đậm", () => {
  assert.equal(stripMarkdown("1. **Bán lẻ cuối năm tăng tốc**: MWG và __DGW__"), "1. Bán lẻ cuối năm tăng tốc: MWG và DGW");
});

test("bỏ dấu # ở đầu dòng tiêu đề, giữ nội dung", () => {
  assert.equal(stripMarkdown("## Tin MWG\nGiá -0.74% #1"), "Tin MWG\nGiá -0.74% #1");
});

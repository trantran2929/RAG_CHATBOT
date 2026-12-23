/** Bỏ ký hiệu Markdown đơn giản (**đậm**, __đậm__, tiêu đề #) mà mô hình hay chèn, để hiển thị văn bản thường. */
export function stripMarkdown(text: string): string {
  return text.replace(/\*\*|__/g, "").replace(/^#{1,6}\s+/gm, "");
}

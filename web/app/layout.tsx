import type { Metadata } from "next";
import type { ReactNode } from "react";

import "./globals.css";

export const metadata: Metadata = {
  title: "Bản đồ VN30 3D",
  description: "Bản đồ 3D rổ VN30, bấm vào mã để chatbot tóm tắt tin CafeF.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="vi">
      <body>{children}</body>
    </html>
  );
}

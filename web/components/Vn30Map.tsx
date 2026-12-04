"use client";

import { Canvas } from "@react-three/fiber";
import { Billboard, OrbitControls, Text } from "@react-three/drei";
import { Suspense, useState } from "react";

import type { Tile } from "@/lib/mapLayout";

// Font cục bộ (DejaVu Sans Bold, chỉ ký tự ASCII) để troika không phải tải font từ CDN.
const LABEL_FONT = "/fonts/label-bold.ttf";

function TileBox({ tile, selected, onSelect }: {
  tile: Tile;
  selected: boolean;
  onSelect: (symbol: string) => void;
}) {
  const [hover, setHover] = useState(false);
  const pct = tile.percent_change;
  return (
    <group position={[tile.x, 0, tile.z]}>
      <mesh
        position={[0, tile.height / 2, 0]}
        onClick={(e) => { e.stopPropagation(); onSelect(tile.symbol); }}
        onPointerOver={(e) => { e.stopPropagation(); setHover(true); document.body.style.cursor = "pointer"; }}
        onPointerOut={() => { setHover(false); document.body.style.cursor = "auto"; }}
      >
        <boxGeometry args={[1.1, tile.height, 1.1]} />
        <meshStandardMaterial
          color={tile.color}
          emissive={selected || hover ? "#ffffff" : "#000000"}
          emissiveIntensity={selected ? 0.25 : hover ? 0.15 : 0}
        />
      </mesh>
      {/* Chữ 3D (troika) thay cho <Html>: <Html> tạo React root riêng và báo lỗi unmount với React 19. */}
      <Suspense fallback={null}>
      <Billboard position={[0, tile.height + 0.45, 0]}>
        <Text font={LABEL_FONT} fontSize={0.3} color="#f9fafb" outlineWidth={0.02} outlineColor="#000000" anchorY="bottom">
          {tile.symbol}
        </Text>
        <Text font={LABEL_FONT} fontSize={0.22} color="#e5e7eb" outlineWidth={0.015} outlineColor="#000000" anchorY="top" position={[0, -0.02, 0]}>
          {pct === null ? "—" : `${pct > 0 ? "+" : ""}${pct.toFixed(2)}%`}
        </Text>
      </Billboard>
      </Suspense>
    </group>
  );
}

export default function Vn30Map({ tiles, selected, onSelect }: {
  tiles: Tile[];
  selected: string | null;
  onSelect: (symbol: string) => void;
}) {
  return (
    <Canvas camera={{ position: [10, 13, 15], fov: 45 }} shadows>
      <color attach="background" args={["#0b1020"]} />
      <ambientLight intensity={0.6} />
      <directionalLight position={[6, 12, 8]} intensity={1.1} />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.01, 0]}>
        <planeGeometry args={[14, 14]} />
        <meshStandardMaterial color="#111827" />
      </mesh>
      {tiles.map((t) => (
        <TileBox key={t.symbol} tile={t} selected={t.symbol === selected} onSelect={onSelect} />
      ))}
      <OrbitControls makeDefault maxPolarAngle={Math.PI / 2.2} minDistance={6} maxDistance={30} />
    </Canvas>
  );
}

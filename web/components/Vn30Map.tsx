"use client";

import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import { useState } from "react";

import type { Tile } from "@/lib/mapLayout";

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
      <Html position={[0, tile.height + 0.35, 0]} center distanceFactor={16} zIndexRange={[10, 0]} style={{ pointerEvents: "none" }}>
        <div className="tile-label">
          <b>{tile.symbol}</b>
          <span>{pct === null ? "—" : `${pct > 0 ? "+" : ""}${pct.toFixed(2)}%`}</span>
        </div>
      </Html>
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

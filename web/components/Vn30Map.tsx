"use client";

import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Billboard, OrbitControls, Text } from "@react-three/drei";
import { Suspense, useEffect, useRef, useState } from "react";
import * as THREE from "three";

import { impactColor, type Direction } from "@/lib/live";
import type { Tile } from "@/lib/mapLayout";

type Pulse = { direction: Direction; untilMs: number };
const WHITE = new THREE.Color("#ffffff");

// Font cục bộ (DejaVu Sans Bold, chỉ ký tự ASCII) để troika không phải tải font từ CDN.
const LABEL_FONT = "/fonts/label-bold.ttf";

type CameraFocus = { target: [number, number, number]; camera: [number, number, number] } | null;

/** Bay camera tới nhóm ô đang được hỏi trong ~1,5 giây, sau đó trả quyền xoay cho người dùng. */
function CameraRig({ focus }: { focus: CameraFocus }) {
  const { camera, controls } = useThree();
  const remaining = useRef(0);
  const target = useRef(new THREE.Vector3());
  const position = useRef(new THREE.Vector3());
  useEffect(() => {
    if (!focus) return;
    target.current.set(...focus.target);
    position.current.set(...focus.camera);
    remaining.current = 1.5;
  }, [focus]);
  useFrame((_, delta) => {
    if (remaining.current <= 0) return;
    remaining.current -= delta;
    const k = Math.min(1, delta * 3);
    camera.position.lerp(position.current, k);
    const orbit = controls as unknown as { target: THREE.Vector3; update: () => void } | null;
    if (orbit) { orbit.target.lerp(target.current, k); orbit.update(); }
  });
  return null;
}

function TileBox({ tile, selected, pulse, highlighted, onSelect }: {
  tile: Tile;
  selected: boolean;
  pulse?: Pulse;
  highlighted: boolean;
  onSelect: (symbol: string) => void;
}) {
  const [hover, setHover] = useState(false);
  const mesh = useRef<THREE.Mesh>(null);
  const material = useRef<THREE.MeshStandardMaterial>(null);
  const label = useRef<THREE.Group>(null);
  const group = useRef<THREE.Group>(null);
  // Vị trí ban đầu cố định; sau đó useFrame trượt dần tới vị trí mới khi thứ hạng thay đổi.
  const [start] = useState<[number, number, number]>(() => [tile.x, 0, tile.z]);
  const height = useRef(tile.height);
  const pct = tile.percent_change;

  // Chiều cao/vị trí chuyển dần khi giá trị giao dịch cập nhật; ô có tin mới thì phát sáng nhấp nháy.
  useFrame(({ clock }, delta) => {
    const k = Math.min(1, delta * 3);
    height.current += (tile.height - height.current) * k;
    if (group.current) {
      group.current.position.x += (tile.x - group.current.position.x) * k;
      group.current.position.z += (tile.z - group.current.position.z) * k;
    }
    const h = height.current;
    if (mesh.current) { mesh.current.scale.y = h; mesh.current.position.y = h / 2; }
    if (label.current) label.current.position.y = h + 0.45;
    const mat = material.current;
    if (!mat) return;
    if (pulse && Date.now() < pulse.untilMs) {
      mat.emissive.set(impactColor(pulse.direction));
      mat.emissiveIntensity = 0.15 + 0.55 * Math.abs(Math.sin(clock.elapsedTime * 3));
    } else if (highlighted) {
      mat.emissive.copy(WHITE);
      mat.emissiveIntensity = 0.08 + 0.14 * Math.abs(Math.sin(clock.elapsedTime * 2));
    } else {
      mat.emissive.copy(WHITE);
      mat.emissiveIntensity = selected ? 0.25 : hover ? 0.15 : 0;
    }
  });

  return (
    <group ref={group} position={start}>
      <mesh
        ref={mesh}
        scale={[1, tile.height, 1]}
        position={[0, tile.height / 2, 0]}
        onClick={(e) => { e.stopPropagation(); onSelect(tile.symbol); }}
        onPointerOver={(e) => { e.stopPropagation(); setHover(true); document.body.style.cursor = "pointer"; }}
        onPointerOut={() => { setHover(false); document.body.style.cursor = "auto"; }}
      >
        <boxGeometry args={[1.1, 1, 1.1]} />
        <meshStandardMaterial ref={material} color={tile.color} emissive="#000000" emissiveIntensity={0} />
      </mesh>
      {/* Chữ 3D (troika) thay cho <Html>: <Html> tạo React root riêng và báo lỗi unmount với React 19. */}
      <Suspense fallback={null}>
      <Billboard ref={label} position={[0, tile.height + 0.45, 0]}>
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

export default function Vn30Map({ tiles, selected, onSelect, pulses, focus, highlighted }: {
  tiles: Tile[];
  selected: string | null;
  onSelect: (symbol: string) => void;
  pulses?: Map<string, Pulse>;
  focus?: CameraFocus;
  highlighted?: string[];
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
        <TileBox key={t.symbol} tile={t} selected={t.symbol === selected} pulse={pulses?.get(t.symbol)}
          highlighted={highlighted?.includes(t.symbol) ?? false} onSelect={onSelect} />
      ))}
      <CameraRig focus={focus ?? null} />
      <OrbitControls makeDefault maxPolarAngle={Math.PI / 2.2} minDistance={6} maxDistance={30} />
    </Canvas>
  );
}

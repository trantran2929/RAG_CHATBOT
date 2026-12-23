"use client";

import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls, Text } from "@react-three/drei";
import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";

import { CHART_HEIGHT, CHART_WIDTH, chartGeometry, lineColor, type Point } from "@/lib/intraday";
import { impactColor, type Direction } from "@/lib/live";
import type { Tile } from "@/lib/mapLayout";

type Pulse = { direction: Direction; untilMs: number };
const WHITE = new THREE.Color("#ffffff");
const YAW = new THREE.Euler();

/** Góc phương vị (quanh trục đứng) của camera; OrbitControls giữ trục up là +y nên góc này ổn định. */
function cameraYaw(camera: THREE.Camera): number {
  return YAW.setFromQuaternion(camera.quaternion, "YXZ").y;
}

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

const PANEL_PAD = 0.1;
/** Thẻ đường giá hiện phía trên ô đang chọn/rê chuột, phóng to để dễ đọc. */
const CARD_SCALE = 1.8;

/** "Dòng chạy": đường giá trong phiên trên nền tối, kèm vạch giá tham chiếu (gốc ở giữa cạnh dưới). */
function IntradayLine({ points, reference }: { points: Point[]; reference: number | null }) {
  const { line, ref } = useMemo(() => chartGeometry(points, reference), [points, reference]);
  if (line.length < 2) return null;
  const color = lineColor(points, reference);
  return (
    <>
      <mesh position={[0, CHART_HEIGHT / 2, -0.01]}>
        <planeGeometry args={[CHART_WIDTH + PANEL_PAD * 2, CHART_HEIGHT + PANEL_PAD * 2]} />
        <meshBasicMaterial color="#0b1020" transparent opacity={0.92} side={THREE.DoubleSide} />
      </mesh>
      {ref !== null && (
        <Line points={[[-CHART_WIDTH / 2, ref, 0], [CHART_WIDTH / 2, ref, 0]]} color="#9ca3af"
          lineWidth={1} dashed dashSize={0.06} gapSize={0.05} transparent opacity={0.7} />
      )}
      <Line points={line} color={color} lineWidth={2.2} />
      <mesh position={line[line.length - 1]}>
        <sphereGeometry args={[0.03, 10, 10]} />
        <meshBasicMaterial color={color} />
      </mesh>
    </>
  );
}

function TileBox({ tile, selected, pulse, highlighted, points, onSelect }: {
  tile: Tile;
  selected: boolean;
  pulse?: Pulse;
  highlighted: boolean;
  points?: Point[];
  onSelect: (symbol: string) => void;
}) {
  const [hover, setHover] = useState(false);
  const mesh = useRef<THREE.Mesh>(null);
  const material = useRef<THREE.MeshStandardMaterial>(null);
  const top = useRef<THREE.Group>(null);
  const flatLabel = useRef<THREE.Group>(null);
  const card = useRef<THREE.Group>(null);
  const group = useRef<THREE.Group>(null);
  // Vị trí ban đầu cố định; sau đó useFrame trượt dần tới vị trí mới khi thứ hạng thay đổi.
  const [start] = useState<[number, number, number]>(() => [tile.x, 0, tile.z]);
  const height = useRef(tile.height);
  const pct = tile.percent_change;

  // Chiều cao/vị trí chuyển dần khi giá trị giao dịch cập nhật; ô có tin mới thì phát sáng nhấp nháy.
  useFrame(({ clock, camera }, delta) => {
    const k = Math.min(1, delta * 3);
    // Xoay mọi nhãn phẳng theo cùng một góc phương vị của camera (không theo vị trí từng ô),
    // để chữ đọc xuôi kể cả khi nhìn thẳng từ trên xuống.
    const yaw = cameraYaw(camera);
    if (flatLabel.current) {
      flatLabel.current.rotation.set(-Math.PI / 2, yaw, 0, "YXZ");
    }
    if (card.current) card.current.rotation.y = yaw; // thẻ đường giá luôn quay mặt về camera
    height.current += (tile.height - height.current) * k;
    if (group.current) {
      group.current.position.x += (tile.x - group.current.position.x) * k;
      group.current.position.z += (tile.z - group.current.position.z) * k;
    }
    const h = height.current;
    if (mesh.current) { mesh.current.scale.y = h; mesh.current.position.y = h / 2; }
    if (top.current) top.current.position.y = h;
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
      {/* Nhãn nằm phẳng trên nóc ô; đường giá chỉ hiện thành thẻ khi chọn/rê chuột để bản đồ gọn. */}
      <group ref={top} position={[0, tile.height, 0]}>
        <Suspense fallback={null}>
          <group ref={flatLabel} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.012, 0.08]}>
            <Text font={LABEL_FONT} fontSize={0.3} color="#f9fafb" outlineWidth={0.015} outlineColor="#000000" anchorY="bottom">
              {tile.symbol}
            </Text>
            <Text font={LABEL_FONT} fontSize={0.19} color="#f3f4f6" outlineWidth={0.012} outlineColor="#000000" anchorY="top" position={[0, -0.02, 0]}>
              {pct === null ? "—" : `${pct > 0 ? "+" : ""}${pct.toFixed(2)}%`}
            </Text>
          </group>
        </Suspense>
        {points && (selected || hover) && (
          <group ref={card} position={[0, 0.6, 0]} scale={CARD_SCALE}>
            <IntradayLine points={points} reference={tile.reference} />
          </group>
        )}
      </group>
    </group>
  );
}

export default function Vn30Map({ tiles, selected, onSelect, pulses, focus, highlighted, series }: {
  tiles: Tile[];
  series?: Record<string, Point[]>;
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
          highlighted={highlighted?.includes(t.symbol) ?? false} points={series?.[t.symbol]} onSelect={onSelect} />
      ))}
      <CameraRig focus={focus ?? null} />
      <OrbitControls makeDefault maxPolarAngle={Math.PI / 2.2} minDistance={6} maxDistance={30} />
    </Canvas>
  );
}

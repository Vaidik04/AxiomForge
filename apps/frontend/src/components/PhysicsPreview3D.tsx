import { useEffect, useRef } from "react";
import * as THREE from "three";

interface PhysicsPreview3DProps {
  family: string;
  displacement: number;
}

export function PhysicsPreview3D({ family, displacement }: PhysicsPreview3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const bodyRef = useRef<THREE.Mesh | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 320;
    const height = 180;

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      return;
    }

    renderer.setSize(width, height);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(0, 1.5, 5);
    camera.lookAt(0, 0, 0);

    const light = new THREE.DirectionalLight(0x38bdf8, 1.4);
    light.position.set(2, 4, 3);
    scene.add(light);
    scene.add(new THREE.AmbientLight(0xffffff, 0.5));

    const geometry =
      family === "nonlinear_pendulum"
        ? new THREE.SphereGeometry(0.38, 24, 24)
        : family === "dc_motor"
          ? new THREE.CylinderGeometry(0.45, 0.45, 0.6, 24)
          : new THREE.BoxGeometry(0.7, 0.7, 0.7);

    const material = new THREE.MeshStandardMaterial({ color: 0x0d9488 });
    const mesh = new THREE.Mesh(geometry, material);
    scene.add(mesh);
    bodyRef.current = mesh;

    const renderFrame = () => {
      renderer?.render(scene, camera);
    };
    renderFrame();

    return () => {
      geometry.dispose();
      material.dispose();
      renderer?.dispose();
    };
  }, [family]);

  useEffect(() => {
    if (!bodyRef.current) return;
    if (family === "nonlinear_pendulum") {
      bodyRef.current.position.set(Math.sin(displacement) * 1.4, -Math.cos(displacement) * 0.8, 0);
    } else if (family === "dc_motor") {
      bodyRef.current.rotation.z = displacement;
    } else {
      bodyRef.current.position.set(displacement, 0, 0);
    }
  }, [family, displacement]);

  return (
    <div
      ref={mountRef}
      data-testid="three-preview"
      className="w-full h-[180px] rounded border border-slate-800 bg-[#0B1220] flex items-center justify-center text-xs text-slate-400"
    >
      3D Physical Schematic ({family})
    </div>
  );
}

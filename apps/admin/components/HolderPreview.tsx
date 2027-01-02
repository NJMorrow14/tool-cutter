'use client';

import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';

/** The holder exactly as it will print: drag to turn it, wheel to zoom. Re-frames only when the size changes. */
export default function HolderPreview({ stl }: { stl: ArrayBuffer | null }) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const api = useRef<{ show: (buf: ArrayBuffer | null) => void } | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    host.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 10000);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f98, 1.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(0.6, 2, 1.2);
    scene.add(sun);
    const root = new THREE.Group();          // model z (up) -> three y (up)
    root.rotation.x = -Math.PI / 2;
    scene.add(root);
    const material = new THREE.MeshStandardMaterial({ color: 0xf26a1b, roughness: 0.75, metalness: 0.02 });
    let mesh: THREE.Mesh | null = null;
    let framed = '';
    let radius = 0;
    const centre = new THREE.Vector3();
    /** Back the camera off along its current direction until the whole holder fits the (possibly narrow) view. */
    const frame = () => {
      if (!radius) return;
      const v = (camera.fov * Math.PI) / 180, h = 2 * Math.atan(Math.tan(v / 2) * camera.aspect);
      const d = (radius / Math.sin(Math.min(v, h) / 2)) * 1.02;
      const dir = camera.position.clone().sub(controls.target).normalize();
      controls.target.copy(centre);
      camera.position.copy(centre).addScaledVector(dir, d);
      camera.near = d / 100; camera.far = d * 20;
      camera.updateProjectionMatrix();
    };

    const resize = () => {
      const w = host.clientWidth, h = host.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      frame();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    let raf = 0;
    const loop = () => { controls.update(); renderer.render(scene, camera); raf = requestAnimationFrame(loop); };
    loop();

    api.current = {
      show(buf) {
        if (mesh) { root.remove(mesh); mesh.geometry.dispose(); mesh = null; }
        if (!buf) return;
        const geom = new STLLoader().parse(buf);
        geom.computeVertexNormals();
        mesh = new THREE.Mesh(geom, material);
        root.add(mesh);
        root.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(mesh);
        const size = box.getSize(new THREE.Vector3());
        centre.copy(box.getCenter(new THREE.Vector3()));
        radius = size.length() / 2;
        const key = [size.x, size.y, size.z].map((v) => v.toFixed(0)).join('x');
        if (key !== framed) {
          framed = key;
          controls.target.copy(centre);
          camera.position.copy(centre).add(new THREE.Vector3(0.3, 1.0, 0.85));
          frame();
        }
      },
    };
    return () => {
      api.current = null;
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      if (mesh) mesh.geometry.dispose();
      material.dispose();
      renderer.dispose();
      host.removeChild(renderer.domElement);
    };
  }, []);

  useEffect(() => { api.current?.show(stl); }, [stl]);

  return <div ref={hostRef} style={{ width: '100%', height: '100%' }} data-testid="holder-preview" />;
}

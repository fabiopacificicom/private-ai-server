import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from '/static/vendor/three/examples/jsm/loaders/GLTFLoader.js';
import { GLTFExporter } from '/static/vendor/three/examples/jsm/exporters/GLTFExporter.js';

const viewers = new Set();
const maxBytes = 50 * 1024 * 1024;

function validateGlb(buffer) {
  if (buffer.byteLength < 20 || buffer.byteLength > maxBytes) throw new Error('GLB must be between 20 bytes and 50 MiB.');
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2 ||
      view.getUint32(8, true) !== buffer.byteLength || view.getUint32(16, true) !== 0x4e4f534a) {
    throw new Error('Invalid GLB header.');
  }
  const jsonLength = view.getUint32(12, true);
  if (jsonLength > buffer.byteLength - 20) throw new Error('Invalid GLB JSON chunk.');
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, jsonLength)).trim());
  if ([...(json.buffers || []), ...(json.images || [])].some((entry) => entry.uri)) {
    throw new Error('Only self-contained GLB files are supported.');
  }
}

function disposeObject(object) {
  object.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    const materials = Array.isArray(child.material) ? child.material : child.material ? [child.material] : [];
    materials.forEach((material) => {
      Object.values(material).forEach((value) => { if (value && value.isTexture) value.dispose(); });
      material.dispose();
    });
  });
}

export async function renderGlb(container, blob) {
  const buffer = await blob.arrayBuffer();
  validateGlb(buffer);
  const manager = new THREE.LoadingManager();
  manager.setURLModifier((url) => {
    if (!url.startsWith('blob:') && !url.startsWith('data:')) throw new Error('External GLB resources are not allowed.');
    return url;
  });
  const asset = await new GLTFLoader(manager).parseAsync(buffer, '');
  if (!container.isConnected) { disposeObject(asset.scene); return; }
  const bounds = new THREE.Box3().setFromObject(asset.scene);
  if (bounds.isEmpty()) { disposeObject(asset.scene); throw new Error('The GLB contains no visible geometry.'); }
  const size = bounds.getSize(new THREE.Vector3());
  const center = bounds.getCenter(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (!Number.isFinite(extent) || extent <= 0) { disposeObject(asset.scene); throw new Error('Invalid model dimensions.'); }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1d2432);
  const camera = new THREE.PerspectiveCamera(40, 1, extent / 1000, extent * 100);
  camera.position.copy(center).add(new THREE.Vector3(extent * 1.5, extent, extent * 1.8));
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute('aria-label', 'Interactive 3D model. Drag to rotate and scroll to zoom.');
  container.appendChild(renderer.domElement);
  scene.add(asset.scene, new THREE.HemisphereLight(0xffffff, 0x596378, 2));
  const light = new THREE.DirectionalLight(0xffffff, 2);
  light.position.set(3, 5, 4);
  scene.add(light);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(center);
  controls.minDistance = extent * 0.4;
  controls.maxDistance = extent * 10;
  controls.update();
  const draw = () => renderer.render(scene, camera);
  controls.addEventListener('change', draw);
  const resize = new ResizeObserver(() => {
    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    draw();
  });
  resize.observe(container);
  draw();
  const dispose = () => {
    resize.disconnect();
    controls.dispose();
    disposeObject(asset.scene);
    renderer.dispose();
    renderer.domElement.remove();
    viewers.delete(dispose);
  };
  viewers.add(dispose);
  return dispose;
}

export function disposeViewers() {
  for (const dispose of [...viewers]) dispose();
}

export async function createSampleGlb() {
  const group = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1, 1),
    new THREE.MeshStandardMaterial({ color: 0x819cff, roughness: 0.35, metalness: 0.35 })
  );
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(1.45, 0.06, 12, 72),
    new THREE.MeshStandardMaterial({ color: 0xcbbaff, roughness: 0.3, metalness: 0.5 })
  );
  ring.rotation.x = Math.PI / 2.8;
  group.add(body, ring);
  try {
    const result = await new GLTFExporter().parseAsync(group, { binary: true });
    return new Blob([result], { type: 'model/gltf-binary' });
  } finally {
    disposeObject(group);
  }
}

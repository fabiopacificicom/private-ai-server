import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const viewers = new Set();
const maxBytes = 50 * 1024 * 1024;

export function assetToBlob(asset) {
  if (!asset || asset.type !== 'model' || asset.format !== 'glb' ||
      asset.encoding !== 'base64' || typeof asset.data !== 'string') {
    throw new Error('Expected a base64-encoded GLB model asset.');
  }
  if (asset.data.length > Math.ceil(maxBytes / 3) * 4) {
    throw new Error('GLB exceeds the 50 MiB limit.');
  }
  let binary;
  try { binary = atob(asset.data); }
  catch (error) { throw new Error('Invalid base64 GLB data.', { cause: error }); }
  const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0));
  if (bytes.length > maxBytes) throw new Error('GLB exceeds the 50 MiB limit.');
  return new Blob([bytes], { type: 'model/gltf-binary' });
}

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
  if (!container.isConnected) {
    disposeObject(asset.scene);
    throw new Error('Viewer container was removed before the GLB loaded.');
  }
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
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true }); }
  catch (error) { disposeObject(asset.scene); throw error; }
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
  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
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

export async function renderAsset(container, asset) {
  return renderGlb(container, assetToBlob(asset));
}

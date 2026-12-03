import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
export { assetToBlob, renderGlb, renderAsset, disposeViewers } from './pai-3d-render/index.js';
export { add3mfDownload } from './pai-3mf-download.js';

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
    body.geometry.dispose();
    body.material.dispose();
    ring.geometry.dispose();
    ring.material.dispose();
  }
}

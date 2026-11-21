import test from 'node:test';
import assert from 'node:assert/strict';
import { assetToBlob, renderGlb, renderAsset } from '../../static/pai-3d-render/index.js';

function glbWithJson(value) {
  const json = new TextEncoder().encode(JSON.stringify(value));
  const length = Math.ceil(json.length / 4) * 4;
  const bytes = new Uint8Array(20 + length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, bytes.length, true);
  view.setUint32(12, length, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20);
  bytes.set(json, 20);
  return new Blob([bytes]);
}

test('decodes the server asset contract', async () => {
  const blob = assetToBlob({ type: 'model', format: 'glb', encoding: 'base64', data: 'Z2xURg==' });
  assert.equal(blob.type, 'model/gltf-binary');
  assert.deepEqual([...new Uint8Array(await blob.arrayBuffer())], [103, 108, 84, 70]);
});

test('rejects invalid asset metadata and base64', () => {
  assert.throws(() => assetToBlob({ type: 'image', format: 'glb', encoding: 'base64', data: '' }));
  assert.throws(() => assetToBlob({ type: 'model', format: 'glb', encoding: 'base64', data: '???' }));
});

test('rejects malformed or externally referenced GLB before rendering', async () => {
  await assert.rejects(renderGlb({}, new Blob(['not a GLB'])), /GLB/);
  await assert.rejects(renderGlb({}, glbWithJson({ buffers: [{ uri: 'https://example.test/asset.bin' }] })),
    /self-contained/);
  await assert.rejects(renderAsset({}, { type: 'image' }), /GLB/);
});

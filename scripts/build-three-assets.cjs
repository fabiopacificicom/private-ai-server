const fs = require('fs');
const path = require('path');

const source = path.join('node_modules', 'three');
const destination = path.join('static', 'vendor', 'three');
for (const file of [
  'build/three.module.js',
  'examples/jsm/loaders/GLTFLoader.js',
  'examples/jsm/libs/fflate.module.js',
  'examples/jsm/exporters/GLTFExporter.js',
  'examples/jsm/controls/OrbitControls.js',
  'examples/jsm/utils/BufferGeometryUtils.js',
  'examples/jsm/utils/TextureUtils.js',
  'LICENSE',
]) {
  const target = path.join(destination, file);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.copyFileSync(path.join(source, file), target);
}

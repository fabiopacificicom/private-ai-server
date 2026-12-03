import { LoadingManager, Vector3 } from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { strToU8, zipSync } from 'three/addons/libs/fflate.module.js'

const MAX_BYTES = 50 * 1024 * 1024
const MAX_TRIANGLES = 1_000_000
const NS = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'

function checkGlb(buffer) {
  if (buffer.byteLength < 20 || buffer.byteLength > MAX_BYTES) throw new Error('Invalid GLB size')
  const view = new DataView(buffer)
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2 ||
      view.getUint32(8, true) !== buffer.byteLength || view.getUint32(16, true) !== 0x4e4f534a) {
    throw new Error('Invalid GLB header')
  }
  const length = view.getUint32(12, true)
  if (length > buffer.byteLength - 20) throw new Error('Invalid GLB JSON chunk')
  const model = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, length)).trim())
  if ([...(model.buffers || []), ...(model.images || [])].some(item => item.uri)) {
    throw new Error('External GLB resources are not supported')
  }
}

function meshXml(mesh, id, budget) {
  if (mesh.isSkinnedMesh || mesh.isInstancedMesh || mesh.geometry.morphAttributes.position?.length) {
    throw new Error('Animated or instanced geometry is not supported')
  }
  const geometry = mesh.geometry
  const position = geometry.getAttribute('position')
  const index = geometry.getIndex()
  if (!position || position.itemSize !== 3) throw new Error('Mesh has no vertex positions')
  const count = index ? index.count : position.count
  budget.triangles += count / 3
  if (count % 3 || budget.triangles > MAX_TRIANGLES) throw new Error('Unsupported or oversized triangle mesh')
  const vertices = []
  const point = new Vector3()
  for (let i = 0; i < position.count; i++) {
    point.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld)
    if (![point.x, point.y, point.z].every(Number.isFinite)) throw new Error('Invalid vertex coordinates')
    // glTF uses metres and Y-up; 3MF uses millimetres and Z-up.
    vertices.push(`<vertex x="${point.x * 1000}" y="${-point.z * 1000}" z="${point.y * 1000}"/>`)
  }
  const triangles = []
  const mirrored = mesh.matrixWorld.determinant() < 0
  for (let i = 0; i < count; i += 3) {
    const a = index ? index.getX(i) : i
    const b = index ? index.getX(i + 1) : i + 1
    const c = index ? index.getX(i + 2) : i + 2
    if (![a, b, c].every(value => Number.isInteger(value) && value >= 0 && value < position.count)) {
      throw new Error('Invalid triangle indices')
    }
    triangles.push(`<triangle v1="${a}" v2="${mirrored ? c : b}" v3="${mirrored ? b : c}"/>`)
  }
  return `<object id="${id}" type="model"><mesh><vertices>${vertices.join('')}</vertices><triangles>${triangles.join('')}</triangles></mesh></object>`
}

export async function glbTo3mf(blob) {
  const buffer = await blob.arrayBuffer()
  checkGlb(buffer)
  const manager = new LoadingManager()
  manager.setURLModifier(url => {
    if (!url.startsWith('blob:') && !url.startsWith('data:')) throw new Error('External resources are not allowed')
    return url
  })
  const { scene } = await new GLTFLoader(manager).parseAsync(buffer, '')
  scene.updateMatrixWorld(true)
  const objects = []
  const budget = { triangles: 0 }
  try {
    scene.traverse(object => {
      if (object.isMesh) objects.push(meshXml(object, objects.length + 1, budget))
    })
    if (!objects.length) throw new Error('The model contains no triangle meshes')
    const build = objects.map((_, i) => `<item objectid="${i + 1}"/>`).join('')
    const model = `<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" xmlns="${NS}"><resources>${objects.join('')}</resources><build>${build}</build></model>`
    const types = '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
    const rels = '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    return new Blob([zipSync({ '[Content_Types].xml': strToU8(types), '_rels/.rels': strToU8(rels), '3D/3dmodel.model': strToU8(model) })], { type: 'model/3mf' })
  } finally {
    scene.traverse(object => {
      object.geometry?.dispose()
      const materials = Array.isArray(object.material) ? object.material : object.material ? [object.material] : []
      materials.forEach(material => {
        Object.values(material).forEach(value => { if (value?.isTexture) value.dispose() })
        material.dispose()
      })
    })
  }
}

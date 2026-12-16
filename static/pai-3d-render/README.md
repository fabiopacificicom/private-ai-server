# pai-3d-render

A browser renderer for self-contained GLB assets returned by Private AI Server.
Install this local package with Three.js 0.164.x and use an ES-module-aware
bundler. See the project README for complete API and chat integration examples.

```js
import { renderAsset } from 'pai-3d-render';

const dispose = await renderAsset(container, response.assets[0]);
// Call dispose() when removing the viewer.
```

`assetToBlob(asset)` decodes a server asset; `renderGlb(container, blob)` also
accepts a GLB Blob. Both render methods return a disposer. `disposeViewers()`
disposes all viewers created by this module instance. The container needs a
nonzero size and must remain attached while loading. Only self-contained GLB
2.0 files up to 50 MiB are supported; external asset URLs are rejected.

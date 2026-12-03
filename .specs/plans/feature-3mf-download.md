# Feature: 3MF download for PAI 3D previews

## Objective
Add a geometry-only 3MF download alongside the existing GLB download for each 3D preview.

## Dependencies and stack
Existing vanilla JavaScript UI, locally vendored Three.js and its fflate module; no server or database changes.

## Expected output
- Export self-contained GLBs into millimetre/Z-up 3MF in the browser.
- Preserve the original GLB download and report conversion errors accessibly.
- Test real browser preview interaction, downloads, archive contents, dimensions and errors in isolation.

## Status
[x] Implemented and isolated tests passed (2026-12-03); not deployed to the running server.

Notes: Materials and textures are omitted; Bambu Studio import, mesh integrity and printability remain unverified. Shared Python test environment dependency audit has existing findings; JavaScript lockfile audit passed.

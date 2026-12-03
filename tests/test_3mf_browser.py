"""PAI 3D viewer and downloads through an isolated real browser, without a database."""

import base64
import json
import threading
import zipfile
import xml.etree.ElementTree as ET
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from scene3d import build_glb, parse_scene

ROOT = Path(__file__).resolve().parents[1]
NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}


@pytest.fixture
def browser_page():
    playwright = pytest.importorskip("playwright.sync_api")

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    runtime = playwright.sync_playwright().start()
    browser = runtime.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width": 1440, "height": 960}, accept_downloads=True)
    calls = []
    scene = {"message": "Block", "objects": [{"shape": "box", "position": [0, 0, 0],
             "scale": [0.1, 0.2, 0.3], "rotation": [0, 0, 0], "color": "#809cff"}]}
    glb = build_glb(parse_scene(json.dumps(scene)))

    def route(request_route):
        request = request_route.request
        url = urlsplit(request.url)
        if url.hostname != "127.0.0.1":
            request_route.abort()
        elif url.path == "/" or url.path.startswith("/static/"):
            request_route.continue_()
        else:
            calls.append((url.path, request.post_data_json if request.method == "POST" else None))
            if url.path == "/api/tags":
                result = {"models": [{"name": "Test model", "model": "test-model", "modality": "chat"}], "services": {}}
            elif url.path == "/api/chat":
                result = {"message": {"content": "Block"}, "assets": [{"type": "model", "format": "glb",
                          "encoding": "base64", "data": base64.b64encode(glb).decode()}]}
            else:
                result = {}
            request_route.fulfill(status=200, content_type="application/json", body=json.dumps(result))

    page.route("**/*", route)
    try:
        page.goto(f"http://127.0.0.1:{server.server_port}/static/index.html")
        yield page, calls, glb
    finally:
        browser.close()
        runtime.stop()
        server.shutdown()
        server.server_close()
        thread.join()


def _downloads(page, viewer):
    playwright = pytest.importorskip("playwright.sync_api")
    canvas = viewer.locator("canvas")
    playwright.expect(canvas).to_be_visible(timeout=30000)
    bounds = canvas.bounding_box()
    page.mouse.move(bounds["x"] + 100, bounds["y"] + 100)
    page.mouse.down()
    page.mouse.move(bounds["x"] + 140, bounds["y"] + 120, steps=4)
    page.mouse.up()
    with page.expect_download() as glb_event:
        viewer.get_by_role("link", name="Download GLB").click()
    with page.expect_download() as mf_event:
        viewer.get_by_role("button", name="Download 3MF").click()
    glb, mf = glb_event.value, mf_event.value
    assert glb.suggested_filename == "model.glb"
    assert mf.suggested_filename == "model.3mf"
    assert glb.failure() is None and mf.failure() is None
    glb_bytes = glb.path().read_bytes()
    assert glb_bytes[:4] == b"glTF"
    with zipfile.ZipFile(mf.path()) as archive:
        assert set(archive.namelist()) == {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"}
        model = ET.fromstring(archive.read("3D/3dmodel.model"))
    assert model.attrib["unit"] == "millimeter"
    assert model.findall(".//m:triangle", NS)
    playwright.expect(viewer.get_by_role("status")).to_contain_text("Check size and mesh")
    return glb_bytes, model


def test_rejects_bad_glb_and_external_resources(browser_page):
    page, _, _ = browser_page
    errors = page.evaluate("""async () => {
      const { glbTo3mf } = await import('/static/pai-3mf-export.js');
      const json = new TextEncoder().encode(JSON.stringify({buffers: [{uri: 'https://example.test/a.bin'}]}));
      const size = Math.ceil(json.length / 4) * 4;
      const bytes = new Uint8Array(20 + size);
      const header = new DataView(bytes.buffer);
      header.setUint32(0, 0x46546c67, true); header.setUint32(4, 2, true);
      header.setUint32(8, bytes.length, true); header.setUint32(12, size, true);
      header.setUint32(16, 0x4e4f534a, true); bytes.fill(32, 20); bytes.set(json, 20);
      return await Promise.all([new Blob(['bad']), new Blob([bytes])].map(async blob => {
        try { await glbTo3mf(blob); return 'unexpected success'; }
        catch (error) { return error.message; }
      }));
    }""")
    assert "Invalid GLB" in errors[0]
    assert "External" in errors[1]


def test_failed_conversion_keeps_original_download_and_reports_error(browser_page):
    page, _, _ = browser_page
    page.evaluate("""async () => {
      const { add3mfDownload } = await import('/static/pai-3mf-download.js');
      const actions = document.createElement('div');
      actions.id = 'test-3mf-actions';
      const original = document.createElement('a');
      original.textContent = 'Download GLB'; original.href = '#original';
      actions.append(original);
      const status = document.createElement('span'); status.setAttribute('role', 'status');
      document.body.append(actions, status);
      add3mfDownload(actions, new Blob(['bad']), status);
    }""")
    page.locator('#test-3mf-actions').get_by_role('button', name='Download 3MF').click()
    pytest.importorskip("playwright.sync_api").expect(page.get_by_role('status').last).to_contain_text('3MF export failed')
    assert page.locator('#test-3mf-actions').get_by_role('link', name='Download GLB').is_visible()
    assert page.locator('#test-3mf-actions').get_by_role('button', name='Download 3MF').is_enabled()


def test_sample_viewer_and_both_downloads(browser_page):
    page, _, _ = browser_page
    page.locator("#modeMenu summary").click()
    page.get_by_role("button", name="3D sample").click()
    viewer = page.locator(".model-viewer-message").last
    _downloads(page, viewer)


def test_scene_chat_to_preview_and_3mf(browser_page):
    page, calls, expected_glb = browser_page
    page.locator("#model").select_option("test-model")
    page.locator("#modeMenu summary").click()
    page.get_by_role("button", name="3D scene", exact=True).click()
    page.get_by_role("textbox", name="Message").fill("Create a small block")
    page.get_by_role("button", name="Send message").click()
    viewer = page.locator(".model-viewer-message").last
    pytest.importorskip("playwright.sync_api").expect(viewer.get_by_text("Generated 3D scene")).to_be_visible(timeout=30000)
    glb, model = _downloads(page, viewer)
    assert glb == expected_glb
    scene_request = next(body for path, body in calls if path == "/api/chat")
    assert scene_request["scene_3d"] is True and scene_request["stream"] is False
    vertices = model.findall(".//m:vertex", NS)
    coords = [[float(v.attrib[axis]) for v in vertices] for axis in ("x", "y", "z")]
    assert [round(max(values) - min(values)) for values in coords] == [100, 300, 200]

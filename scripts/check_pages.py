"""Run the production worker in CI, check the examples and capture the portfolio preview."""
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from playwright.sync_api import sync_playwright

from scripts.build_pages import SITE


def check(page, url):
    page.set_default_timeout(120_000)
    requests = []
    page.on("request", lambda r: requests.append((r.method, r.url)))
    page.on("pageerror", lambda error: print("Page error:", error))
    page.goto(url)
    page.get_by_text("Ảnh mẫu · Kết quả tính sẵn").wait_for()
    assert not any(path.endswith((".onnx", ".wasm")) for _, path in requests)
    path = SITE / "samples" / "results.json"
    examples = json.loads(path.read_text("utf-8"))
    for name, reference in examples.items():
        result = page.evaluate("""async name => {
            const image = await createImageBitmap(await (await fetch('./samples/'+name)).blob());
            try {
                return await analyzeHere(image, new AbortController().signal);
            } finally {
                image.close();
            }
        }""", name)
        print(name, "FP32", reference["levels"], "browser", result["levels"], flush=True)
        assert result["levels"] == reference["levels"], name
        del result["latency_ms"]
        examples[name] = result
    path.write_text(json.dumps(examples, ensure_ascii=False), "utf-8")
    page.reload()
    page.get_by_text("Mức 2 · Nước tới vành hoặc cao hơn").wait_for()
    page.locator("#view").wait_for()
    page.screenshot(path=SITE / "preview.png", full_page=True)
    page.get_by_role("button", name="Xe máy sát lề").click()
    page.get_by_text("Mức 0 · Chưa thấy nước ngập lốp").wait_for()
    page.locator("#file").set_input_files(SITE / "samples" / "saigon-3.jpg")
    page.get_by_text("Xử lý trong", exact=False).wait_for()
    assert "Mức 2" in page.locator("#summaries").inner_text()
    assert all(method == "GET" and path.startswith(url) for method, path in requests)
    page.set_viewport_size({"width": 375, "height": 812})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def main():
    handler = partial(SimpleHTTPRequestHandler, directory=str(SITE))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd, sync_playwright() as playwright:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        browser = playwright.chromium.launch(channel="chrome")
        try:
            page = browser.new_page(viewport={"width": 1120, "height": 880}, color_scheme="light")
            check(page, f"http://127.0.0.1:{httpd.server_port}/")
        finally:
            browser.close()
            httpd.shutdown()


if __name__ == "__main__":
    main()

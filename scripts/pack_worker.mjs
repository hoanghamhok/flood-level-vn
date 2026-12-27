// Package the same verified demo for a separate HTTPS origin. No uploads or API keys.
// Usage after check_pages: node scripts/pack_worker.mjs web-v1 /path/to/worker/index.js
import {readFile, writeFile} from "node:fs/promises";
import {resolve} from "node:path";

const [tag, target] = process.argv.slice(2);
if (!/^web-v[0-9]+$/.test(tag) || !target) throw new Error("Expected a web release and an output path");
const read = name => readFile(resolve("_site", name));
const files = {};
for (const name of ["index.html", "models.json", "samples/results.json", "vision.mjs", "inference.mjs",
    "ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs"]) {
  files["/"+name] = (await read(name)).toString("utf8");
}
for (const name of Object.keys(JSON.parse(files["/samples/results.json"]))) {
  if (!/^saigon-[123]\.jpg$/.test(name)) throw new Error("Unexpected sample");
  files["/samples/"+name] = (await read("samples/"+name)).toString("base64");
}
const config = JSON.parse(files["/models.json"]);
const assets = [config.detector,config.classifier,...config.members].map(m=>m.file);
assets.push("ort-wasm-simd-threaded.wasm","onnxruntime-LICENSE","onnxruntime-ThirdPartyNotices.txt");

async function serve(request) {
  if (!["GET","HEAD"].includes(request.method)) return new Response(null,{status:405});
  const path = new URL(request.url).pathname;
  const key = path === "/" ? "/index.html" : path;
  const name = key.slice(1);
  if (assets.includes(name)) {
    // Only serve the release allowlist. Never forward the visitor's cookies or authorization.
    let upstream;
    for (let attempt = 0; attempt < 3; attempt++) {
      upstream = await fetch(release + name, {
        redirect:"follow",
        headers:{"User-Agent":"Flood-Level-VN/1.0 (+https://github.com/hoanghamhok/flood-level-vn)",
          Accept:"application/octet-stream"}
      });
      if (upstream.ok) break;
      console.error("Release fetch",name,upstream.status);
      await upstream.body?.cancel();
      if (upstream.status < 500) break;
      await new Promise(resolve => setTimeout(resolve, 300 * (attempt + 1)));
    }
    if (!upstream.ok) return new Response("Asset unavailable",{
      status:502,headers:{"cache-control":"no-store"}
    });
    const type = name.endsWith(".wasm") ? "application/wasm" :
      name.endsWith(".onnx") ? "application/octet-stream" : "text/plain";
    return new Response(request.method === "HEAD" ? null : upstream.body,{
      headers:{"content-type":type,"cache-control":"public, max-age=604800, immutable"}
    });
  }
  if (!Object.hasOwn(files,key)) return new Response("Not found",{status:404});
  const jpeg = key.endsWith(".jpg");
  const type = jpeg ? "image/jpeg" : key.endsWith(".mjs") ? "text/javascript" :
    key.endsWith(".json") ? "application/json" : "text/html";
  const body = jpeg ? Uint8Array.from(atob(files[key]),c=>c.charCodeAt(0)) : files[key];
  return new Response(request.method === "HEAD" ? null : body,{
    headers:{"content-type":type + (jpeg ? "" : "; charset=utf-8"),"cache-control":"no-cache"}
  });
}

const release = "https://github.com/hoanghamhok/flood-level-vn/releases/download/" + tag + "/";
await writeFile(target, [
  "const files = "+JSON.stringify(files)+";",
  "const assets = "+JSON.stringify(assets)+";",
  "const release = "+JSON.stringify(release)+";",
  serve.toString(),
  "export default {fetch:serve};"
].join("\n"));

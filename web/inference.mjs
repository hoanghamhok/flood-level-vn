import * as ort from "./ort.wasm.min.mjs";
import {classify, crop, decide, detections, detectorInput} from "./vision.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
const progress = text => postMessage({progress:text});

async function load(model, label) {
  let response = await fetch(model.file, {cache:"force-cache"});
  if (!response.ok) response = await fetch(model.file, {cache:"reload"});
  if (!response.ok) throw new Error("Không tải được mô hình.");
  const bytes = new Uint8Array(model.bytes);
  const stream = response.body.getReader();
  let offset = 0, percent = -1;
  while (true) {
    const {done, value} = await stream.read();
    if (done) break;
    bytes.set(value, offset);
    offset += value.length;
    const next = Math.floor(100 * offset / bytes.length);
    if (next !== percent) progress(label + " · " + next + "%");
    percent = next;
  }
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const digest = Array.from(hash, b => b.toString(16).padStart(2,"0")).join("");
  if (offset !== bytes.length || digest !== model.sha256) throw new Error("Mô hình tải về không khớp.");
  return ort.InferenceSession.create(bytes, {executionProviders:["wasm"]});
}

async function run(session, data, size) {
  const input = new ort.Tensor("float32", data, [1,3,size,size]);
  const result = await session.run({[session.inputNames[0]]:input});
  return result[session.outputNames[0]].data;
}

async function predict(image, config) {
  const detector = await load(config.detector, "Tìm xe");
  const vehicles = detections(await run(detector, detectorInput(image), 640), image);
  await detector.release();

  // Invisible vehicles never contribute a level or a score to the UI.
  const cars = vehicles.filter(v => v.kind === "ô tô" && v.visible);
  if (cars.length) {
    const session = await load(config.classifier, "Đánh giá ô tô");
    const {size} = config.car;
    for (const v of cars) classify(v, await run(session, crop(image,v.box,size),size), config.car);
    await session.release();
  }
  const bikes = vehicles.filter(v => v.kind === "xe máy" && v.visible);
  if (bikes.length) {
    const {size, wheel_top} = config.bike;
    const sums = bikes.map(() => new Float64Array(3));
    for (const [index, member] of config.members.entries()) {
      const session = await load(member, "Đánh giá xe máy · " + (index+1) + "/" + config.members.length);
      for (const [i, v] of bikes.entries()) {
        const input = crop(image, v.box, size, member.view === "wheels" ? wheel_top : 0);
        const p = await run(session, input, size);
        p.forEach((value,j) => sums[i][j] += value / config.members.length);
      }
      await session.release();
    }
    bikes.forEach((v,i) => classify(v, sums[i], config.bike));
  }
  return decide(vehicles);
}

self.onmessage = async ({data:bitmap}) => {
  try {
    const start = performance.now();
    const {width,height} = bitmap;
    const canvas = new OffscreenCanvas(width,height);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap,0,0);
    bitmap.close();
    const image = ctx.getImageData(0,0,width,height);
    canvas.width = canvas.height = 1;
    const config = await (await fetch("./models.json")).json();
    const result = await predict(image, config);
    postMessage({result:{...result, latency_ms:performance.now()-start}});
  } catch (error) {
    console.error(error);
    postMessage({error:"Không chạy được mô hình. Kiểm tra kết nối hoặc thử trên máy tính.", detail:String(error)});
  }
};

// Browser equivalent of floodlevel/pipeline.py. Pixel coordinates are in the original image.
const classes = [[2, "ô tô"], [3, "xe máy"], [5, "xe buýt"], [7, "xe tải"]];
const clamp = (x, high) => Math.min(high, Math.max(0, x));

// Bilinear 8-bit resize using pixel centers. Write directly to three planar channels.
function resize({data, width}, [x, y, right, bottom], w, h, stride, bgr) {
  const output = new Float32Array(3 * stride * stride);
  if (bgr) output.fill(114);
  const cols = Array.from({length: w}, (_, i) => {
    const u = clamp((i + .5) * (right - x) / w - .5, right - x - 1) + x;
    return [4 * Math.floor(u), 4 * Math.ceil(u), u % 1];
  });
  for (let j = 0; j < h; j++) {
    const v = clamp((j + .5) * (bottom - y) / h - .5, bottom - y - 1) + y;
    const a = 4 * width * Math.floor(v), b = 4 * width * Math.ceil(v), t = v % 1;
    for (let i = 0; i < w; i++) {
      const [left, right, s] = cols[i];
      for (let c = 0; c < 3; c++) {
        const u = left + c, z = right + c;
        const top = (1 - s) * data[a + u] + s * data[a + z];
        const bot = (1 - s) * data[b + u] + s * data[b + z];
        const value = Math.round((1 - t) * top + t * bot);
        output[(bgr ? 2 - c : c) * stride * stride + j * stride + i] = bgr ? value : value / 255;
      }
    }
  }
  return output;
}

export function detectorInput(image) {
  const {width, height} = image, r = 640 / Math.max(width, height);
  // Python round() sends a half-integer to the nearest even dimension.
  const dim = x => Math.max(1, x % 2 === .5 ? Math.floor(x) : Math.round(x));
  return resize(image, [0, 0, width, height], dim(width * r), dim(height * r), 640, true);
}

// Match the classifier's antialiased 256 -> 224 resize with separable filters.
function filter(size) {
  const scale = 256 / size;
  return Array.from({length: size}, (_, i) => {
    const center = (i + .5) * scale - .5, taps = [];
    let sum = 0;
    for (let j = Math.max(0, Math.ceil(center - scale)); j <= Math.min(255, center + scale); j++) {
      const weight = 1 - Math.abs(j - center) / scale;
      taps.push([j, weight]);
      sum += weight;
    }
    return taps.map(([j, w]) => [j, w / sum]);
  });
}

export function crop(image, box, size, wheelTop = 0) {
  const [x, y, r, b] = box;
  const src = resize(image, [x, y + Math.floor(wheelTop * (b - y)), r, b], 256, 256, 256, false);
  const taps = filter(size), tmp = new Float32Array(256 * size), dst = new Float32Array(3 * size * size);
  for (let c = 0; c < 3; c++) {
    tmp.fill(0);
    for (let y = 0; y < size; y++) {
      for (const [j, w] of taps[y]) {
        for (let x = 0; x < 256; x++) tmp[y * 256 + x] += w * src[(c * 256 + j) * 256 + x];
      }
      for (let x = 0; x < size; x++) {
        for (const [i, w] of taps[x]) dst[(c * size + y) * size + x] += w * tmp[y * 256 + i];
      }
    }
  }
  return dst;
}

function iou([a,b,c,d], [x,y,r,s]) {
  const area = Math.max(0, Math.min(c,r)-Math.max(x,a)) * Math.max(0, Math.min(d,s)-Math.max(y,b));
  return area / ((c-a)*(d-b) + (r-x)*(s-y) - area + 1e-9);
}

export function detections(output, {width, height}) {
  const candidates = [], scale = Math.max(width, height) / 640;
  let p = 0;
  for (const stride of [8, 16, 32]) {
    for (let y = 0; y < 640 / stride; y++) {
      for (let x = 0; x < 640 / stride; x++, p += 85) {
        let score = .35, kind;
        for (const [id, name] of classes) {
          const s = output[p + 4] * output[p + 5 + id];
          if (s > score) { score = s; kind = name; }
        }
        if (!kind) continue;
        const k = stride * scale, cx = (x + output[p]) * k, cy = (y + output[p+1]) * k;
        const w = Math.exp(output[p+2]) * k / 2, h = Math.exp(output[p+3]) * k / 2;
        candidates.push({kind, score, box: [clamp(cx-w,width), clamp(cy-h,height),
          clamp(cx+w,width), clamp(cy+h,height)]});
      }
    }
  }
  const kept = [];
  for (const v of candidates.sort((a,b) => b.score - a.score)) {
    if (!kept.some(o => iou(o.box, v.box) > .5)) kept.push(v);
  }
  const vehicles = [];
  for (const v of kept) {
    const [x,y,r,b] = v.box, w = r-x, h = b-y;
    if (Math.min(w,h) < 40) continue;
    const visible = x > .005*width && r < .995*width && b < .995*height && !kept.some(o => {
      const [x1,y1,x2,y2] = o.box;
      return o !== v && y1 < b && b < y2 && Math.min(r,x2)-Math.max(x,x1) > .6*w;
    });
    const box = [clamp(x-.1*w,width), clamp(y-.1*h,height),
      clamp(r+.1*w,width), clamp(b+.1*h,height)].map(Math.floor);
    vehicles.push({kind:v.kind, box, visible, supported:v.kind==="ô tô" || v.kind==="xe máy",
      accepted:false, level:null, confidence:null});
  }
  return vehicles;
}

export function classify(vehicle, probs, config) {
  let p = Array.from(probs);
  if (vehicle.kind === "ô tô") {
    p = p.map(v => Math.max(1e-8,v) ** (1 / config.temperature));
    const sum = p.reduce((a,b) => a+b);
    p = p.map(v => v/sum);
    const costs = p.map((_,i) => p.reduce((total,v,j) =>
      total + v * (i >= j ? i-j : (j-i)*config.under_cost), 0));
    vehicle.level = costs.indexOf(Math.min(...costs));
  } else {
    vehicle.level = p.indexOf(Math.max(...p));
  }
  vehicle.confidence = Math.max(...p);
  vehicle.accepted = vehicle.visible && vehicle.confidence >= config.min_confidence;
}

export function decide(vehicles) {
  const levels = {};
  for (const v of vehicles) {
    if (v.accepted) levels[v.kind] = Math.max(levels[v.kind] ?? 0, v.level);
  }
  const status = !vehicles.length ? "no_vehicle" : !vehicles.some(v => v.supported) ? "unsupported"
    : Object.keys(levels).length ? "ok" : "uncertain";
  return {vehicles, levels, status};
}

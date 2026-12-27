"""Build the public, browser-only demo from the verified ONNX release."""
import base64
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

from floodlevel.download import CAR_DEMO, MOTORBIKE, sha256
from floodlevel.paths import MODELS, ROOT
from floodlevel.pipeline import FloodPipeline

SITE = ROOT / "_site"
WEB = ROOT / "web"
ORT_VERSION = "1.31.1"
ORT_INTEGRITY = "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="


def runtime():
    """Serve the matching JavaScript and WASM together, with no third-party requests at runtime."""
    url = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
    with tempfile.TemporaryFile() as package:
        with urllib.request.urlopen(url, timeout=90) as response:
            shutil.copyfileobj(response, package)
        package.seek(0)
        if hashlib.file_digest(package, "sha512").digest() != base64.b64decode(ORT_INTEGRITY):
            raise ValueError("Unexpected onnxruntime-web package")
        package.seek(0)
        with tarfile.open(fileobj=package, mode="r:gz") as tar:
            for name in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
                with tar.extractfile("package/dist/" + name) as src, (SITE / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        shutil.copyfile(Path(onnxruntime.__file__).parent / name, SITE / ("onnxruntime-" + name))


def pack(model, name):
    """Store large weight tensors in FP16. Cast back to FP32 for WASM operators."""
    casts = []
    graph = model.graph
    for weight in graph.initializer:
        if weight.data_type != TensorProto.FLOAT or len(weight.raw_data) < 4096:
            continue
        original = weight.name
        half = numpy_helper.to_array(weight).astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError(f"Overflow in {original}")
        weight.CopyFrom(numpy_helper.from_array(half, original + "_fp16"))
        casts.append(helper.make_node("Cast", [weight.name], [original], to=TensorProto.FLOAT))
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    path = SITE / (name + ".onnx")
    onnx.save(model, path)
    digest = sha256(path)
    target = SITE / f"{name}-{digest[:12]}.onnx"
    path.replace(target)
    return dict(file=target.name, bytes=target.stat().st_size, sha256=digest)


def bike_members():
    """One session at a time keeps the six-member ensemble within the browser memory budget."""
    model = onnx.load(ROOT / MOTORBIKE[0])
    outputs = [n.output[0] for n in model.graph.node if n.op_type == "Softmax"]
    if len(outputs) != 6:
        raise ValueError("Expected six motorbike classifiers")
    for output in outputs:
        model.graph.value_info.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, [1, 3]))
    extractor = onnx.utils.Extractor(model)
    members = []
    for i, output in enumerate(outputs):
        view = "image" if i < 3 else "wheels"
        member = extractor.extract_model([view], [output])
        members.append(dict(view=view, **pack(member, f"bike-{i}")))
    return members


def samples():
    """Only the three bundled examples have precomputed results. No user input is cached."""
    pipeline = FloodPipeline(MODELS)
    if "xe máy" not in pipeline.supported:
        raise ValueError("Missing motorbike model")
    results = {}
    for path in sorted((WEB / "samples").glob("saigon-*.jpg")):
        shutil.copyfile(path, SITE / "samples" / path.name)
        results[path.name] = pipeline(cv2.imread(str(path)))
    return results


def main():
    for name, _, digest in [*CAR_DEMO, MOTORBIKE]:
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Unexpected model: {name}")
    (SITE / "samples").mkdir(parents=True, exist_ok=True)
    runtime()
    examples = samples()
    config = json.loads((MODELS / "deploy.json").read_text("utf-8"))
    bike = json.loads((MODELS / "motorbike.json").read_text("utf-8"))
    manifest = dict(
        car=config, bike=bike,
        detector=pack(onnx.load(MODELS / config["detector"]), "detector"),
        classifier=pack(onnx.load(MODELS / config["classifier"]), "car"),
        members=bike_members(),
    )
    for filename, data in (("models.json", manifest), ("samples/results.json", examples)):
        (SITE / filename).write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    for name in ("inference.mjs", "vision.mjs"):
        shutil.copyfile(WEB / name, SITE / name)
    html = (WEB / "index.html").read_text("utf-8")
    html = html.replace('<html lang="vi">', '<html lang="vi" data-browser>')
    (SITE / "index.html").write_text(html, "utf-8")


if __name__ == "__main__":
    main()

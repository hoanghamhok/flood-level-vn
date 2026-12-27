import test from "node:test";
import assert from "node:assert/strict";
import {classify, decide, detections, detectorInput, crop} from "../web/vision.mjs";

test("YOLOX expects BGR with padding, classifiers expect normalized RGB", () => {
  const image = {width:2, height:1, data:[255,0,40,255, 255,0,40,255]};
  const input = detectorInput(image);
  assert.equal(input[0],40);
  assert.equal(input[640*640*2],255);
  assert.equal(input[640*320],114);
  const rgb = crop(image,[0,0,2,1],224);
  assert.ok(Math.abs(rgb[0]-1) < 1e-6);
  assert.ok(Math.abs(rgb.at(-1)-40/255) < 1e-6);
});

test("duplicate boxes collapse across classes and border vehicles cannot contribute levels", () => {
  const output = new Float32Array(8400*85);
  for (const [column,kind,confidence] of [[4,3,.97],[5,2,.9]]) {
    const offset = (80*10+column)*85;
    output.set([0,0,Math.log(10),Math.log(10),1],offset);
    output[offset+5+kind] = confidence;
  }
  const found = detections(output,{width:640,height:640});
  assert.equal(found.length,1);
  assert.equal(found[0].kind,"xe máy");
  assert.equal(found[0].visible,false);
  classify(found[0],[0,0,1],{min_confidence:.8});
  assert.equal(decide(found).status,"uncertain");
});

test("separate scales retain zero and reject low confidence", () => {
  const car = {kind:"ô tô",visible:true,supported:true};
  const bike = {kind:"xe máy",visible:true,supported:true};
  classify(car,[0,0,0,.95,.05],{temperature:1,under_cost:2,min_confidence:.8});
  classify(bike,[.8,.1,.1],{min_confidence:.8});
  assert.deepEqual(decide([bike,car]).levels,{"xe máy":0,"ô tô":3});
  classify(bike,[.2,.1,.7],{min_confidence:.8});
  assert.deepEqual(decide([bike,car]).levels,{"ô tô":3});
  assert.equal(decide([]).status,"no_vehicle");
  assert.equal(decide([{supported:false}]).status,"unsupported");
});

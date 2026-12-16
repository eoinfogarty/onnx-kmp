// Serve synthetic ONNX fixtures and test ORT WASM assets without bundling them into the main artifact.
for (const name of ["linear_dynamic.onnx", "split_named.onnx", "add_two.onnx", "multi_dtype.onnx"]) {
  config.files.push({ pattern: "kotlin/ie/redstar/onnx/fixtures/" + name, included: false, watched: false });
}
for (const name of [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jspi.wasm",
  "ort-wasm-simd-threaded.jspi.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
]) {
  config.files.push({ pattern: "kotlin/custom-ort/" + name, included: false, watched: false });
}
config.proxies = {
  ...config.proxies,
  "/fixtures/": "/base/kotlin/ie/redstar/onnx/fixtures/",
  "/custom-ort/": "/base/kotlin/custom-ort/",
};
config.client.mocha = { timeout: 120000 };
config.browserNoActivityTimeout = 150000;

// Intra-repo tests consume local resources rather than a published Maven package.
config.webpack.resolve.alias = {
  "onnx-kmp-onnx-kmp/ie/redstar/onnx/worker.mjs":
    require("path").resolve(__dirname, "kotlin/ie/redstar/onnx/worker.mjs"),
};

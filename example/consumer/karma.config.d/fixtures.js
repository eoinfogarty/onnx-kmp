// Serve only the model fixture for clean-consumer tests; worker.mjs must resolve directly from the published package.
config.files.push({ pattern: "kotlin/linear_dynamic.onnx", included: false, watched: false });
config.proxies = {
    ...config.proxies,
    "/linear_dynamic.onnx": "/base/kotlin/linear_dynamic.onnx",
};
config.client.mocha = { timeout: 120000 };
config.browserNoActivityTimeout = 150000;

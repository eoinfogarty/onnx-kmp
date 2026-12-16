// Monorepo-only workaround: local `:onnx-kmp` project dependencies resolve worker assets at a different path than
// published Maven KLIBs. External consumers do not need this webpack config.
config.resolve.alias = {
    ...config.resolve.alias,
    "onnx-kmp-onnx-kmp/ie/redstar/onnx/worker.mjs":
        require("path").resolve(__dirname, "kotlin/ie/redstar/onnx/worker.mjs"),
};

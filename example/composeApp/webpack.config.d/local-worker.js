// Local project dependencies use a different resource path from published KLIBs.
config.resolve.alias = {
    ...config.resolve.alias,
    "onnx-kmp-onnx-kmp/ie/redstar/onnx/worker.mjs":
        require("path").resolve(__dirname, "kotlin/ie/redstar/onnx/worker.mjs"),
};

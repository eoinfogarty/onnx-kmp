import * as ort from "onnxruntime-web/webgpu";

let session = null;

function mapShape(shape) {
  if (!Array.isArray(shape)) return [];
  return shape.map((dim) =>
    typeof dim === "number" && Number.isFinite(dim) && dim >= 0 ? Math.trunc(dim) : -1
  );
}

function mapMetadataList(list) {
  if (!Array.isArray(list)) return [];
  return list.map((item) => ({
    name: String(item?.name ?? ""),
    elementType: item?.isTensor ? String(item.type ?? "unknown") : "unknown",
    shape: item?.isTensor ? mapShape(item.shape) : [],
  }));
}

function copyOutputData(type, rawData, name) {
  switch (type) {
    case "float32":
      return new Float32Array(rawData);
    case "int64":
      return new BigInt64Array(rawData);
    case "int32":
      return new Int32Array(rawData);
    case "uint8":
    case "bool":
      return new Uint8Array(rawData);
    default:
      throw new Error(`Unsupported output tensor type '${String(type)}' for '${name}'`);
  }
}

async function handleInit(data) {
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? data.intraOpNumThreads : 1;
  if (data.webOrtAssetBaseUrl) {
    const base = data.webOrtAssetBaseUrl;
    ort.env.wasm.wasmPaths = base.endsWith("/") ? base : base + "/";
  }

  let modelBytes = data.bytes;
  if (data.modelUrl) {
    const response = await fetch(data.modelUrl);
    if (!response.ok) {
      throw new Error(`Failed to fetch ONNX model '${data.modelUrl}': HTTP ${response.status}`);
    }
    modelBytes = new Uint8Array(await response.arrayBuffer());
  }

  const canTryWebGpu =
    data.executionProvider === "auto" && typeof navigator !== "undefined" && "gpu" in navigator;
  if (canTryWebGpu) {
    try {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu", "wasm"],
      });
    } catch (_) {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
      });
    }
  } else {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
    });
  }

  return {
    inputs: mapMetadataList(session.inputMetadata),
    outputs: mapMetadataList(session.outputMetadata),
  };
}

async function handleRun(data) {
  if (!session) {
    throw new Error("ONNX session is closed");
  }
  const { inputs, outputNames } = data;
  const feeds = Object.create(null);
  let result = null;
  try {
    for (const entry of inputs) {
      feeds[entry.name] = new ort.Tensor(entry.type, entry.data, entry.shape);
    }

    result = await session.run(feeds, outputNames);
    const outputs = [];
    const transfer = [];
    for (const name of outputNames) {
      const tensor = result?.[name];
      if (!tensor) {
        throw new Error(`Missing output tensor '${name}'`);
      }
      const dims = Array.from(tensor.dims);
      if (dims.some((dim) => !Number.isSafeInteger(dim) || dim < 0)) {
        throw new Error(`Invalid shape for output tensor '${name}'`);
      }
      const rawData = await tensor.getData();
      const copy = copyOutputData(tensor.type, rawData, name);
      outputs.push({ name, elementType: tensor.type, shape: dims, data: copy });
      transfer.push(copy.buffer);
    }
    return { outputs, transfer };
  } finally {
    for (const tensor of Object.values(feeds)) tensor.dispose();
    for (const tensor of Object.values(result ?? {})) tensor.dispose();
  }
}

self.onmessage = async (event) => {
  const data = event?.data ?? {};
  const { id, type } = data;
  try {
    if (type === "init") {
      const meta = await handleInit(data);
      self.postMessage({ id, ...meta });
    } else if (type === "run") {
      const { outputs, transfer } = await handleRun(data);
      self.postMessage({ id, outputs }, transfer);
    } else {
      self.postMessage({ id, error: `Unknown worker message type: ${String(type)}` });
    }
  } catch (error) {
    self.postMessage({ id, error: String(error?.message || error) });
  }
};

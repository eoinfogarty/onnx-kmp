import * as ort from "onnxruntime-web/wasm";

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

  session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
  return {
    inputs: mapMetadataList(session.inputMetadata),
    outputs: mapMetadataList(session.outputMetadata),
  };
}

async function handleRun(data) {
  if (!session) {
    throw new Error("ONNX session is closed");
  }
  const { inputs, outputNames, maxOutputElements } = data;
  const feeds = Object.create(null);
  let result = null;
  try {
    for (const entry of inputs) {
      feeds[entry.name] = new ort.Tensor("float32", entry.data, entry.shape);
    }

    result = await session.run(feeds, outputNames);
    const outputs = [];
    const transfer = [];
    for (const name of outputNames) {
      const tensor = result?.[name];
      if (!tensor) {
        throw new Error(`Missing output tensor '${name}'`);
      }
      if (tensor.type !== "float32") {
        throw new Error(`Expected float32 output tensor '${name}', got ${String(tensor.type)}`);
      }
      // Bound the copy here. Kotlin checks the shape and element count on receipt.
      if (tensor.data.length > maxOutputElements) {
        throw new Error(`Output tensor '${name}' exceeds maxOutputElements (${maxOutputElements})`);
      }
      const dims = Array.from(tensor.dims);
      if (dims.some(dim => !Number.isSafeInteger(dim) || dim < 0)) {
        throw new Error(`Invalid shape for output tensor '${name}'`);
      }
      // Copy before disposing ORT output tensors so the transferred buffer is worker-owned.
      const copy = new Float32Array(tensor.data);
      outputs.push({ name, shape: dims, data: copy });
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
    } else if (type === "close") {
      await session?.release();
      session = null;
      self.postMessage({ id });
    } else {
      self.postMessage({ id, error: `Unknown worker message type: ${String(type)}` });
    }
  } catch (error) {
    self.postMessage({ id, error: String(error?.message || error) });
  }
};

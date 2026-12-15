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
  if (session) {
    await session.release().catch(() => {});
    session = null;
  }

  const requestedThreads =
    typeof data.intraOpNumThreads === "number" && data.intraOpNumThreads > 0
      ? Math.trunc(data.intraOpNumThreads)
      : 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? requestedThreads : 1;

  if (typeof data.webOrtAssetBaseUrl === "string" && data.webOrtAssetBaseUrl.length > 0) {
    const base = data.webOrtAssetBaseUrl.endsWith("/")
      ? data.webOrtAssetBaseUrl
      : `${data.webOrtAssetBaseUrl}/`;
    ort.env.wasm.wasmPaths = base;
  } else {
    ort.env.wasm.wasmPaths = undefined;
  }

  let modelBytes;
  if (data.sourceKind === "bytes") {
    if (!(data.bytes instanceof Uint8Array) || data.bytes.byteLength === 0) {
      throw new Error("Model byte array must not be empty");
    }
    modelBytes = data.bytes;
  } else if (data.sourceKind === "url") {
    const response = await fetch(data.modelUrl);
    if (!response.ok) {
      throw new Error(`Failed to fetch ONNX model '${data.modelUrl}': HTTP ${response.status}`);
    }
    modelBytes = new Uint8Array(await response.arrayBuffer());
  } else {
    throw new Error(`Unsupported model source kind: ${String(data.sourceKind)}`);
  }

  const created = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
  });
  session = created;
  return {
    inputs: mapMetadataList(created.inputMetadata),
    outputs: mapMetadataList(created.outputMetadata),
  };
}

function validatedElementCount(name, dims, maxOutputElements) {
  if (!Array.isArray(dims)) {
    throw new Error(`Output tensor '${name}' is missing shape dimensions`);
  }
  let hasZero = false;
  for (const rawDim of dims) {
    if (typeof rawDim !== "number" || !Number.isFinite(rawDim) || rawDim < 0) {
      throw new Error(`Concrete output tensor '${name}' has invalid dimension ${String(rawDim)}`);
    }
    if (rawDim === 0) hasZero = true;
  }
  if (hasZero) return 0;
  let product = 1;
  for (const rawDim of dims) {
    const dim = Math.trunc(rawDim);
    if (product > Math.floor(maxOutputElements / dim)) {
      throw new Error(`Output tensor '${name}' exceeds maxOutputElements (${maxOutputElements})`);
    }
    product *= dim;
  }
  return product;
}

async function handleRun(data) {
  if (!session) {
    throw new Error("ONNX session is closed");
  }
  const inputEntries = Array.isArray(data.inputs) ? data.inputs : [];
  const outputNames = Array.isArray(data.outputNames) ? data.outputNames : [];
  if (outputNames.length === 0) {
    throw new Error("At least one output tensor name is required");
  }
  const maxOutputElements = Number(data.maxOutputElements);
  const inputTensors = [];
  let result = null;
  try {
    const feeds = Object.create(null);
    for (const entry of inputEntries) {
      const floatData = entry.data instanceof Float32Array ? entry.data : new Float32Array(entry.data);
      const shape = Array.isArray(entry.shape) ? entry.shape : [];
      const tensor = new ort.Tensor("float32", floatData, shape);
      inputTensors.push(tensor);
      feeds[entry.name] = tensor;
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
      const dims = Array.from(tensor.dims ?? []);
      const expectedCount = validatedElementCount(name, dims, maxOutputElements);
      if (tensor.data.length !== expectedCount) {
        throw new Error(`Output tensor '${name}' length ${tensor.data.length} != expected ${expectedCount}`);
      }
      // Copy before disposing ORT output tensors so the transferred buffer is worker-owned.
      const copy = new Float32Array(tensor.data);
      outputs.push({ name, shape: dims, data: copy });
      transfer.push(copy.buffer);
    }
    return { outputs, transfer };
  } finally {
    for (const tensor of inputTensors) {
      tensor?.dispose?.();
    }
    if (result) {
      for (const tensor of Object.values(result)) {
        tensor?.dispose?.();
      }
    }
  }
}

async function handleClose() {
  if (session) {
    const active = session;
    session = null;
    await active.release();
  }
  return { ok: true };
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
      const res = await handleClose();
      self.postMessage({ id, ...res });
    } else {
      self.postMessage({ id, error: `Unknown worker message type: ${String(type)}` });
    }
  } catch (error) {
    self.postMessage({ id, error: String(error?.message || error) });
  }
};

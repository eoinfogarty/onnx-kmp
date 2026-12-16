#!/usr/bin/env python3
"""Generate deterministic synthetic ONNX opset-13 test fixtures without external dependencies."""

from __future__ import annotations

import hashlib
from pathlib import Path
import struct

ONNX_FLOAT = 1
ONNX_UINT8 = 2
ONNX_INT32 = 6
ONNX_INT64 = 7
ONNX_BOOL = 9
ONNX_IR_VERSION = 7
ONNX_OPSET = 13


def _varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_varint(field_num: int, value: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(value)


def _field_bytes(field_num: int, payload: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(payload)) + payload


def _field_str(field_num: int, value: str) -> bytes:
    return _field_bytes(field_num, value.encode("utf-8"))


def _dim(value: int | str) -> bytes:
    if isinstance(value, str):
        return _field_str(2, value)
    return _field_varint(1, value)


def _tensor_value_info(name: str, shape: list[int | str], elem_type: int = ONNX_FLOAT) -> bytes:
    shape_msg = b"".join(_field_bytes(1, _dim(d)) for d in shape)
    tensor_type_msg = _field_varint(1, elem_type) + _field_bytes(2, shape_msg)
    type_msg = _field_bytes(1, tensor_type_msg)
    return _field_str(1, name) + _field_bytes(2, type_msg)


def _initializer(name: str, dims: list[int], elem_type: int, raw: bytes) -> bytes:
    dims_bytes = b"".join(_field_varint(1, d) for d in dims)
    return (
        dims_bytes
        + _field_varint(2, elem_type)
        + _field_str(8, name)
        + _field_bytes(9, raw)
    )


def _float_initializer(name: str, dims: list[int], values: list[float]) -> bytes:
    expected = 1
    for d in dims:
        expected *= d
    if len(values) != expected:
        raise ValueError(f"Initializer {name}: expected {expected} floats, got {len(values)}")
    return _initializer(name, dims, ONNX_FLOAT, struct.pack(f"<{len(values)}f", *values))


def _typed_initializer(name: str, dims: list[int], elem_type: int, fmt: str, values: list[int]) -> bytes:
    expected = 1
    for d in dims:
        expected *= d
    if len(values) != expected:
        raise ValueError(f"Initializer {name}: expected {expected} values, got {len(values)}")
    return _initializer(name, dims, elem_type, struct.pack(f"<{len(values)}{fmt}", *values))


def _node(op_type: str, inputs: list[str], outputs: list[str], name: str) -> bytes:
    return (
        b"".join(_field_str(1, i) for i in inputs)
        + b"".join(_field_str(2, o) for o in outputs)
        + _field_str(3, name)
        + _field_str(4, op_type)
    )


def _model(
    graph_name: str,
    nodes: list[bytes],
    initializers: list[bytes],
    inputs: list[bytes],
    outputs: list[bytes],
    opset: int = ONNX_OPSET,
) -> bytes:
    graph_msg = (
        b"".join(_field_bytes(1, n) for n in nodes)
        + _field_str(2, graph_name)
        + b"".join(_field_bytes(5, init) for init in initializers)
        + b"".join(_field_bytes(11, inp) for inp in inputs)
        + b"".join(_field_bytes(12, out) for out in outputs)
    )
    opset_msg = _field_str(1, "") + _field_varint(2, opset)
    return (
        _field_varint(1, ONNX_IR_VERSION)
        + _field_str(2, "onnx-kmp-fixtures")
        + _field_bytes(7, graph_msg)
        + _field_bytes(8, opset_msg)
    )


def build_linear_dynamic() -> bytes:
    # input: [-1, 3], W: [3, 2], b: [2] -> output: [-1, 2]
    # W = [[1.0, 0.0], [0.0, 2.0], [-1.0, 0.5]], b = [0.25, -0.5]
    return _model(
        graph_name="linear_dynamic",
        nodes=[
            _node("MatMul", ["input", "W"], ["mm"], "matmul_0"),
            _node("Add", ["mm", "b"], ["output"], "add_0"),
        ],
        initializers=[
            _float_initializer("W", [3, 2], [1.0, 0.0, 0.0, 2.0, -1.0, 0.5]),
            _float_initializer("b", [2], [0.25, -0.5]),
        ],
        inputs=[_tensor_value_info("input", ["batch", 3])],
        outputs=[_tensor_value_info("output", ["batch", 2])],
    )


def build_split_named() -> bytes:
    # images: [1, 4] -> output0 [1, 4] = images * [2,2,2,2]; output1 [1, 2] = MatMul(images, P)
    return _model(
        graph_name="split_named",
        nodes=[
            _node("Mul", ["images", "scale"], ["output0"], "mul_0"),
            _node("MatMul", ["images", "proj"], ["output1"], "matmul_1"),
        ],
        initializers=[
            _float_initializer("scale", [1, 4], [2.0, 2.0, 2.0, 2.0]),
            _float_initializer("proj", [4, 2], [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]),
        ],
        inputs=[_tensor_value_info("images", [1, 4])],
        outputs=[
            _tensor_value_info("output0", [1, 4]),
            _tensor_value_info("output1", [1, 2]),
        ],
    )


def build_add_two() -> bytes:
    # a: [1, 3], b: [1, 3] -> sum: [1, 3]
    return _model(
        graph_name="add_two",
        nodes=[_node("Add", ["a", "b"], ["sum"], "add_ab")],
        initializers=[],
        inputs=[
            _tensor_value_info("a", [1, 3]),
            _tensor_value_info("b", [1, 3]),
        ],
        outputs=[_tensor_value_info("sum", [1, 3])],
    )


def build_multi_dtype() -> bytes:
    # i64 [-1, 2], i32 [-1, 2], u8 [-1, 2], flag [-1, 2]
    return _model(
        graph_name="multi_dtype",
        nodes=[
            _node("Add", ["i64", "c_i64"], ["out_i64"], "add_i64"),
            _node("Add", ["i32", "c_i32"], ["out_i32"], "add_i32"),
            _node("Add", ["u8", "c_u8"], ["out_u8"], "add_u8"),
            _node("Not", ["flag"], ["out_bool"], "not_bool"),
        ],
        initializers=[
            _typed_initializer("c_i64", [1, 2], ONNX_INT64, "q", [1_000_000_000_000, -5]),
            _typed_initializer("c_i32", [1, 2], ONNX_INT32, "i", [10, -3]),
            _typed_initializer("c_u8", [1, 2], ONNX_UINT8, "B", [1, 2]),
        ],
        inputs=[
            _tensor_value_info("i64", ["batch", 2], ONNX_INT64),
            _tensor_value_info("i32", ["batch", 2], ONNX_INT32),
            _tensor_value_info("u8", ["batch", 2], ONNX_UINT8),
            _tensor_value_info("flag", ["batch", 2], ONNX_BOOL),
        ],
        outputs=[
            _tensor_value_info("out_i64", ["batch", 2], ONNX_INT64),
            _tensor_value_info("out_i32", ["batch", 2], ONNX_INT32),
            _tensor_value_info("out_u8", ["batch", 2], ONNX_UINT8),
            _tensor_value_info("out_bool", ["batch", 2], ONNX_BOOL),
        ],
        opset=14,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "onnx-kmp/src/commonTest/resources/ie/redstar/onnx/fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "linear_dynamic.onnx": build_linear_dynamic(),
        "split_named.onnx": build_split_named(),
        "add_two.onnx": build_add_two(),
        "multi_dtype.onnx": build_multi_dtype(),
    }
    for filename, data in specs.items():
        target = out_dir / filename
        target.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        print(f"{filename}: {len(data)} bytes sha256={digest}")


if __name__ == "__main__":
    main()

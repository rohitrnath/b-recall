"""Parameter counts and MACs from the model graphs (computed, not quoted)."""
from __future__ import annotations

import numpy as np


def onnx_complexity(path, input_shapes: dict | None = None) -> dict:
    import onnx
    from onnx import numpy_helper, shape_inference

    m = onnx.load(str(path))
    params = int(sum(int(np.prod(i.dims)) for i in m.graph.initializer))
    res = {"parameters": params, "param_method": "sum of ONNX initializer element counts", "macs": None,
           "mac_method": "not computed"}
    try:
        if input_shapes:
            for inp in m.graph.input:
                if inp.name in input_shapes:
                    dims = inp.type.tensor_type.shape.dim
                    for d, v in zip(dims, input_shapes[inp.name]):
                        d.ClearField("dim_param"); d.dim_value = int(v)
        mi = shape_inference.infer_shapes(m)
        shapes = {}
        for vi in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output):
            dims = [d.dim_value if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim]
            shapes[vi.name] = dims
        inits = {i.name: list(i.dims) for i in m.graph.initializer}
        shapes.update(inits)
        macs = 0
        unknown = 0
        for n in mi.graph.node:
            if n.op_type in ("Conv", "ConvTranspose"):
                w = inits.get(n.input[1])
                out = shapes.get(n.output[0])
                inp = shapes.get(n.input[0])
                if not w or not out or None in out or (n.op_type == "ConvTranspose" and (not inp or None in inp)):
                    unknown += 1; continue
                g = next((a.i for a in n.attribute if a.name == "group"), 1)
                if n.op_type == "Conv":
                    macs += int(np.prod(out)) * int(np.prod(w[1:]))
                else:
                    macs += int(np.prod(inp)) * int(w[1]) * int(np.prod(w[2:]))
            elif n.op_type in ("MatMul", "Gemm"):
                a, b = shapes.get(n.input[0]), shapes.get(n.input[1])
                out = shapes.get(n.output[0])
                if not a or not b or not out or None in a or None in out:
                    unknown += 1; continue
                k = a[-1] if not (n.op_type == "Gemm" and any(x.name == "transA" and x.i for x in n.attribute)) else a[0]
                macs += int(np.prod(out)) * int(k)
        if unknown and macs == 0:
            raise ValueError(f"{unknown} conv/matmul nodes with dynamic shapes")
        res.update(macs=macs, mac_method=f"Conv/ConvTranspose/MatMul/Gemm MACs via ONNX shape inference at {input_shapes}",
                   unresolved_nodes=unknown)
    except Exception as e:
        res["mac_method"] = f"not measurable: {e.__class__.__name__}: {str(e)[:120]}"
    return res


def tflite_complexity(path) -> dict:
    """Params from constant buffers; MACs by propagating static shapes through the graph
    (the flatbuffer stores intermediate dims as 1 because the batch dim is dynamic)."""
    import math

    import tflite

    buf = open(path, "rb").read()
    m = tflite.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)
    opnames = {v: k for k, v in tflite.BuiltinOperator.__dict__.items() if not k.startswith("_")}
    params = 0
    const = set()
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        b = m.Buffers(t.Buffer())
        if b is not None and b.DataLength() > 0:
            const.add(i)
            params += int(np.prod(t.ShapeAsNumpy())) if t.ShapeLength() else 1
    shape = {sg.Inputs(0): [1] + list(sg.Tensors(sg.Inputs(0)).ShapeSignatureAsNumpy()[1:])}
    for i in const:
        shape[i] = list(sg.Tensors(i).ShapeAsNumpy())
    macs = 0
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        code = m.OperatorCodes(op.OpcodeIndex())
        name = opnames.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), "?")
        ins = [shape.get(op.Inputs(j)) for j in range(op.InputsLength()) if op.Inputs(j) >= 0]
        x = ins[0]
        if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            opt = (tflite.Conv2DOptions if name == "CONV_2D" else tflite.DepthwiseConv2DOptions)()
            bo = op.BuiltinOptions(); opt.Init(bo.Bytes, bo.Pos)
            sh, sw = opt.StrideH(), opt.StrideW()
            w = ins[1]
            kh, kw = (w[1], w[2])
            if opt.Padding() == tflite.Padding.SAME:
                H, W = math.ceil(x[1] / sh), math.ceil(x[2] / sw)
            else:
                H, W = (x[1] - kh) // sh + 1, (x[2] - kw) // sw + 1
            C = w[0] if name == "CONV_2D" else w[3]
            out = [1, H, W, C]
            macs += int(H * W * C * (kh * kw * (w[3] if name == "CONV_2D" else 1)))
        elif name == "FULLY_CONNECTED":
            w = ins[1]
            out = [1, w[0]]
            macs += int(w[0] * w[1])
        elif name in ("MEAN", "AVERAGE_POOL_2D"):
            out = [1, 1, 1, x[-1]]
        elif name == "RESHAPE":
            out = [1, int(np.prod(x[1:]))]
        else:   # element-wise (ADD/MUL/SUB/HARD_SWISH...): broadcast
            nd = max(len(a) for a in ins if a is not None)
            pads = [[1] * (nd - len(a)) + list(a) for a in ins if a is not None]
            out = [max(d) for d in zip(*pads)]
        shape[op.Outputs(0)] = out
    return {"parameters": params, "param_method": "sum of element counts of TFLite tensors backed by constant buffers",
            "macs": macs, "mac_method": "CONV_2D/DEPTHWISE_CONV_2D/FULLY_CONNECTED MACs, static shape propagation at 1x224x224x3"}

"""Optional batched MLX execution of the frozen OpenCV YOLOX detector on Apple Silicon."""
import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

SOURCE = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"


class Detector:
    def __init__(self, path):
        import onnx
        # Layout changes below are specific to this exact graph and its constants.
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SOURCE:
            raise ValueError("Unknown camera detector")
        g = onnx.load(path).graph
        self.steps = []
        self.weights = {}
        for q in g.initializer:
            a = onnx.numpy_helper.to_array(q)
            if a.ndim == 4:
                a = a.transpose(0, 2, 3, 1).copy()
            self.weights[q.name] = mx.array(a) if a.dtype == np.float32 else int(a[0])
        for n in g.node:
            props = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            self.steps.append((n.op_type, n.input, n.output[0], props))
        mx.eval([x for x in self.weights.values() if isinstance(x, mx.array)])
        self.predict = mx.compile(self.forward)

    def forward(self, images):
        m = dict(self.weights, images=images)
        for op, keys, dest, p in self.steps:
            x = m[keys[0]]
            if op == "Slice":
                start = m[keys[1]]
                y = x[:, start::2, :, :] if m[keys[3]] == 2 else x[:, :, start::2, :]
            elif op == "Conv":
                y = mx.conv2d(x, m[keys[1]], stride=p["strides"][0], padding=p["pads"][0]) + m[keys[2]]
            elif op == "Sigmoid":
                y = mx.sigmoid(x)
            elif op == "Mul":
                y = x*m[keys[1]]
            elif op == "Add":
                y = x+m[keys[1]]
            elif op == "MaxPool":
                from mlx.nn import MaxPool2d
                k = p["kernel_shape"][0]
                y = MaxPool2d(k, stride=1, padding=k//2)(x)
            elif op == "Resize":
                y = mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)
            elif op == "Concat":
                y = mx.concatenate([m[k] for k in keys], axis=-1 if p["axis"] == 1 else 1)
            elif op == "Reshape":
                y = x.reshape(x.shape[0], -1, 85)
            elif op == "Transpose":
                y = x  # Already in batch, cell, class layout.
            else:
                raise ValueError(op)
            m[dest] = y
        return m["output"]

    def __call__(self, boards):
        batch = boards[:, :, :, ::-1].copy()
        return np.array(self.predict(mx.array(batch).astype(mx.float32)))

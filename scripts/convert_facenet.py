"""Convert the Keras FaceNet model (facenet_keras.h5) to ONNX, once.

Runs in a separate, throw-away environment because the .h5 file needs TensorFlow:

    py -3.10 -m venv .venv-convert
    .venv-convert\\Scripts\\python -m pip install -r scripts/requirements-convert.txt
    .venv-convert\\Scripts\\python scripts/convert_facenet.py path\\to\\facenet_keras.h5

The model comes from https://github.com/nyoki-mtl/keras-facenet (Hiroki Taniai),
itself converted from https://github.com/davidsandberg/facenet (David Sandberg).

After converting, the script feeds the same inputs to Keras and ONNX Runtime and
checks that the embeddings match.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

INPUT_SHAPE = (160, 160, 3)


def scale_sum(inputs, scale):
    """Residual scaling used by Inception-ResNet blocks.

    The original .h5 stores this as a pickled Python 3.6 lambda
    (`lambda inputs, scale: inputs[0] + inputs[1] * scale`), which newer Python
    versions cannot unmarshal ("bad marshal data"). We swap it for this named
    function and rebuild the model from its JSON config instead.
    """
    return inputs[0] + inputs[1] * scale


def load_facenet(h5_path: Path):
    import json

    import h5py
    import tensorflow as tf

    with h5py.File(h5_path, "r") as f:
        config = json.loads(f.attrs["model_config"])
    for layer in config["config"]["layers"]:
        if layer["class_name"] == "Lambda":
            layer["config"]["function"] = "scale_sum"
            layer["config"]["function_type"] = "function"
    model = tf.keras.models.model_from_json(
        json.dumps(config), custom_objects={"scale_sum": scale_sum}
    )
    model.load_weights(str(h5_path))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("h5", type=Path, help="path to facenet_keras.h5")
    parser.add_argument("--out", type=Path, default=Path("models/facenet.onnx"))
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    print(f"Loading {args.h5} ...")
    model = load_facenet(args.h5)
    print(f"Loaded: inputs={model.inputs[0].shape}, outputs={model.outputs[0].shape}")

    spec = (tf.TensorSpec((None, *INPUT_SHAPE), tf.float32, name="input"),)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tf2onnx.convert.from_keras(model, input_signature=spec, opset=args.opset,
                               output_path=str(args.out))
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    # Verify: same input -> same embedding.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, *INPUT_SHAPE)).astype(np.float32)
    keras_out = model.predict(x, verbose=0)
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    diff = np.abs(keras_out - onnx_out).max()
    print(f"Embedding size: {onnx_out.shape[1]}, max |keras - onnx| = {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("Mismatch between Keras and ONNX outputs!")
    print("OK: ONNX model matches Keras model.")


if __name__ == "__main__":
    main()

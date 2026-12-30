# Axiom ONNX Runtime

This service runs Axiom inference with ONNX Runtime for Node.js. Python and PyTorch remain in the training/export workflow only.

Place the exported `axiom.onnx` file beside `server.js`, or set `AXIOM_MODEL_PATH` to its location.

Environment variables:
- `PORT`: HTTP port (default 7860)
- `AXIOM_MODEL_PATH`: ONNX model path (default `./axiom.onnx`)
- `AXIOM_CONTEXT_LENGTH`: model context length (default 128)
- `AXIOM_ALLOWED_ORIGIN`: permitted website origin

The training corpus and PyTorch checkpoint are not required by this runtime.

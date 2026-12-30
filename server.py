"""Hosted API connecting the Axiom website to the Python model."""
from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from inference.generate import AxiomGenerator

ROOT = Path(__file__).resolve().parent
PAGES_ORIGIN = "https://mrrandomguy-websim.github.io"
ALLOWED_ORIGIN = os.environ.get("AXIOM_ALLOWED_ORIGIN", PAGES_ORIGIN).rstrip("/")

app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")
generator = None


@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin", "").rstrip("/")
    if origin == ALLOWED_ORIGIN:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Vary"] = "Origin"
    return response


@app.get("/")
def home():
    return send_from_directory(ROOT / "web", "index.html")


@app.get("/api/status")
def status():
    checkpoint = ROOT / "checkpoints" / "axiom.pt"
    return jsonify({"ready": checkpoint.is_file(), "loaded": generator is not None})


@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    global generator
    if request.method == "OPTIONS":
        return ("", 204)

    payload = request.get_json(silent=True) or {}
    prompt = str(payload.get("message", "")).strip()
    if not prompt:
        return jsonify({"error": "Type a message first."}), 400
    if generator is None:
        try:
            generator = AxiomGenerator()
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
    try:
        answer = generator.generate(prompt)
        return jsonify({"reply": answer})
    except Exception as exc:
        app.logger.exception("Generation failed")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"Axiom API listening on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)

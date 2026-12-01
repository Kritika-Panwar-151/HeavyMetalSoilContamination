"""
HTTP Server & REST API for the Stage 16 Heavy Metal Soil Contamination Research Dashboard.

Serves the modular single-page research interface and connects all 8 modules
to the project's actual datasets, Stage 2–15 experiment outputs, leakage-safe
development CV runner, and frozen Stage 14 prediction models.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.dashboard.data_loader import (
    FIGURES_ROOT,
    get_dataset_overview_payload,
    get_eda_payload,
    get_ensemble_lab_payload,
    get_explainability_payload,
    get_final_evaluation_payload,
    get_integrity_status,
    get_model_comparison_payload,
    get_oof_scatter_points,
)
from src.dashboard.lab_runner import get_lab_options, load_lab_history, run_dev_experiment
from src.dashboard.predictor import get_prediction_schema_and_presets, predict_and_explain


STATIC_DIR = Path(__file__).resolve().parent / "static"
LAB_LOCK = threading.Lock()


class DashboardHandler(BaseHTTPRequestHandler):
    """REST API + static asset handler for the research dashboard."""

    server_version = "HeavyMetalResearchDashboard/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Concise request logging
        print(f"[Dashboard] {self.address_string()} - {format % args}", flush=True)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif path.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif path.suffix == ".html":
            mime = "text/html; charset=utf-8"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length <= 0 or length > 2_000_000:
            raise ValueError("Request body empty or exceeds size limit.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
                return

            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                target = (STATIC_DIR / rel).resolve()
                if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
                    self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
                return

            if path.startswith("/figures/"):
                rel = path[len("/figures/"):]
                target = (FIGURES_ROOT / rel).resolve()
                if FIGURES_ROOT.resolve() not in target.parents:
                    self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
                return

            if path == "/api/health":
                self._send_json({"status": "ok", "integrity": get_integrity_status()})
                return
            if path == "/api/overview":
                self._send_json(get_dataset_overview_payload())
                return
            if path == "/api/eda":
                self._send_json(get_eda_payload())
                return
            if path == "/api/experiments":
                self._send_json(get_model_comparison_payload())
                return
            if path == "/api/oof_scatter":
                source = qs.get("source", ["stage13_ensembles"])[0]
                model_key = qs.get("model_key", ["Ens_SimpleAvg_TreeLinearPair_FE1b"])[0]
                symbol = qs.get("symbol", ["Pb"])[0]
                self._send_json(get_oof_scatter_points(source, model_key, symbol))
                return
            if path == "/api/lab/options":
                self._send_json(get_lab_options())
                return
            if path == "/api/lab/history":
                self._send_json({"runs": load_lab_history()})
                return
            if path == "/api/ensembles":
                self._send_json(get_ensemble_lab_payload())
                return
            if path == "/api/explainability":
                self._send_json(get_explainability_payload())
                return
            if path == "/api/predict/schema":
                self._send_json(get_prediction_schema_and_presets())
                return
            if path == "/api/final_evaluation":
                self._send_json(get_final_evaluation_payload())
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self._send_json({"error": f"Internal server error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
            if path == "/api/lab/run":
                with LAB_LOCK:
                    result = run_dev_experiment(body)
                self._send_json(result)
                return

            if path == "/api/predict":
                result = predict_and_explain(body)
                self._send_json(result)
                return

            self._send_json({"error": f"Unknown POST endpoint: {path}"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self._send_json({"error": f"Internal server error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host: str = "127.0.0.1", port: int = 8501) -> ThreadingHTTPServer:
    """Create configured dashboard server instance."""
    return ThreadingHTTPServer((host, port), DashboardHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Stage 16 Heavy Metal Research Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8501, help="Bind port (default: 8501)")
    args = parser.parse_args()

    integrity = get_integrity_status()
    assert integrity["all_verified"], f"Integrity verification failed: {integrity}"
    server = create_server(host=args.host, port=args.port)
    print(f"Heavy Metal Soil Contamination Research Dashboard listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

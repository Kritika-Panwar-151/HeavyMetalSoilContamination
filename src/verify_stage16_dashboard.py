"""
Automated End-to-End Verification Suite for Stage 16 Research Dashboard.

Exercises every HTTP route and backend module across all 8 dashboard modules
(static assets, path-traversal protection, Dataset Overview, EDA, Experiment Lab
5-fold CV execution + persistence, Model Comparison + OOF scatter, Ensemble Lab,
Explainability, Final Prediction + live exact SHAP + strict validation, and
Final Model Evaluation), and verifies SHA-256 immutability of datasets and
frozen models.
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

from src.dashboard.data_loader import (
    CLEAN_PATH,
    MODEL_DIR,
    RAW_PATH,
    TEST_HOLDOUT_PATH,
    TRAIN_DEV_PATH,
    sha256_file,
)
from src.dashboard.lab_runner import LAB_LOG_PATH
from src.dashboard.server import DashboardHandler, create_server


def _snapshot_hashes() -> dict[str, str]:
    snaps = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH),
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH),
    }
    for p in sorted(MODEL_DIR.glob("*.joblib")):
        snaps[p.name] = sha256_file(p)
    return snaps


class _InProcessClient:
    """Invokes DashboardHandler.do_GET / do_POST directly without opening OS sockets."""

    def _call(self, method: str, path: str, body_bytes: bytes = b"") -> tuple[int, bytes, str]:
        out_buf = io.BytesIO()
        status_holder = {"code": 500}
        headers_holder: dict[str, str] = {}

        class _FakeHandler(DashboardHandler):
            def __init__(self):
                self.path = path
                self.rfile = io.BytesIO(body_bytes)
                self.wfile = out_buf
                self.headers = {"Content-Length": str(len(body_bytes))}
                self.request_version = "HTTP/1.1"
                self.client_address = ("127.0.0.1", 0)
                self.server = SimpleNamespace()

            def send_response(self, code, message=None):  # noqa: ARG002
                status_holder["code"] = int(code)

            def send_header(self, keyword, value):
                headers_holder[keyword.lower()] = str(value)

            def end_headers(self):
                pass

        h = _FakeHandler()
        if method == "GET":
            h.do_GET()
        else:
            h.do_POST()
        return status_holder["code"], out_buf.getvalue(), headers_holder.get("content-type", "")

    def get(self, path: str) -> tuple[int, bytes, str]:
        return self._call("GET", path)

    def post_json(self, path: str, body: dict) -> tuple[int, dict]:
        raw = json.dumps(body).encode("utf-8")
        st, resp_raw, _ = self._call("POST", path, raw)
        return st, json.loads(resp_raw.decode("utf-8"))


class _LiveHttpClient:
    def __init__(self, base_url: str):
        self.base_url = base_url

    def get(self, path: str) -> tuple[int, bytes, str]:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=30) as resp:
                return resp.status, resp.read(), resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as err:
            return err.code, err.read(), err.headers.get("Content-Type", "")

    def post_json(self, path: str, body: dict) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))


def run_suite(client) -> dict[str, object]:
    results: dict[str, object] = {}

    # 1. Static HTML / CSS / JS & path-traversal guard
    for route, expected_mime in [
        ("/", "text/html"),
        ("/static/styles.css", "text/css"),
        ("/static/charts.js", "application/javascript"),
        ("/static/app.js", "application/javascript"),
    ]:
        st, raw, ctype = client.get(route)
        assert st == 200 and expected_mime in ctype and len(raw) > 100, f"Static route failed: {route}"
    st_trav, _, _ = client.get("/figures/../../DataSet.csv")
    assert st_trav == 403, f"Expected 403 on path traversal, got {st_trav}"
    results["static_and_security"] = "PASS"

    # 2. Module 1: Dataset Overview
    st, raw, _ = client.get("/api/overview")
    ov = json.loads(raw)
    assert st == 200
    assert ov["dimensions"]["cleaned_rows"] == 448
    assert ov["dimensions"]["train_dev_rows"] == 313
    assert ov["dimensions"]["test_holdout_rows"] == 135
    assert ov["integrity"]["all_verified"] is True
    assert len(ov["target_summaries"]) == 7
    results["module1_overview"] = "PASS"

    # 3. Module 2: Exploratory Data Analysis + Figure checks
    st, raw, _ = client.get("/api/eda")
    eda = json.loads(raw)
    assert st == 200 and len(eda["records"]) == 448 and len(eda["outlier_summary"]) == 13
    for fig in eda["figures"]:
        fst, fraw, _ = client.get(fig["url"])
        assert fst == 200 and len(fraw) > 1000, f"Missing EDA figure: {fig['url']}"
    results["module2_eda"] = "PASS"

    # 4. Module 3: Experiment Laboratory (options, valid CV run, invalid param rejection)
    st, raw, _ = client.get("/api/lab/options")
    opts = json.loads(raw)
    assert st == 200 and "ExtraTrees" in opts["models"]

    st, lab_res = client.post_json("/api/lab/run", {
        "target": "Ni",
        "model": "Ridge",
        "fe_config": "FE1b_Prune_Coords_And_LandUse",
        "target_transform": "log1p",
        "hyperparameters": {"alpha": 10.0},
    })
    assert st == 200, f"Lab run failed: {lab_res}"
    assert lab_res["data_partition"] == "train_dev_only"
    assert lab_res["test_holdout_accessed"] is False
    assert lab_res["summary"]["n_samples"] == 313
    assert abs(lab_res["summary"]["cv_r2_mean"] - 0.4988) < 1e-4, f"Unexpected CV R2: {lab_res['summary']['cv_r2_mean']}"

    st_bad, bad_res = client.post_json("/api/lab/run", {
        "target": "Pb",
        "model": "Ridge",
        "hyperparameters": {"alpha": -5.0},
    })
    assert st_bad == 400 and "error" in bad_res

    st, raw, _ = client.get("/api/lab/history")
    hist = json.loads(raw)
    assert st == 200 and any(r["run_id"] == lab_res["run_id"] for r in hist["runs"])
    results["module3_experiment_lab"] = f"PASS (Ni Ridge_Log1p CV R2={lab_res['summary']['cv_r2_mean']})"

    # 5. Module 4: Model Comparison & OOF Scatter
    st, raw, _ = client.get("/api/experiments")
    cmp_d = json.loads(raw)
    assert st == 200 and cmp_d["classification_as_primary_ml_target"] is False and len(cmp_d["rows"]) > 1500
    st, raw, _ = client.get("/api/oof_scatter?source=stage13_ensembles&model_key=Ens_SimpleAvg_TreeLinearPair_FE1b&symbol=Pb")
    oof_d = json.loads(raw)
    assert st == 200 and oof_d["n"] == 313
    results["module4_model_comparison"] = f"PASS ({len(cmp_d['rows'])} experiment rows)"

    # 6. Module 5: Ensemble Laboratory
    st, raw, _ = client.get("/api/ensembles")
    ens_d = json.loads(raw)
    assert st == 200 and ens_d["aggregate_6metal"][0]["ensemble_name"] == "Ens_SimpleAvg_TreeLinearPair_FE1b"
    for fig in ens_d["figures"]:
        fst, fraw, _ = client.get(fig["url"])
        assert fst == 200 and len(fraw) > 1000
    results["module5_ensemble_lab"] = "PASS"

    # 7. Module 6: Explainability
    st, raw, _ = client.get("/api/explainability")
    xai_d = json.loads(raw)
    assert st == 200 and len(xai_d["dev_sample_shap"]) > 2000 and len(xai_d["test_sample_shap"]) > 900
    for fig in xai_d["figures"]:
        fst, fraw, _ = client.get(fig["url"])
        assert fst == 200 and len(fraw) > 1000
    results["module6_explainability"] = "PASS"

    # 8. Module 7: Final Prediction & Live SHAP (valid, auto-normalize, invalid region, invalid closure)
    st, raw, _ = client.get("/api/predict/schema")
    pschema = json.loads(raw)
    assert st == 200 and len(pschema["presets"]) == 5

    st, pred_ok = client.post_json("/api/predict", {
        "region_cluster": "Salem_Dharmapuri",
        "land_use": "Agricultural",
        "soil_ph": 7.1,
        "soil_ec_dSm": 0.65,
        "soc_pct": 1.15,
        "clay_pct": 25.0,
        "silt_pct": 20.0,
        "sand_pct": 55.0,
    })
    assert st == 200
    assert pred_ok["measurement_status"] == "MODEL_PREDICTION_ONLY_NOT_LAB_MEASUREMENT"
    assert len(pred_ok["predictions"]) == 7
    for p in pred_ok["predictions"]:
        assert p["is_laboratory_measurement"] is False
        assert p["shap_efficiency_error"] < 1e-10
        if p["symbol"] == "As":
            assert p["predictability_flag"] == "NON_PREDICTABLE_NEAR_BASELINE"

    st_norm, pred_norm = client.post_json("/api/predict", {
        "region_cluster": "Chennai_Ennore",
        "soil_ph": 7.0,
        "soil_ec_dSm": 0.5,
        "soc_pct": 0.5,
        "clay_pct": 30.0,
        "silt_pct": 30.0,
        "sand_pct": 30.0,
        "auto_normalize_texture": True,
    })
    assert st_norm == 200 and abs(pred_norm["validated_input"]["clay_pct"] - 33.3333) < 0.01

    st_bad_tex, _ = client.post_json("/api/predict", {
        "region_cluster": "Chennai_Ennore",
        "soil_ph": 7.0,
        "soil_ec_dSm": 0.5,
        "soc_pct": 0.5,
        "clay_pct": 30.0,
        "silt_pct": 30.0,
        "sand_pct": 30.0,
        "auto_normalize_texture": False,
    })
    assert st_bad_tex == 400

    st_bad_reg, _ = client.post_json("/api/predict", {
        "region_cluster": "Madurai_Unknown",
        "soil_ph": 7.0,
        "soil_ec_dSm": 0.5,
        "soc_pct": 0.5,
        "clay_pct": 30.0,
        "silt_pct": 20.0,
        "sand_pct": 50.0,
    })
    assert st_bad_reg == 400
    results["module7_final_prediction"] = "PASS (valid + auto-norm + strict validation + live exact SHAP)"

    # 9. Module 8: Final Model Evaluation
    st, raw, _ = client.get("/api/final_evaluation")
    fe_d = json.loads(raw)
    assert st == 200 and fe_d["config"]["retuned_on_test"] is False
    assert len(fe_d["primary_cv_vs_test"]) == 7
    for fig in fe_d["figures"]:
        fst, fraw, _ = client.get(fig["url"])
        assert fst == 200 and len(fraw) > 1000
    results["module8_final_evaluation"] = "PASS"

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-http", action="store_true", help="Bind live localhost TCP socket instead of in-process handler.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    before_hashes = _snapshot_hashes()
    had_lab_log = LAB_LOG_PATH.exists()
    lab_backup = LAB_LOG_PATH.read_text(encoding="utf-8") if had_lab_log else None

    try:
        if args.live_http:
            server = create_server(host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                results = run_suite(_LiveHttpClient(f"http://127.0.0.1:{port}"))
            finally:
                server.shutdown()
                server.server_close()
        else:
            results = run_suite(_InProcessClient())
    finally:
        if not had_lab_log and LAB_LOG_PATH.exists():
            LAB_LOG_PATH.unlink()
        elif had_lab_log and lab_backup is not None:
            LAB_LOG_PATH.write_text(lab_backup, encoding="utf-8")

    after_hashes = _snapshot_hashes()
    assert before_hashes == after_hashes, "CRITICAL: Upstream datasets or frozen models modified!"
    results["sha256_immutability"] = "PASS"
    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    print("=== STAGE 16 DASHBOARD VERIFICATION RESULTS ===")
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

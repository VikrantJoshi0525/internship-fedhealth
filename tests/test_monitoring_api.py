import csv
import json
import shutil
import unittest
from pathlib import Path

import yaml

import monitoring_server
from utils.runtime import create_run_context, load_config, update_run_manifest


class MonitoringApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_endpoints_use_run_manifests(self):
        tmp_path = Path("tests") / "_tmp_monitoring"
        if tmp_path.exists():
            shutil.rmtree(tmp_path)
        tmp_path.mkdir(parents=True, exist_ok=True)
        try:
            config_path = tmp_path / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "deployment": {"default_profile": "single_machine"},
                        "paths": {
                            "runs_dir": str(tmp_path / "runs"),
                            "latest_run_pointer": str(tmp_path / "runs" / "latest_run.json"),
                            "latest_manifest_path": str(tmp_path / "runs" / "latest_manifest.json"),
                            "legacy_checkpoints_dir": str(tmp_path / "legacy_checkpoints"),
                            "legacy_logs_dir": str(tmp_path / "legacy_logs"),
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            monitoring_server.CFG = cfg

            context = create_run_context(cfg, run_id="test_run_001")
            update_run_manifest(context, status="completed")

            with Path(context.metrics_path).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["timestamp", "round", "accuracy", "macro_f1", "loss"])
                writer.writeheader()
                writer.writerow(
                    {
                        "timestamp": "2026-03-31T00:00:00Z",
                        "round": 1,
                        "accuracy": 0.91,
                        "macro_f1": 0.77,
                        "loss": 0.45,
                    }
                )

            Path(context.alerts_path).write_text(
                json.dumps(
                    {
                        "timestamp": "2026-03-31T00:01:00Z",
                        "patient_id": "p1",
                        "class_name": "V",
                        "severity": "critical",
                        "message": "test alert",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            sessions = await monitoring_server.get_sessions()
            summary = await monitoring_server.get_summary(session_id="test_run_001")
            rounds = await monitoring_server.get_rounds(session_id="test_run_001")
            alerts = await monitoring_server.get_alerts(session_id="test_run_001")

            self.assertEqual(sessions["count"], 1)
            self.assertTrue(summary["has_data"])
            self.assertEqual(summary["best_round"], 1)
            self.assertEqual(rounds["count"], 1)
            self.assertEqual(alerts["count"], 1)
        finally:
            if tmp_path.exists():
                shutil.rmtree(tmp_path)


if __name__ == "__main__":
    unittest.main()

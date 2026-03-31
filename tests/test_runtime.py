import json
import shutil
import unittest
from pathlib import Path

import yaml

from utils.runtime import create_run_context, load_config, resolve_run_context


class RuntimeTests(unittest.TestCase):
    def test_create_and_resolve_run_context(self):
        tmp_path = Path("tests") / "_tmp_runtime"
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
                        },
                    }
                ),
                encoding="utf-8",
            )

            cfg = load_config(config_path)
            context = create_run_context(cfg)
            resolved = resolve_run_context(cfg)

            self.assertEqual(context.run_id, resolved.run_id)
            self.assertTrue(Path(context.manifest_path).exists())
            latest_pointer = Path(cfg["paths"]["latest_run_pointer"])
            self.assertTrue(latest_pointer.exists())
            pointer_payload = json.loads(latest_pointer.read_text(encoding="utf-8"))
            self.assertEqual(pointer_payload["run_id"], context.run_id)
        finally:
            if tmp_path.exists():
                shutil.rmtree(tmp_path)


if __name__ == "__main__":
    unittest.main()

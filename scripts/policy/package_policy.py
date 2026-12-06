"""Package a trained ACT checkpoint as a secondlook policy export (runs/policy/<name>, gitignored).

  ~/physical-ai-studio/application/backend/.venv/bin/python scripts/policy/package_policy.py <ckpt> <name> [--device NPU]

Layout (what secondlook.arm.export.validate expects):
  runs/policy/<name>/runtime.yaml               Studio environment "look" runtime config, action source = PolicySource
  runs/policy/<name>/exports/openvino/act.xml   + act.bin + manifest.json (physicalai export)
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

PROJECT = "ea66ef74-7ef1-470b-a599-94526dfcf9ce"
ENV = "ebbd700e-7c8d-423d-bb05-ec2c6d345575"
STUDIO_BIN = Path("~/physical-ai-studio/application/backend/.venv/bin/physicalai").expanduser()

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ckpt, name = Path(args[0]), args[1]
device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "NPU"
root = Path("runs/policy") / name
out = root / "exports" / "openvino"
out.mkdir(parents=True, exist_ok=True)

subprocess.run([str(STUDIO_BIN), "export", "--policy", "physicalai.policies.ACT", "--ckpt_path", str(ckpt),
                "--backend", "openvino", "--output_dir", str(out)], check=True)

url = f"http://127.0.0.1:7860/api/projects/{PROJECT}/environments/{ENV}/runtime-config"
doc = yaml.safe_load(urllib.request.urlopen(url, timeout=10).read())
doc["init_args"]["action_source"] = {
    "class_path": "physicalai.runtime.PolicySource",
    "init_args": {"model": {"class_path": "physicalai.inference.InferenceModel",
                            "init_args": {"export_dir": "exports/openvino", "backend": "openvino",
                                          "device": device}}},
}
(root / "runtime.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
(root / "SOURCE.txt").write_text(f"checkpoint: {ckpt.resolve()}\ndataset: sort-bowls (Studio)\n")
print(f"packaged {root}")

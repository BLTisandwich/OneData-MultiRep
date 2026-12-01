"""Write a Standard Track config (standard_track/configs/run_<name>.yaml) for a local data root.

Same recipe as standard_track/configs/teammate_qwen25_05b.yaml (the 0.5B run reported in the slides); only the paths, the
backbone, the experiment name and the micro batches change. Global batches stay at QA 128 / EE 256, so a larger micro batch
only reduces gradient-accumulation steps, not the optimisation.

  python scripts/make_standard_config.py --data-root /path/to/omnibench_data [--model qwen25_05b] [--micro-qa 32 --micro-ee 64]
  python scripts/make_standard_config.py --data-root ... --smoke      # a 10-step config that checks every code path

Micro batches: 32 / 64 fit an A100 40 GB with the 0.5B model (used for the reported run). For a 24 GB card use 8 / 16;
the default of the package (2 / 4) runs on ~12 GB.
"""
import argparse, copy
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parents[1]
CONF = REPO / "standard_track" / "configs"
ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True, help="folder that holds raw/, aligned/, assets/ ... (created by the scripts)")
ap.add_argument("--model", default="qwen25_05b", help="backbone key in the config (qwen25_05b, llama32_1b, qwen35_2b, ...)")
ap.add_argument("--micro-qa", type=int, default=32); ap.add_argument("--micro-ee", type=int, default=64)
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
root = Path(a.data_root).resolve()

c = yaml.safe_load((CONF / "teammate_qwen25_05b.yaml").read_text())
c["experiment"] = f"standard_{a.model}"
c["paths"].update(aligned=f"{root}/aligned", cache=f"{root}/pkg_cache", static_cache=f"{root}/pkg_static",
                  qa=f"{root}/pkg_qa", models=f"{root}/assets/models", vision=f"{root}/assets/encoders/resnet18.pt",
                  speech=f"{root}/assets/encoders/whisper-tiny", outputs=f"{root}/results/standard_track")
c["raw_roots"] = {"Lee": f"{root}/raw/Lee", "Lazizbek": f"{root}/raw/Lazizbek"}
c["aligned_roots"] = [f"{root}/aligned"]
c["runtime"]["threads"] = a.threads
assert a.model in c["models"], f"unknown model {a.model}; choose one of {list(c['models'])}"
c["model"] = a.model
# QA regenerated from the raw shards has 4,449 primary items vs 4,469 in the frozen snapshot (-20, 0.45 %): keep the exact
# episode-membership checks, skip only the exact-count assertion (documented with the 0.5B results)
c["data"]["strict_snapshot"] = False
c["training"].update(qa_micro_batch=a.micro_qa, ee_micro_batch=a.micro_ee, validation_batch=a.micro_qa)
c["evaluation"]["batch_size"] = a.micro_qa

if a.smoke:
    c = copy.deepcopy(c)
    c["experiment"] += "_smoke"; c["paths"]["outputs"] = f"{root}/results/standard_track_smoke"
    c["training"].update(validation_every=5, global_qa_batch=4, global_ee_batch=8)
    for k in ("qa", "action"): c["training"][k].update(max_steps=10, minimum_steps=5, patience=1)
    c["training"]["joint_action"].update(joint_max_steps=10, joint_minimum_steps=5, joint_patience=1)
    c["evaluation"]["modality_ablations"] = False

out = CONF / f"run_{a.model}{'_smoke' if a.smoke else ''}.yaml"
out.write_text(yaml.safe_dump(c, sort_keys=False))
print(out)

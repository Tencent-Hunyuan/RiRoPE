"""Copy a NoPE-indexer control checkpoint and change its inference encoding."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_utils import prepare_inference_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    cfg = json.loads((args.source/"config.json").read_text())
    if cfg.get("model_type")!="olmo3_msa_loggate" or cfg.get("msa_index_rope") is not False:
        raise ValueError("This control requires a trained NoPE indexer")
    if cfg.get("msa_rope_mode") not in ("vanilla_rope","yarn"):
        raise ValueError("Expected the RoPE/YaRN control checkpoint")
    if args.output.exists():raise FileExistsError(args.output)
    shutil.copytree(args.source,args.output,symlinks=False)
    before = prepare_inference_config(json.loads(json.dumps(cfg)))
    prepare_inference_config(cfg)
    cfg["msa_rope_mode"] = "rirope"
    if cfg.get("rope_parameters") and "full_attention" in cfg["rope_parameters"]:
        cfg["rope_parameters"]["full_attention"] = {"rope_type":"default","rope_theta":500000.0}
    (args.output/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    generation_path = args.output / "generation_config.json"
    generation = json.loads(generation_path.read_text()) if generation_path.exists() else {}
    generation["use_cache"] = True
    generation_path.write_text(json.dumps(generation, indent=2) + "\n")
    (args.output/"inference_switch.json").write_text(json.dumps({"source_config":before,"target_config":cfg,"weights_updated":False},indent=2)+"\n")


if __name__=="__main__":main()

"""Average corresponding LoRA factors at two stages of the same training trajectory."""
import json
from pathlib import Path
import shutil
from safetensors.torch import load_file, save_file


def main():
    first = Path("adapters/signatures")
    last = Path("adapters/complement")
    target = Path("adapters/midpoint")
    a,b = (load_file(d/"adapter_model.safetensors") for d in (first,last))
    stats = json.loads((last/"metrics.json").read_text())
    if stats['parent'] != first.name or a.keys() != b.keys():
        raise ValueError("Both checkpoints must refer to the same LoRA trajectory.")
    if not all('lora_A' in k or 'lora_B' in k for k in a):
        raise ValueError("Unexpected adapter tensor")
    config1,config2=(json.loads((d/"adapter_config.json").read_text()) for d in (first,last))
    for cfg in (config1,config2):
        cfg["target_modules"]=sorted(cfg["target_modules"])
    if config1 != config2:
        raise ValueError("Incompatible adapters")
    target.mkdir(exist_ok=True,parents=True)
    for name in ('adapter_config.json','README.md'):
        shutil.copyfile(last/name,target/name)
    weights={k:a[k].lerp(b[k],.5) for k in a}
    save_file(weights,target/'adapter_model.safetensors',metadata={'format':'pt'})
    stats.update(variant="midpoint", source_adapters=[first.name,last.name],
                 factor_weights=[.5,.5],train_minutes_note="Training cost of the two source stages.")
    (target/"metrics.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()

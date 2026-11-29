"""Run in the original Kaggle environment with the saved training run mounted."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

baseline = Path("/kaggle/input/datasets/kaezieee/yolov12best/best.pt")
run = Path("/kaggle/working/yolov12_pdd_finetune-2")
candidate = run / "weights/best.pt"
destination = Path("/kaggle/working/bimbot_task3_model_evidence.zip")
inputs = {"original_best.pt": baseline, "fine_tuned_best.pt": candidate}
missing = [str(path) for path in inputs.values() if not path.is_file()]
if missing:
    raise FileNotFoundError("Mount the exact saved Kaggle files or update the paths: " + ", ".join(missing))

hashes = {}
with ZipFile(destination, mode="x", compression=ZIP_DEFLATED) as archive:
    for name, path in inputs.items():
        with path.open("rb") as stream:
            hashes[name] = sha256(stream.read()).hexdigest()
        archive.write(path, name)
    for name in ("args.yaml", "results.csv"):
        if (run / name).is_file():
            archive.write(run / name, name)
    archive.writestr("weights_sha256.json", json.dumps(hashes, indent=2) + "\n")
print(destination)

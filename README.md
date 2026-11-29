# BIM-Bot Machine Learning 2 Final Project

BIM-Bot is a ground robot prototype for search and rescue. This repository demonstrates the deployed YOLOv12s person detector and records its evaluation on the team's robot-camera footage. The project also documents a separate fine-tuning run on the Post-Disaster Dataset (PDD).

## Run the offline demonstration

From the repository root, set up a Python environment while online. The included model files and the sample image supplied by Ultralytics let the check run offline after installation. The team verified it on an Apple Silicon Mac with Python 3.14.7.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-offline.txt
.venv/bin/python -B demo_person_integration.py --sar-repo BIM-Bot-for-SAR --output offline-run
```

On Windows PowerShell, use these commands.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-offline.txt
.\.venv\Scripts\python.exe -B demo_person_integration.py --sar-repo BIM-Bot-for-SAR --output offline-run
```

On macOS, you can also double-click [Run Offline Demo.command](Run%20Offline%20Demo.command) after installation.

The demo sends the same saved photo through Main and Night Vision. It returns four boxes through each path, zero on a generated blank frame, and four when the pose callback is deliberately unavailable. Open `offline-run` for the overlays and `integration_run.json`, or view the [saved output](Recording%20Materials/Verified%20Offline%20Run) and the [Task 3 offline demo video](Recording%20Materials/Offline%20Person%20Detection%20Demo.mp4). The video's closing slide records the earlier Task 3 evaluation status. The offline sample photo is supplied by [Ultralytics](https://docs.ultralytics.com/modes/predict/).

## Live dashboard

The [dashboard build](BIM-Bot-for-SAR) includes the source and both model checkpoints from [BIM-Bot-for-SAR commit `019bade`](https://github.com/insignechristine16-glitch/BIM-Bot-for-SAR/commit/019badef5df88c901e4a50a48a75b7f6f90c40b7). Use the team's configured robot and private settings to follow the [live setup guide](BIM-Bot-for-SAR/docs/NIGHT_HOSTED_DEMO.md).

## Training and evaluation

- The [Kaggle notebook and training records](Training%20Records) contain the baseline validation and PDD fine-tuning outputs.
- The [held-out evaluation folder](Held-Out%20Evaluation) contains the evaluation notebook and archived baseline results. The deployed baseline matched 25 of 60 labeled people on 120 reviewed frames, with 41.67% recall and 59.36% person AP50. A paired comparison awaits the saved PDD checkpoint. The reviewed robot-camera images and labels are retained by the team.
- The [results graphic and recording materials](Recording%20Materials) include the model results, learning curves, and offline demonstration evidence.

## Presentation

The [10-minute script](10-Minute%20Video%20Script.txt) assigns lines and screen cues to Christine Insigne and Jayzen Balagao. The [recording guide](Video%20Presentation%20Guide.txt) covers the live and offline demonstrations. Screen cues for the team's recorded Main-camera footage and contact sheets refer to assets in the team's local recording folder. The offline sample video and the saved output above can be shown from this repository.

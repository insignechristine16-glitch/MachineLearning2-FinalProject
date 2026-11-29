# BIM-Bot held-out evaluation

The [saved baseline results](Saved%20Baseline%20Results) document the deployed VOC checkpoint on 120 reviewed BIM-Bot frames. Main contributed 45 person frames and 35 backgrounds. Night Vision contributed 15 person frames and 25 backgrounds. Each person frame contained one labeled person.

To repeat the paired evaluation, open `BIM-Bot ML2 Task 3 Common Test Ready.ipynb` from this folder. Provide the team's authorized reviewed `test-set` with its original manifest and labels. Supply `original_best.pt` from the Kaggle input and `fine_tuned_best.pt` from the saved PDD run, or set their paths in the notebook's configuration cell. Run the preflight before scoring. The archived baseline used the deployed `BIM-Bot-for-SAR/best.pt`. See its reported settings in `Saved Baseline Results/run_config.json`.

At the operating confidence of 0.25 and matching IoU of 0.50, the deployed baseline recorded 25 true positives, 12 false positives and 35 false negatives. Person AP50 was 59.36%. These results describe the curated test scenes. The camera breakdown uses different scenes and cannot isolate the effect of lighting.

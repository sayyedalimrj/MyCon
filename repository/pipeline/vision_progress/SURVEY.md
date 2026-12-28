# Cross-fitted surface evidence

Run from the repository directory containing pipeline. Use the pixel requirements and the calibrated camera and IFC geometry contract in README.md. Supply an undistorted video, positive-depth camera projection matrices, a co-registered metric XYZ NumPy array (before display smoothing), and representative reference rectangles for this project. The tool does not infer a site scale from arbitrary video. The manifest may include one outward unit normal per sample under normals for front-facing tests. Omit normals for two-sided samples. Only model faces included in the contractual measurement basis should be sampled.

    python -m pipeline.vision_progress.survey --video site.mp4 --manifest survey.json --raw scan.npy --regions regions.json --rules rules.json --weights weights.json --model model.onnx --cache feature_cache --out new_survey

Use an unused output path. Weights is a JSON object mapping activity IDs to nonnegative numbers. Rules maps material strings to lists of compatible observed class names. Empty lists make a material unobservable. Regions contains size [width,height], frame (PNG basename to zero-based frame number), train and test dictionaries of [label,x0,y0,x1,y1] rectangles with exclusive ends. Test annotations never train the classifier. Do not mix crop names or model labels with class definitions.

Predictions use all specified frames with matching cameras, excluding the query and references within --gap 90 frame indices. Evaluation counts only held-out test rectangles. Frames from one video are correlated. Descriptor mode uses DINO features alone at original resolution with a sample cap of 850 per image. The optional --variant context uses multiscale Gaussian neighbourhoods and a sample cap per rectangle. The depth filter uses nearest projected depth within 3x3 then median 5x5, or --depth-filter min for a 7x7 nearest-depth check. A sparse cloud may leave no observations. The default 0.13 m depth window is distinct from --distance 0.10 m nearest-sample agreement. Use --views 2, --min-gap 45 and --threshold 0.55 as starting settings. Validate thresholds against separate data for each capture protocol.

states.npz codes are 0 insufficient visibility or geometry, 1 visible without corroboration, 2 conflicting labels, 3 supported. Repeated sightings contribute the same model area once. Unobservable materials receive no support. Observation ratios are provisional. The semantic ceiling assumes perfect detection of all compatible surfaces and is unrelated to contractual completion. No automatic claim of physical installation is made. The optional screen module ranks open-vocabulary candidates for manual review and never credits the schedule.

## Separate scenario export

    python -m pip install ifcopenshell
    python -m pipeline.vision_progress.physical design.ifc baseline.xml new_survey/elements.csv schedule.csv scenario

This optional adapter requires IFC4 products with renderable shape representations, mapped IfcTask Identification values, and a clean MSPDI template with one task per activity, task Notes, matching Text1 IDs, no existing physical percent or Number3 assignment and no summary rows. Use a UTF-8 CSV with activity_id, activity_name and activity_weight columns consistent with weights.json. Export to a fresh directory. Confirm imported fields in the target application. Empty physical evidence may display as a default zero. Check notes and the CSV before interpreting it. The adapter does not reschedule dates or approve payment.

    python -m unittest discover -s pipeline/vision_progress -t .

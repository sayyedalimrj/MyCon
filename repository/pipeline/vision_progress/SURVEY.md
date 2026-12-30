# Cross-fitted surface evidence

Run from the repository directory containing pipeline. Use the pixel requirements and the calibrated camera and IFC geometry contract in README.md. Supply an undistorted video, positive-depth camera projection matrices, a co-registered metric XYZ NumPy array (before display smoothing), and representative reference rectangles for this project. The tool does not infer a site scale from arbitrary video. The manifest may include one outward unit normal per sample under normals for front-facing tests. Omit normals for two-sided samples. Only model faces included in the contractual measurement basis should be sampled.

Review the association of the video, cameras, scan, BIM surface samples, annotations, model and activity definitions at acquisition. Record the verified site ID and actual date. The new mandatory input lock catches later file substitutions, including same-sized videos. It cannot catch files already mixed at review. Never regenerate a lock to bypass a mismatch. Shell example with illustrative values

    files=(--video site.mp4 --manifest survey.json --raw scan.npy --regions regions.json --rules rules.json --weights weights.json --model model.onnx)
    python -m pipeline.vision_progress.capture_lock "${files[@]}" --site building-4 --captured 2025-03-05 --output verified.json
    python -m pipeline.vision_progress.survey "${files[@]}" --capture-lock verified.json --cache feature_cache --out new_survey

Use independent holdout controls in the same metric frame, never points used to align or scale the scan. Use CSV header id,role,ref_x,ref_y,ref_z,observed_x,observed_y,observed_z with role holdout, at least four distinct non-coplanar controls and a project-specific predeclared RMSE limit in metres. The CLI reports residuals without fitting a transform. The limit below is illustrative only.

    python -m pipeline.vision_progress.validation controls controls.csv 0.025
    python -m pipeline.vision_progress.validation compare first_survey second_survey

Comparison requires different video bytes and ordered dates at one site, identical BIM sampling, model, weights, rules and policy. Missing support stays null. Inspect visibility changes, reference annotations and independent field quantities. Different video encodings alone do not prove separate visits. Outputs are provisional evidence only.

Use an unused output path. Weights is a JSON object mapping activity IDs to nonnegative numbers. Rules maps material strings to lists of compatible observed class names. Empty lists make a material unobservable. Regions contains size [width,height], frame (PNG basename to zero-based frame number), train and test dictionaries of [label,x0,y0,x1,y1] rectangles with exclusive ends. Test annotations never train the classifier. Do not mix crop names or model labels with class definitions.

Predictions use all specified frames with matching cameras, excluding the query and references within --gap 90 frame indices. Evaluation counts only held-out test rectangles. Frames from one video are correlated. Descriptor mode uses DINO features alone at original resolution with a sample cap of 850 per image. The optional --variant context uses multiscale Gaussian neighbourhoods and a sample cap per rectangle. The depth filter uses nearest projected depth within 3x3 then median 5x5, or --depth-filter min for a 7x7 nearest-depth check. A sparse cloud may leave no observations. The default 0.13 m depth window is distinct from --distance 0.10 m nearest-sample agreement. Use --views 2, --min-gap 45 and --threshold 0.55 as starting settings. Validate thresholds against separate data for each capture protocol.

states.npz codes are 0 insufficient visibility or geometry, 1 visible without corroboration, 2 conflicting labels, 3 supported. Repeated sightings contribute the same model area once. Unobservable materials receive no support. Observation ratios are provisional. The semantic ceiling assumes perfect detection of all compatible surfaces and is unrelated to contractual completion. No automatic claim of physical installation is made. The optional screen module ranks open-vocabulary candidates for manual review and never credits the schedule.

## Separate scenario export

    python -m pip install ifcopenshell
    python -m pipeline.vision_progress.physical design.ifc baseline.xml new_survey/elements.csv schedule.csv scenario

This optional adapter requires IFC4 products with renderable shape representations, mapped IfcTask Identification values, and a clean MSPDI template with one task per activity, task Notes, matching Text1 IDs, no existing physical percent or Number3 assignment and no summary rows. Use a UTF-8 CSV with activity_id, activity_name and activity_weight columns consistent with weights.json. Export to a fresh directory. Confirm imported fields in the target application. Empty physical evidence may display as a default zero. Check notes and the CSV before interpreting it. The adapter does not reschedule dates or approve payment.

    python -m unittest discover -s pipeline/vision_progress -t .

The colour/ directory provides a diagnostic comparator. Each frame uses the same eligible references as the descriptor model. Each class centre is its component-wise median in CIELAB. Accept the nearest eligible centre within its empirical 95th-percentile radius, floored at 5. This exploratory control is sensitive to illumination. The comparison flags inconsistent directions as direction_conflict. No method is selected on the basis of which gives more progress. The offline/ browser tool is a separate preliminary screening route. See offline/README.md.

For an independent RGB-D motion sanity check, extract the TUM Freiburg1 XYZ sequence from https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download and run python pipeline/vision_progress/rgbd_control.py rgbd_dataset_freiburg1_xyz from a fresh directory. This uses the provided sensor depth and camera parameters, not monocular reconstruction or progress labels.

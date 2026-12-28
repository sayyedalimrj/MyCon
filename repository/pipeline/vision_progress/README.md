# Vision progress

CPU reference implementation for video evidence and provisional physical progress. No project names, numeric task IDs or room dimensions enter the vision prompt. Only a crop and a configurable material vocabulary go to the vision model. The adapter for the existing R8 case is separate from the video path.

## Run

From the repository directory with Python 3.12 on Linux x86-64 or compatible WSL2. Use a fresh output directory for each run. Allow about 3 GB for downloaded assets, additional space for frames and sufficient memory. Run one local server at a time. No GPU is required.

```sh
python -m pip install -r pipeline/vision_progress/requirements.txt
python -m pipeline.vision_progress.local --video site.mp4 --seconds 2 --out survey
python -m pipeline.vision_progress.local --video site.mp4 --manifest survey.json --msp plan.xml --field UID --min-gap 30 --out measured
```

The first command with video alone selects a sharp frame per time window and reports visible materials. It cannot infer world scale, hidden work or task identity. The second uses a project-provided registration. Use an undistorted video matching the calibrated frames. Frame numbers are zero-based decoded indices. A manifest contains cameras with 3x4 pinhole projection matrices P = K[R|t] mapping registered XYZ in metres to homogeneous pixels, with depth in metres. The elements array contains GUID, activity (string), material, positive quantity weight, XYZ samples on visible design faces and corresponding positive surface-area weights. Supply at least eight projectable samples per crop and multiple distinct views. Supply only geometry-supported samples or add visibility controls upstream. The projected-point depth buffer approximates occlusion. It cannot detect all obstacles. The denominator must include the complete design surface for meaningful extent. Do not crop the denominator to observed surfaces. Optional depth_m defaults to 0.08. Use --field with a custom field ID if the schedule is not keyed by task UID.

```json
{"cameras":[{"frame":0,"size":[640,480],"P":[[500,0,320,0],[0,500,240,0],[0,0,1,0]]}],"elements":[{"guid":"wall-xy","activity":"7","material":"Block","weight":1,"samples":[[0,0,3],[0.1,0,3],[0.2,0,3],[0,0.1,3],[0.1,0.1,3],[0.2,0.1,3],[0,0.2,3],[0.1,0.2,3],[0.2,0.2,3]],"area":[0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01]}]}
```

This example demonstrates the schema only. One camera cannot establish two-view support.

## Replay the private R8 case

```sh
python -m pipeline.vision_progress.local --r8 case geometry --msp case/Room13_R3.xml --field 188743731 --min-gap 45 --out measured
# Or rebuild from the two input clouds, then run the models
python -m pip install -r pipeline/r8/requirements.txt
python -m pipeline.r8 case rebuilt --vlm
```

The lightweight replay uses only case/mapping.csv, case/solids.json, geometry/links.json, geometry/crops, the original XML and optional schedule.csv. No reviewed labels, precomputed decisions or handwritten descriptions are loaded. The full command additionally needs the calibrated R8 input set. Geometry and camera recovery are still project-specific. R8 results do not validate other projects.

## Models and policies

The local launcher downloads and verifies llama.cpp b8500, Qwen2.5-VL-3B-Instruct GGUF Q4_K_M with Q8 projector and Xenova CLIP ViT-B/32 quantized ONNX. Checksums and URLs are in local.py. Respect upstream licenses. Set MYCON_WEIGHTS to override the local model directory. Network is used for model setup only. Run python -m pipeline.vision_progress with --port and --model-id for an existing compatible local llama-server aliased vision. --clip accepts a local folder with tokenizer.json and model_quantized.onnx. Cache keys include model identifier, prompt code, vocabulary and input bytes. Use a new --cache path to force fresh inference. Keep local evidence and caches private.

Use --classes and --rules to extend material names without code changes. A rule maps design material to permissible visual labels. Empty lists mean that visual appearance cannot establish the layer. The primary model is Qwen. CLIP is an independent comparator and does not directly set task percentages. Prompt-like cues can be echoes. Raw predictions and a repetition flag are exported. No label or cue is guaranteed correct.

A surface sample contributes when at least two distinct selected views support the expected label without a contradictory known label. The crop class is shared by projected samples, not pixel-level segmentation. Use --min-gap in frames to reduce redundant views. Unsupported samples remain in the denominator. The activity estimate weights element shares by quantity and abstains if no part has support. Percentages can be biased low by occlusion or high by misclassification or design-based smoothing. No activity is inferred complete from a single image. The sidecar schedule.csv is optional and supplies activity_id and activity_weight for a weighted evidence share.

VLM_Estimate.xml is a separate provisional copy. It updates integer PhysicalPercentComplete on supported leaf tasks only. Existing duration completion, baselines, dates and unknown activities remain unchanged. Review before financial or contractual use. The original XML must not be overwritten. Open Dashboard.html locally for evidence. Re-run the command with a dated output folder for a new observation. Automated replanning of remaining durations is outside this estimator.

## Tests

```sh
python -m unittest pipeline.vision_progress.test_pipeline
```

## Generate a project manifest from IFC

From the same directory, install the optional IfcOpenShell dependency and build a manifest before the calibrated video command above.

```sh
python -m pip install ifcopenshell
python -m pipeline.vision_progress.build_manifest --ifc design.ifc --mapping mapping.csv --cameras cameras.json --out survey.json
```

Use one CSV row per mapped IFC GlobalId with headers `activity_id,ifc_global_id,weight,material`. The first field matches the selected MSP key. Use positive quantities in consistent units within each task. Leave the last field empty to use a single unambiguous IFC material name. An ambiguous layer set becomes unknown. Supply a material rule for each inspectable design material.

Example camera file illustrating syntax only (replace the projection with your registered camera values and include multiple views):

```json
{"cameras":[{"frame":0,"size":[1280,720],"P":[[800,0,640,0],[0,800,360,0],[0,0,1,0]]}]}
```

The builder uses tessellated world coordinates in metres and deterministic area-weighted sampling with nominal 5 cm spacing and a cap of 20,000 samples per element. All faces, including backs and concealed faces, enter the denominator. This measures supported surface fraction, which can differ substantially from installed quantities. For takeoffs provide measured work faces and their area weights instead. Map only the survey region for large models. Use the same coordinates and scale as the registered cameras. The builder cannot recover camera poses. Duplicate image bytes count once per element even when frame numbers differ. Near duplicates still require a suitable frame gap and camera baseline.

When CLIP runs, activities.csv also contains clip_pct (same geometric estimator with CLIP labels), compared and agreed (unique selected crop files for each task). A blank estimate is insufficient evidence, including cases with no compatible visual rule. Agreement is not ground truth or a probability. The dashboard identifies experimental schedule metadata when present in the CSV. Treat the VLM descriptions as model hypotheses and check the linked images.

### Prompt sensitivity

Add `--compare-prompts` to run a second pass over exactly the same bytes. In this mode the primary task estimate and exploratory XML use the original definition-guided Qwen classification. The description-first run is reported separately in description_first_pct, frame_results.csv and predictions.json. Without this flag the default remains description-first alone. No pass sees the design material, the time plan, predicted labels from another pass or site-specific examples. Header labels can be ambiguous and descriptions may repeat the supplied class definitions. Differences are a sensitivity check, not independent validation. This mode roughly doubles VLM inference cost.

## Controlled publication and comparison

The runner generates two separate provisional MSP files. VLM_Exploratory.xml shows the primary model alone. VLM_Estimate.xml, linked from the dashboard, applies a conservative policy. By default no physical percentage is changed without independent metric checks. Run with both --compare-prompts and CLIP for this path. The same surface sample must match the target with both prompts and CLIP in at least two selected views, with no known contradictory classification. No reduction of prior progress is permitted. These are engineering heuristics, not measured construction completion. The two Qwen prompts are correlated. Single-crop labels can still be wrong across many samples.

Use --checks with a project-specific JSON object containing independent (true), surveyed_m and registered_m (corresponding arrays of XYZ in metres), and tolerance_m (positive maximum Euclidean error specified for that project). Supply at least three non-collinear check points excluded from alignment, in the same coordinate system. The check computes residuals without refitting. Users must establish independence, coordinate quality and adequate spatial spread externally. A passing result cannot establish correctness of camera calibration or classification.

Optional same-video evaluation and model-free replay:

```sh
python -m pipeline.vision_progress.benchmark --run measured --crops geometry/crops --reviews reviews.json --aliases labels.json --weights ~/.cache/mycon-vision --gap 90 --out evaluation
python -m pipeline.vision_progress.replay --run measured --crops geometry/crops --out audited --msp original.xml --field UID --comparison evaluation/comparison.csv
```

Use a calibrated dual-prompt run with CLIP. Replace the crops directory with measured/frames for projected videos. Reviews are a JSON map from crop file to label, sha256 and source_hash (full original frame SHA-256). Supply an explicit JSON mapping from review labels to vocabulary identifiers. The benchmark holds out five contiguous groups of frame numbers, excludes exact duplicate hashes and excludes training frames within the specified frame gap of each group. It computes cosine similarity against the nearest remaining reviewed CLIP image embedding. A nearest example always exists or the benchmark stops. Class coverage, synonyms, camera viewpoint and repeated materials affect results. This diagnostic can overestimate performance on new recordings. Reference data affects only the comparison panel and trial_pct. It never sets either XML field. Omit --comparison for a label-free replay. Store all private captures and outputs outside Git.

## Sensitivity to shared BIM elements

After running the benchmark with the same frame gap, execute

```sh
python -m pipeline.vision_progress.sensitivity --report measured --comparison evaluation/comparison.csv --crops geometry/crops --weights ~/.cache/mycon-vision --gap 90 --out experiment
python -m unittest pipeline.vision_progress.test_pipeline pipeline.vision_progress.test_sensitivity
```

The time arm repeats temporal retrieval. The disjoint arm additionally removes each candidate sharing any linked GUID with that query. Review per-query exclusions, examples and counts in ablation.csv. Available means at least one permissible reference had the query's reviewed label. Absent classes and empty candidate pools remain in the denominator. Macro F1 averages over classes present in the review, including unknown. This is a same-recording retrieval experiment with potentially correlated scenes, not an external validation, and no predictions from this comparison feed MSP.

The protocol distinguishes visible evidence from acceptance following the research direction of ISARC 2026 (doi:10.22260/ISARC2026/0106). The AI and BIM integration itself has prior art (doi:10.1016/j.autcon.2026.106783). Future checks should compare full frames against local visual evidence (arXiv:2607.05859) and separate localization benchmarking (arXiv:2607.06464) from validation of actual installed quantities. The GUID exclusion test is a project-specific experimental design, not a replication of those papers.

## Dense surface evidence

The pixel modules accept project inputs, not fixed wall dimensions, activity IDs or room-specific material classes. Supply rectified video, registered world-metre cameras, a manifest with **non-overlapping billable surface samples** and a registered observed XYZ float array (NumPy .npy, N by 3) before snapping to design surfaces. Do not equate all sides of a closed mesh with billable area. Include relevant occluders. Use stable IDs and an appropriate sample spacing. For quantities measured in length, volume or units, the visible surface fraction is only diagnostic.

Install pixel-requirements.txt. Use the DINOv2-small ONNX encoder from https://huggingface.co/Xenova/dinov2-small/resolve/c2bb04a51fab207c420665f1946016107bffc701/onnx/model.onnx (SHA-256 83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea). No models or site images are committed.

A regions file contains size [annotation width, height], frame (PNG name to zero-based frame number), train and test dictionaries. Each dictionary maps filenames to arrays of [class, left, top, right, bottom] rectangles with exclusive right and bottom edges. Provide at least two training classes per retained split, enough training images separated from queries and representative negative examples. Test boxes may be empty for inference. Provide held-out annotations for evaluation. Each camera must refer to a test frame. Do not reuse the same survey as independent validation. Material rules map IFC material names to positive appearance labels. The unknown class is reserved for abstention.

```sh
python -m pip install -r pipeline/vision_progress/pixel-requirements.txt
python -m pipeline.vision_progress.pixel_input --video site.mp4 --manifest survey.json --raw scan.npy --regions regions.json --rules rules.json --out prepared
python -m pipeline.vision_progress.pixel --images prepared/images --surface prepared/surface.json --regions regions.json --model model.onnx --cache feature_cache --out pixel_run --gap 90 --min-gap 45 --threshold 0.55
```

DINO patch descriptors from overlapping square tiles are combined with colour features and a class-balanced logistic classifier. The classifier is fitted per reference split. This is weakly supervised segmentation, not a sensor measurement. Test boxes are used only for evaluation. The mask PNG stores indices into evaluation.json labels. Cache files are keyed by encoder and source hashes. Review frames.csv for the exact training images. Gap units are decoded frame indices. Separate temporal windows cannot guarantee different viewpoints.

Each GUID sample contributes its own area once when at least the requested number of separated observations agree with the material rule, none explicitly contradict it, and its nearest pre-snap scan distance passes the gate. Unknown predictions never add support. The area denominator retains unobserved samples. Empty percentages are unavailable. A missing percentage is not zero completion. The built-in three distance gates and three view counts are sensitivity tests, not prescribed site tolerances. The nearest-distance filter cannot remove bias already introduced by selection or alignment. No contractual progress is published by this module.

For matched evidence only, compare the crop-level methods at identical area weights and geometric gates. Supply the same crop IDs and frame numbers as the sensitivity run. The pixel prediction per crop is the modal class of projected samples, including unknown. The paired percentile bootstrap resamples source frames, not individual pixels, with 10,000 draws and seed 42. The interval is descriptive because adjacent frames and shared training sets are correlated.

```sh
python -m pipeline.vision_progress.pixel_eval --out pixel_run --surface prepared/surface.json --comparison experiment/ablation.csv --min-gap 45
python -m unittest pipeline.vision_progress.test_pipeline pipeline.vision_progress.test_sensitivity pipeline.vision_progress.test_pixel
```

Build a private offline dashboard for any pixel run using the source frames, mask indices and surface sensitivity table. The dashboard embeds imagery. Keep the output private.

```sh
python -m pipeline.vision_progress.pixel_report --run pixel_run --images prepared/images --dest pixel_report.html
```

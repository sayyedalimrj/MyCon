# MyCON | Aachen external evaluation · R3

This separate evaluation path tests the transfer of geometry verification, demonstrates the limitations of the existing material vocabulary on a second site and protects the schedule from unverified updates. Nothing changes the production thresholds. There is no synchronized certified quantity survey for the edited film. The experiment cannot estimate end-to-end video-to-earned-progress error.

## Run from this directory

Use Linux x86-64, Python 3.12, ffmpeg with H.264 support and libseccomp.so.2. The video analysis runs locally on CPU. Only the source and optional model downloads require internet. Use a clean directory with space for about 6 GB of data and room for temporary files. The local IoC archive is sparse. Its apparent size is larger.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional DINO for the two-shot material test, timeline and interactive report
curl -fL https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx -o dino.onnx
echo '83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea  dino.onnx' | sha256sum -c -
DINO="$PWD/dino.onnx" bash run.sh
```

For a geometry-only run omit the DINO download and call `bash run.sh` from the repository checkout. The standalone research bundle includes the private R8 head, DINO and the minimal vision_progress modules, which are picked up automatically. On GitHub the head is deliberately excluded. The local cross-view analysis runs without it. Set HEAD_JSON to a compatible fitted head to enable that comparison. The public project’s other Python modules are imported from two levels above this directory. For Linux offline inference code/offline.py blocks creation of IPv4 and IPv6 sockets in the worker. ONNX telemetry is disabled.

The optional caption diagnostic uses llama.cpp b8500 in llama/ and the two files Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf and mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf from [ggml-org](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF). Run bash code/vlm.sh after extraction. Captions mention concrete slabs and possible metal scaffolding. The latter may confuse a steel frame with a temporary structure. Captions do not assign materials, quantities or completion.

## Evaluation unit

- Start with all 26 full scene files in the verification sections, 230,220,649 input points before cropping. Coordinates are already registered. Do not use the providers' extracted building-only subsets. Use OBJ component meshes with IFC GUIDs. Clip to collective bounds plus 0.25 m, retain one scan point per 1 cm voxel, sample 4,096 points per component uniformly by triangle area with seed 2027. Measure nearest-neighbour coverage at seven radii. Registration itself is outside this endpoint.
- Join published binary verification labels after computing features. Zero means unconfirmed, including possible occlusion. A total of 20 of 987 steel components lacked labels in each of four scenes, giving 80 exclusions. Denominators include all labeled components, even when flagged for review.
- Mean absolute error is the unweighted mean across scenes of 100 × |FP − FN| / N, in percentage points. F1 pools component observations. 5,002 component-scene pairs include repeated objects, sensors and construction states. They are dependent observations. Confidence intervals treating them as independent would be misleading.
- Initial geometry comparator uses 10% coverage at 100 mm. This is an experimental comparator, distinct from R8 surface integration. Maximize mean F1 over 56 pairs on RefSite3D scenes 1–3 (one state observed by NeRF, photogrammetry, laser). Keep 50% at 75 mm unchanged for all other scenes. This is an internal split plus cross-case transfer, without prospective preregistration.

| Case | Pairs | Initial MAE | Fixed MAE | Fixed F1 |
|---|---:|---:|---:|---:|
| ReStage PM1 calibration | 357 |24.09|11.20|64.29%|
| ReStage PM2–5 |431|12.77|3.05|97.27%|
| IoC model section, physical miniature |98|19.39|16.33|84.91%|
| IoC demonstrator |248|24.60|2.42|96.84%|
| Steel hall |3868|61.58|44.23|45.23%|

ReStage PM4 is a separate extension module. Do not subtract percentages across phases with changing object sets. The worst later ReStage scene was PM2 with 12 false positives among 119 components (10.08 pp). A lower aggregate error can coexist with a worse F1, as in the miniature and the steel hall.

## Exploratory error analysis

1,531 of the 1,892 steel false positives have longest axis-aligned bounding-box side below 0.45 m. After inspecting these errors we tested withholding credit below six times the distance tolerance. This changes the full steel MAE to 6.02 pp, but degrades the ReStage test to 4.65 pp and IoC demonstrator to 7.26 pp. It is a review flag. It should not be a general replacement.

The random forest uses log1p of sorted extents and area plus seven support ratios, with 300 trees, depth 8, minimum leaf 4, balanced subsampling and seed 42. No scene IDs, dates or GUIDs are features. Leaving out the steel case during training gives 27.51 pp error. Local training on steel 16–17 and testing on 18–19 gives 2.07 pp and F1 93.20% versus 38.26 pp for fixed on the identical subset. Scene 18 repeats PM2. The same components occur in training and evaluation. ReStage local transfer failed at 56.22 pp. This retrospective analysis does not establish generalization.

On the final steel pair the label count increased 296 → 302 and the local prediction fell 306 → 272. The signed change error is −4.14 pp. Automated writeback stays blocked. Review.xml is an experimental, partial, per-task Number1 field for matched geometry only, with no completion or actual dates written to schedule fields. Aliased tasks can share members. It has been parsed, without desktop Project import testing.

## Film, IFC and visibility

D5.2 is edited footage at 24 fps. The 3 s sweep reports image fractions including captions and non-site views, never cumulative quantities. Two manually selected shots (47 s, 132 s) use 10 manual 3D–2D controls and five remaining checks per camera in code/control.json. The 3.52 px mean check residual is a 2D diagnostic. SGBM on rectified images yielded 143,501 candidate points, 124,434 inside the padded design box. This pair is an alternative CPU reconstruction, without a full DA3 run. Replicate with python code/stereo.py code/control.json frames video_out rw.mp4.

The name-based material mapping in code/video.py and rectangles in code/regions.json are study-specific hypotheses. DINO descriptors and logistic regression trained on one view and tested on the other gave mIoU 71.77% on 30 selected rectangles, including a dominant other class. The two views share objects. These are convenience regions, without expert masks. The R8 head has no wood/concrete classes and supplied no two-view positive area. Local classes supplied 15.80 m² across 50 components out of 33.45 m² with two-view visibility, with 3.10 m² conflicts. The total two-sided and potentially internal mesh area of 734.23 m² is not a BOQ. A null observation does not imply zero progress. No matching frame-level schedule truth was inferred.

## Reproduction and files

- Run python code/check.py on the included research results to verify all confusion counts, MAE and F1, plus XML safeguards. Public aggregate tables are in published/. Use results/ for newly computed runs.
- results/transfer.csv holds component predictions. transfer_scenes.csv gives counts per scan. transfer_metrics.csv contains both all and forward_test subsets. forward_test is an index split, not a guarantee of new construction dates. size.csv and change.csv audit small parts and change direction.
- inputs use publisher checksums for RefSite3D, the MP4 and IFC. IoC3D reads only required ranges for V1, with ZIP CRC validation on consumed files. Never redistribute the sparse cache. Restart incomplete downloads with the same command.
- video_out/pair.ply is a partial stereo diagnostic. Open MyCON_External_R3.html locally to inspect scene samples. Colored dots mark bounding box centers. Blue/green and red/yellow distinguish correct decisions from false positives and negatives.

## Research context and attribution

These studies document the projects. The exact evaluations above are new calculations. No claim is made that the papers used these exact later archive versions.

- [Ergin, Zöcklein & Brell-Cokcan, Construction Robotics, 2026](https://doi.org/10.1007/s41693-026-00203-2)
- [Fahrendholz-Heiermann, Kirner & Brell-Cokcan, IoC chapter](https://doi.org/10.1007/978-3-658-42544-9_22)

RWTH Aachen data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include subsampling, resized video stills, manual controls, masks, extracted assignments and calculated scores.

- Fahrendholz-Heiermann, Wu, Zöcklein & Brell-Cokcan. [RefSite3D V1](https://doi.org/10.5281/zenodo.20285732)
- Fahrendholz-Heiermann, Adams, Wildemann, Kirner, Zöcklein & Brell-Cokcan. [IoC3D V1](https://doi.org/10.5281/zenodo.20386114)
- Chu Han Wu et al. [RestageIFC](https://doi.org/10.5281/zenodo.21470658)
- Victoria Jung & Chu Han Wu. [D5.2 video](https://doi.org/10.5281/zenodo.14755973) and [report](https://doi.org/10.5281/zenodo.14615798)

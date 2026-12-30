# MyCON • R6 reproducibility supplement

توسعه چارچوب یکپارچه پایش خودکار پیشرفت پروژه‌های ساختمانی مبتنی بر هوش مصنوعی و مدلسازی اطلاعات ساختمان

This is a research path next to the existing pipeline. Keep production thresholds and the approved schedule separate. This does not certify surveyed accuracy, a complete field deployment, or a full video-to-contract result. `run.sh` uses CPU. CUDA PatchMatch was not run.

## Reproduce

From a clean checkout, use an empty working directory on x86 Linux with Python 3.12, curl, git, ffmpeg with libx264 and 7z. Allow 20 GB plus dependencies. Verify the datasets' terms before download. Never mix a new trial with cached reconstruction files. The models are public third-party downloads, not redistributed here.

```bash
R=$(realpath repository/pipeline/vision_progress/research)
mkdir experiment && cd experiment
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r "$R/requirements.txt"
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
git -C Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
bash "$R/run.sh" test
bash "$R/get_data.sh" weights
bash "$R/get_data.sh" tum
bash "$R/run.sh" tum
bash "$R/get_data.sh" eth
bash "$R/run.sh" eth
```

The timing excludes imports, initial model loading, image resizing, archive writes and evaluation. RSS is a running process high-water mark, not per-window incremental use. Repeated trials may differ because of SfM scheduling and shared CPU. The CSVs under published are frozen aggregates or per-trial metrics. No private geometry, model weights, student documents, raw RGB-D or site images are committed.

## Evaluation units

1. TUM RGB-D freiburg1. Development on desk. First external batch desk2, plant, teddy. After selecting the orientation diagnostic, independent replication on xyz, floor, 360, rpy without changing its parameters. Each scene uses starts 40,160 (zero-based), stride 4, 12 frames. Identical encoded resized images with SHA-256 checks. First six motion capture poses for global similarity, last six for depth and surface. For each engine depth consistency requires at least one nearby view within 4%. DA3-Small in fp32 vs CPU COLMAP incremental SfM with a custom 64-plane multi-view sweep. The common-pixel test uses the intersection of masks. Surface comparison uses separately fused clouds and the full visible reference in 2 cm voxels at 5 cm tolerance. Report means across full pairs, register failures separately. The orientation variant re-transforms voxel centres, uses the first six measured rotations, and re-estimates scale and translation. It is an auxiliary sensor experiment, not monocular inference. Camera span error is a separate outcome. ETH3D pipes uses a registered first scan with z-buffered returns projected through held-out cameras. It is not a leaderboard score.
2. R8 cached masks plus a fresh decode and DINOv2 replay with the archived local training references. Compare CLIP and DINO on held-out frames in the 30-region Aachen pilot. Qwen prompt agreement is historical, not against truth. Do not mix region and pixel metrics.
3. Registered R8 pieces support a repeatability check, not an as-built survey. In the case adapter wall normals assume interior to the positive side of a negative local wall centre and vice versa. Transform other plans accordingly. The external room search takes pre-cropped, gravity-aligned, metric samples with known perturbations. Its four envelopes and column cues approximate the designs. For real span checks pass a JSON list to anchors.py with from, to, measured_m, scan and role (fit/check). Use disjoint endpoints and measured lengths. A single uniform scale is permitted. Red candidates are screened against a prior alignment, never promoted to survey controls.
4. The captured clip is a 45-frame derivative, not the original long recording. The T0–T4 trial is a controlled calibrated rendering with the same BIM and camera priors on both sides. A difference reader receives no treatment key. It is not an independent operator, a new material classifier or a full re-estimation of pose. The three simulated activities cover 22 scenario weight points. Fills in Number3 are review signals only. Blank is unknown. A separate field.csv accepts reviewed measured quantities in the declared unit, with approved weights summing to 100 and an independent quantity per element. Replace the scenario quantities and basis, then use `python progress.py field.csv original.xml new-review.xml`. A basis ID does not authenticate approval. Do not interpret the outputs as an approved contractual update. Real change evaluation uses fixed-sensor sequences and a constant annotated GUID panel per sequence. Scene 18 is a second capture of pm2, not a second time step. Never equate a change in observed object count to physical percent complete.

## Restricted case inputs

The research archive supplies the files below for the owner. From a new directory populated with these relative paths, run `bash "$R/run.sh" room` and `bash "$R/run.sh" local`, then `results` once the dense benchmarks exist. Run `all` instead for a fresh combined experiment. Large pretrained weights must still be downloaded. Case adapters are explicit to prevent substituting arbitrary design quantities or treating out-of-view surfaces as executed.

- kit/case with paired PLY, rectified frames, schedule, mapping, solids, plus kit/Room13_Detailed.ifc, samples.npz, robust.json, run3/registration.json, dino_cache, regions.json and desc90.
- vlm/example/{demo.mp4,cameras.json}, vlm/combined/frame_results.csv and r5/review/study/data/baseline.xml.
- r3/{fast,uc,labels,frames}, r3/code/regions.json and r3/results/transfer.csv. See sibling external for acquisition. Original labels are re-opened and cross-checked before scoring.

For regression tests from repository root first generate the pre-existing R4 review fixtures with `python repository/pipeline/vision_progress/review/study/evaluate.py` and `python repository/pipeline/vision_progress/review/study/schedule.py`. Run pytest on vision_progress with the research directory and repository/pipeline in PYTHONPATH.

Sources include Sturm et al., IROS 2012 (TUM RGB-D), Schöps et al., CVPR 2017 (ETH3D), Schönberger & Frahm, CVPR 2016 (COLMAP), Lin et al., Depth Anything 3, 2025. External data credit to Fahrendholz-Heiermann et al. (2026), RefSite3D https://doi.org/10.5281/zenodo.20285732 and IoC3D https://doi.org/10.5281/zenodo.20386114. Prior IFC crosswalk via RestageIFC https://zenodo.org/records/21470658. Results are derived evaluations by MyCON.

# MyCON R5 | Geometry gates and independent tests

The entry points work from this directory. The generic modules do not import the private fixture. All units after scaling are metres. This is a research path, not approval of measured quantities. Recorder PR [11](https://github.com/sayyedalimrj/MyCON_recorder/pull/11) adds optional Android field logging.

## Project capture and metric registration
* On a plumb, Z-up RGB PLY, measure long spans between reproducible centres at the same elevation. Do not rely on nominal steel width or colour. Configure example.json with [reconstructed 3D length, field length in m] rows. Two agreeing lengths minimum. Three or more recommended. Use separate, previously withheld endpoint pairs in check_lengths. Declaring these pairs independent is the surveyor's responsibility. The program does not infer distances from pixel widths. Rooms use a local inside corner as origin, with orthogonal positive XY directions and floor Z=0. Supply unique IDs, XYZ extents and actual steel centre XY coordinates from the design, or an empty list.
* Run `python locate.py scene.ply site.json --out candidate.ply`. Scale from median ratios in a 3% band, at least two and strict majority. Search yaw by wall peaks then four axis hypotheses per room. Cost uses clipped face proximity, exterior penalty and a one-to-one assignment discount for red vertical clusters. No snapping. Review if gap <0.015, wall cost >0.18, extreme inlier scales change room or direction by >5° or offset by >0.10 m, or a withheld span misses by >0.05 m. Unstable solutions produce JSON only. These are exploratory guardrails. Symmetric rooms may require identifiers. A length check cannot certify origin or rotation. Translation sensitivity depends on coordinate origin. Use local coordinates near the room. Never write progress directly from a candidate.
* Native Android: trust only separately surveyed marker centres. Use one ARCore world/session and unique IDs even across floors. Run `python control.py qr_events.jsonl PROJECT CRS CHECK1 CHECK2`. For each code retain at least three consistent observations with reprojection error ≤2 px. Fit a proper similarity using non-collinear triples, then inlier refit. The within_tolerance flag requires ≥4 noncoplanar accepted control centres plus ≥2 withheld checks with residuals ≤5 cm. Distinct visits, independent survey and real-world QA still required. Applies to ARCore coordinates only, not a DA3 cloud unless registered to the AR frame.
* Field task mapping: `python field_bridge.py example_binding.csv ../review/study/data/schedule.csv`. Replace the demo with actual planned cumulative percentages and exact project, CRS, floor, anchor and activity IDs. Long-press the Android project chip, paste the array, scan the matching control and tap the AR label during recording. Append `--review field_review.jsonl ../review/study/out/ledger.json` to reconcile the same mapping after capture. Manual reports are not ground truth or MSP progress.
* Run `python -m unittest discover`, `python scale_test.py` and `python cross_sensor.py ../review/study/data`. Paired UC2 rows use the R4 table under CC BY 4.0, see [attribution](../review/README.md). Two sensor labels differ among 93 pairs. Ambiguous references are counted separately from FP/FN. Earlier case replay only: `python replay_pose.py /path/to/kit/case` injects yaw, scale and translation into two previously registered scans. It supplies inverse scale. This specifically tests heading and offset recovery, not field accuracy. Example and synthetic measurements are not site surveys.

## Reproduce the RGB trajectory comparison
Python 3.12 Linux CPU. Download TUM RGB-D freiburg1_desk and freiburg1_room from [TUM](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) and extract each sequence as desk/ and room/ so that rgb/ and groundtruth.txt are inside each. Reference: Sturm et al., IROS 2012, doi:10.1109/IROS.2012.6385773.
Install CPU Torch and torchvision from the CPU wheel index first, then requirements.txt. Use upstream DA3 source at 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 with local weights from [DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL). No model weights or raw images redistributed.
```sh
python -m pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
git -C Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
mkdir -p da3
for f in config.json model.safetensors; do curl -fLSs "https://huggingface.co/depth-anything/DA3-SMALL/resolve/main/$f" -o "da3/$f"; done
echo '364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf  da3/model.safetensors' | sha256sum -c
export MPLBACKEND=Agg OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/Depth-Anything-3/src"
python fair.py sfm
python fair.py da3
python evaluate_poses.py matched .
python reconstruct.py sfm desk room
python reconstruct.py da3 desk room
python evaluate_poses.py results .
```
Original desk/room tarball SHA256: e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c and 5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da.
Use published/matched as primary, published/results as secondary (native COLMAP vs 280-wide DA3, concurrent processes, disregard timing). Six 16-frame non-overlapping windows, stride 5, offsets 0/240/480 per sequence. Both engines see all images. Only reference poses are held out. No depth or GT input. Fit Sim(3) to first eight interpolated GT centres, evaluate remaining eight. Unregistered windows are counted in coverage, excluded from both methods' error. Time includes temporary copies, engine-specific loading of images, inference or reconstruction, not initialization, warmup or common resizing. Peak RSS is process high-water mark including warmup. COLMAP sparse SfM and DA3 pose plus depth perform different work. Do not interpret timings as equivalent dense reconstruction. Thread scheduling and CPU differences can change registered images. R8 cached case is not the small model.

# R8 | Room 13 reconstruction to schedule

Run from the repository directory (the directory containing pipeline). Python 3.12 recommended.

```sh
python -m pip install -r pipeline/r8/requirements.txt
python pipeline/r8/test_monitor.py
python -m pipeline.r8 /path/to/case /path/to/new_run
```

This is the default R8 path for the existing two-part Room 13 survey. It starts at the end of the DA3 notebook. No GPU or new reconstruction is needed. The input folder contains Room13_Clean_01_m.ply, Room13_Clean_02_m.ply, Room13_DXF.ifc, mapping.csv, schedule.csv, Room13_R3.xml, drawing.json, solids.json, frame_index.csv, frames/ and observations.json. Private files are excluded from Git. Do not mix other surveys with these frame associations.

1. reg.py aligns part 1 to part 2 with robust rigid point-to-plane ICP, reserving holdout points. Score entries are fractions within 20, 50 and 100 mm and median distance in metres. Only the original coordinates and rotation are used here.
2. Optional anchor_points.csv has columns anchor_id,role,scan_x,scan_y,scan_z,ifc_x,ifc_y,ifc_z,confidence. Coordinates are in the part 2 local frame and BIM metres. Weighted proper uniform similarity uses fit rows, never check rows. Control flag needs at least three non-collinear check points, max residual 80 mm and scale 0.85–1.15. Absence of control leaves the inherited DXF scale unverified. These are experimental thresholds. A failed control flag precludes validation, even if a screening report is produced.
3. clean.py and fit.py run by default. Local PCA normals, a 7.5 mm final voxel grid, room-specific opening masks, orthogonal wall regularization and component filtering produce the clean survey. Geometry is specific to the reviewed Room 13 drawing. H and M are column transforms. merged_index.npy traces cleaned vertices to merged rows. The viewer toggles retained points before/after correction.
4. monitor.py uses the CLEAN points for the default face analysis and also evaluates the merged coordinates at 100 mm. The prior hash-pinned analysis is available via monitor.py CASE --out RAW for legacy comparisons only. Design constraints create positive bias, and changes reflect filtering too. Each inward principal box face uses an area-weighted grid up to 50 mm. The two parts share one video. The method cannot infer hidden layers or distinguish adjacent surfaces.
5. The default visual pass replays supplied, hash-checked image reviews with manually associated activity IDs. To classify each unique frame afresh, append --ollama MODEL using an installed local vision model on port 11434. Inference is whole-frame, not pose-based localization. Missing or conflicting labels abstain. A provisional screening value uses 100 mm clean coverage only for block walls or ribbed decking with at least two agreeing frames. It is not a validated quantity. Neither inpainted views nor hidden BIM material labels are sent to the model.
6. Dashboard.html shows images, explanations, geometric comparisons and the schedule. The scenario is unapproved. Room13_R8_Screening.xml adds Number4 for provisional evidence only. Blank numeric values may display as zero in Project. Use activities.csv for missingness. Save a dated review in the dashboard and run the following command to write Number3 in a new copy. No changes are made to baseline dates or duration progress.

```sh
python pipeline/r8/review.py /path/to/case review.json reviewed.xml
```

The audit ZIP includes both transforms, unprojected merged cloud, index map, reports and a dashboard. Keep it private. The original DA3 notebook, images and IFC are not redistributed. The local model and desktop MS Project import require separate verification.

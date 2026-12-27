# R8 | Room 13 offline monitoring
Post-processing experiment for the registered DA3 room survey. Runs separately from the main pipeline. No Colab, GPU, network or model download at inference time. The private site data and reviewed percentages are deliberately excluded.

Use Python 3.12. Run from this directory with the extracted case directory as the first argument.

```sh
python -m pip install -r requirements.txt
python test_monitor.py
python monitor.py /path/to/case --out results
# Open results/Dashboard.html locally. Save dated human review from the browser.
python review.py /path/to/case R8-2026-10-13.json reviewed.xml
```

The case consists of Room13_R8_Merged_m.ply, Room13_DXF.ifc, solids.json (axis-aligned BIM box export in metres), mapping.csv, schedule.csv and Room13_R3.xml. This frozen case checks the survey checksum, IFC identifiers, activity coverage, MSP Text1/Text2, Number1, dates and predecessors. The schedule uses exclusive finish dates in CSV and inclusive finishes in XML. Its scenario weights are unapproved.

The scan is the aligned union before design projection. Its first 1,759,713 vertices are part 1. Sample the principal inward face of each box at intervals up to 50 mm. Aggregate by represented face area, including sub-boxes. Find the nearest point separately in each part. Report union coverage at 50/100/150 mm and intersection at 100 mm. Parts are from one video, not independent surveys. No visibility correction or occlusion model. Neighbouring, internal and overlapping surfaces can receive support from the same observation. This metric is neither installed quantity nor material recognition. The corrected visualisation is excluded.

The dashboard calculates calendar-linear plan and bounds for unknown human assessments. Number3 in a new MSP XML stores reviewed physical percentages. Missing entries are omitted. MSP can display omitted numeric fields as zero, so retain the dated JSON as the authority for unknowns. Duration progress and baseline are untouched. XML structure tested locally. Desktop import requires verification.

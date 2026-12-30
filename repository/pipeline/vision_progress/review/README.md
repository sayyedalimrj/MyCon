# MyCON R4 + R5 — evidence review
Keep the adjacent geometry/published tables for the R5 view. Run from this directory on Python 3.12. The included compressed table contains component-scale statistics, not source scans. The planning example is a proposed room baseline, not a certified update.
```sh
python study/evaluate.py
python study/paired.py
python study/schedule.py
python -m unittest discover -s study
cd ui
npm ci
python prepare.py  # optionally append path to R4's local ui/inputs.json for private 3D views
python build.py
python testui.py  # local Chromium, see executable_path
```
For the optional descriptor experiment install labels-requirements.txt and run study/labels.py with the local R2 replay directory. The supplied 31-run aggregates allow a build without frames. R4 tests cover 5,002 observations, 26 scans, paired thresholds, same-size review, preservation of schedule fields and field checks. Optical support is recorded in Number3. Legacy supervised/manual approval exports are separate. Missing evidence is unknown. The field template requires independent signed quantities at two dates. Never infer payment from this demo.
 
## Attribution
The derived observation table (per-element coverage over 7 radii, design span, reference indicators) and scans index use [RefSite3D V1](https://doi.org/10.5281/zenodo.20285732) by Fahrendholz-Heiermann, Wu, Zöcklein & Brell-Cokcan and [IoC3D V1](https://doi.org/10.5281/zenodo.20386114) by Fahrendholz-Heiermann, Adams, Wildemann, Kirner & Brell-Cokcan, RWTH Aachen, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [R3](../external/README.md) for source preparation. The scans were already registered. All stage pairs increase. Abstention on 6/14 hides no measured decrease, but does not demonstrate generalization to delays.

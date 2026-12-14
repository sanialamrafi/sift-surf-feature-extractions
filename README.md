# Feature Point Extraction: SIFT, SURF, AKAZE, and ORB

This project compares four feature detectors and descriptors on image rotation, scale, perspective, and Gaussian noise. It reports equal-pool matching precision, repeatability above chance, timings, and parameter sweeps.

## Project contents
- Python experiment and report-generation code
- Dependency list
- CSV/JSON measurements in `results/`
- Figures generated from the experiment in `results/`

## Run
```powershell
python -m pip install -r requirements.txt
python lab3_fixes.py
python build_report.py
```

SURF uses Mahotas because the installed OpenCV build does not provide its non-free SURF operator. See the experiment summary and results for implementation details.
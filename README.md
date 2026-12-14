# Lab 3: Feature Point Extraction

A computer vision experiment comparing SIFT, Mahotas SURF, AKAZE, and ORB feature detection and matching across rotation, scale, perspective, and image noise.

## Contents
- Editable DOCX report and PDF report
- Experiment and report-generation Python scripts
- Approved cat and museum scene images used in the experiment
- Reproducibility requirements
- Raw result tables and summary JSON
- Keypoint, correspondence, comparison, and parameter-sweep figures

## Run
```powershell
python -m pip install -r requirements.txt
python lab3_fixes.py
python build_report.py
```

The sweep results isolate rotation, scale, Gaussian noise, and perspective strength. Descriptor comparisons use equal-sized feature pools. Repeatability reports observed and random-shift chance estimates.

SURF is provided by Mahotas because this OpenCV build does not expose the non-free `xfeatures2d.SURF` implementation. Results and timing should be interpreted as implementation-specific.

See [the report](Lab3_Feature_Point_Extraction_Rafi_Alam.pdf) and [experiment summary](results/experiment_summary.json).
# Automated Concrete Crack Detection and Damage Area Measurement

## CSE281 — Digital Image Processing

### Project Overview

This project aims to detect cracks in concrete surfaces and measure their percentage area using classical Digital Image Processing techniques.

The project does not use machine learning, deep learning, neural networks or pretrained models.

## Dataset

Source: Concrete Crack Segmentation Dataset
https://github.com/hanyzead123/Image_Hany


https://data.mendeley.com/datasets/jwsn7tfbrp/1

| Property | Value |
|---|---:|
| Original RGB images | 445 |
| Available ground-truth masks | 458 |
| Valid image-mask pairs | 445 |
| Excluded unmatched masks | 13 |
| Development images | 311 |
| Held-out test images | 134 |
| Random seed | 42 |
| Overlapping image IDs | 0 |

The original dataset is not included in this repository.

Download the dataset and place the RGB images in `data/raw/images/` and the BW masks in `data/raw/masks/`.

## Technologies

- Python 3.13.5
- NumPy
- OpenCV
- SciPy
- Scikit-image
- Pandas
- Matplotlib
- Jupyter Notebook
- Pytest

## Milestone 2 — Image Analysis and Baselines

Completed experiments:

- Dataset validation and pairing.
- Fixed development and test split.
- Statistical image analysis.
- Histogram analysis.
- Fourier spectrum analysis.
- Spatial resolution analysis.
- Gray-level resolution analysis.
- Gaussian noise analysis.
- Salt-and-pepper noise analysis.
- Ground-truth visualization.
- Baseline segmentation and evaluation.
- Preliminary failure analysis.

## Baseline Results

Results obtained using the 311 development images.

| Metric | Fixed Threshold | Otsu + Opening |
|---|---:|---:|
| Mean IoU | 0.439594 | 0.065591 |
| Mean Dice | 0.581031 | 0.099723 |
| Mean Precision | 0.683749 | 0.083453 |
| Mean Recall | 0.620702 | 0.887279 |
| Mean Area Error (percentage points) | 3.534958 | 40.127597 |
| Mean Pipeline Time (seconds) | 0.007616 | 0.013008 |

The fixed-threshold baseline achieved better overall segmentation performance. The Otsu baseline demonstrated high recall but excessive false-positive predictions.

## Evaluation Metrics

- Intersection over Union (primary metric)
- Dice coefficient
- Precision
- Recall
- Mean Squared Error
- Peak Signal-to-Noise Ratio
- Crack area percentage
- Absolute area error
- Processing time

## Installation

Create a virtual environment using Python 3.13:

`py -3.13 -m venv .venv`

Activate the environment:

`.\.venv\Scripts\Activate.ps1`

Install dependencies:

`python -m pip install -r requirements.txt`

## Running the Project

Prepare the dataset if the processed manifests do not already exist:

`python -m src.data`

Run unit tests:

`python -m pytest tests -v`

Generate image analysis:

`python -m src.analysis`

Evaluate baseline methods:

`python -m src.evaluate_baselines --author "Hany Ziad Abdelaal"`

Open Jupyter Notebook:

`python -m jupyter notebook`

Open `notebooks/01_image_analysis.ipynb` to inspect the experimental results.

## Implementation Verification

All 23 existing unit tests passed successfully.

## Reproducibility

The dataset split uses a fixed random seed of 42. Development and test image IDs are disjoint.

The held-out test set is reserved for final evaluation and must not be used for parameter selection.

Experimental results are stored in `experiments/results/`, generated figures in `experiments/figures/`, and experiment records in `experiments/experiment_log.csv`.

## Next Milestone

Milestone 3 will implement three classical image-processing pipelines using spatial enhancement, restoration, frequency-domain filtering, segmentation, morphological operations and connected component analysis.

The initial objective is to outperform the fixed-threshold baseline while maintaining reasonable computational cost.




## Milestone 3 - Classical Processing Pipelines

Implemented modules:

- Spatial enhancement
- Noise restoration
- Frequency-domain filtering
- Segmentation and edge detection
- Morphological processing
- Connected component analysis
- Crack measurement
- Three complete processing pipelines
- Development-set evaluation
- Numerical verification

### Run Tests

```bash
python -m pytest tests -q
```

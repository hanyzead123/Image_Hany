

\# Milestone 3: Complete Pipeline Designs



\## Objective



Compare three classical digital image processing

pipelines for concrete crack segmentation and measurement.



No machine learning or neural networks are used.



\## Pipeline A



Raw grayscale image

&#x20;   -> Resize

&#x20;   -> Gaussian smoothing

&#x20;   -> Fixed thresholding

&#x20;   -> Restore original resolution

&#x20;   -> Crack measurement



Gaussian smoothing reduces local noise before

global thresholding.



\## Pipeline B



Raw grayscale image

&#x20;   -> Resize

&#x20;   -> Median filtering

&#x20;   -> Percentile contrast stretching

&#x20;   -> Adaptive mean thresholding

&#x20;   -> Restore original resolution

&#x20;   -> Crack measurement



Median filtering reduces impulsive noise.



Adaptive thresholding addresses local illumination

variation.



\## Pipeline C



Raw grayscale image

&#x20;   -> Resize

&#x20;   -> Median filtering

&#x20;   -> Gaussian frequency-domain low-pass filtering

&#x20;   -> Region segmentation and Canny edge detection

&#x20;   -> Edge linking

&#x20;   -> Dark-pixel-constrained region and edge fusion

&#x20;   -> Morphological refinement

&#x20;   -> Restore original resolution

&#x20;   -> Crack measurement



The region branch uses the median-filtered image.



The edge branch uses the frequency-filtered image.



The fusion stage restricts additional edge detections

to relatively dark image regions.



Morphological refinement connects fragments, removes

small objects and fills small holes.



\## Stage Data Specifications



| Stage | Data Type | Range |

|---|---|---|

| Raw grayscale | uint8 | 0-255 |

| Resized grayscale | uint8 | 0-255 |

| Enhanced grayscale | uint8 | 0-255 |

| Fourier spectrum | complex128 | Complex |

| Inverse transform | float64 | Real response |

| Filtered image | uint8 | 0-255 |

| Segmentation | uint8 | 0-1 |

| Morphology | uint8 | 0-1 |

| Final mask | uint8 | 0-1 |

| Component labels | int32 | Nonnegative IDs |

| Measurements | Numeric | Pixels and percentages |



\## Evaluation



All five methods are compared:



\- Baseline 1.

\- Baseline 2.

\- Pipeline A.

\- Pipeline B.

\- Pipeline C.



The primary metric is Intersection over Union.



Secondary metrics include Dice, precision, recall,

area error and processing time.



The development dataset is used for preliminary

comparison and configuration selection.



The test dataset remains reserved until Milestone 4.



\## Experimental Results



See:



&#x20;   experiments/results/milestone3/pipelines/pipeline\_summary.csv



The pipeline with the highest development IoU is not

automatically the final pipeline.



Additional tuning, ablation and robustness experiments

are required before the final configuration is frozen.

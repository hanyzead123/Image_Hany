

\# Milestone 3 - Segmentation and Edge Detection



\## 1. Objective



The objective of this stage is to separate concrete cracks

from the surrounding background using classical digital

image processing techniques.



No machine learning or deep learning methods are used.



\## 2. Input and Output Specifications



Input:

\- Grayscale image.

\- Data type: uint8.

\- Intensity range: 0 to 255.

\- Maximum processing dimension: 1024 pixels.



Output:

\- Binary segmentation or response mask.

\- Data type: uint8.

\- Background: 0.

\- Foreground: 1.



Derivative responses are stored as signed float64 arrays

to preserve negative responses.



Predicted masks are resized to the original ground truth

dimensions using nearest-neighbor interpolation.



\## 3. Implemented Methods



\### Global Thresholding



1\. Fixed thresholding.

2\. Otsu thresholding.

3\. Iterative thresholding.



\### Local Thresholding



4\. Adaptive mean thresholding.

5\. Adaptive Gaussian thresholding.

6\. Local standard deviation thresholding.



\### Gradient Operators



7\. Roberts.

8\. Prewitt.

9\. Sobel.



\### Second-Order Derivatives



10\. Laplacian.

11\. Laplacian of Gaussian.



\### Additional Detection Methods



12\. Canny edge detection.

13\. Point detection.

14\. Directional line detection.



Morphological closing is also evaluated for edge linking.



\## 4. Manual Fixed Threshold Calculation



Input image:



&#x20;   10  20  30

&#x20;   40  50  60

&#x20;   70  80  90



Threshold = 50.



Pixels with intensity less than or equal to the threshold

are classified as foreground.



Expected output:



&#x20;   1  1  1

&#x20;   1  1  0

&#x20;   0  0  0



The NumPy implementation is compared against OpenCV

inverse binary thresholding.



\## 5. Manual Otsu Threshold Calculation



Input image:



&#x20;    20   20   20

&#x20;    20  200  200

&#x20;   200  200  200



Class probabilities:



&#x20;   w0 = 4 / 9

&#x20;   w1 = 5 / 9



Class means:



&#x20;   mu0 = 20

&#x20;   mu1 = 200



Between-class variance:



&#x20;   variance = w0 \* w1 \* (mu0 - mu1)^2

&#x20;            = (4/9) \* (5/9) \* (20 - 200)^2

&#x20;            = 8000



Thresholds from 20 to 199 produce the same class

separation.



The implementation selects the first maximizing threshold.



Expected threshold = 20.



Expected mask:



&#x20;   1  1  1

&#x20;   1  0  0

&#x20;   0  0  0



\## 6. Manual Iterative Threshold Calculation



Input image:



&#x20;   10  20  30

&#x20;   40  50  60

&#x20;   70  80  90



Initial threshold:



&#x20;   T0 = (10 + 90) / 2

&#x20;      = 50



Lower class:



&#x20;   \[10, 20, 30, 40, 50]



Lower class mean:



&#x20;   mu1 = 150 / 5

&#x20;       = 30



Upper class:



&#x20;   \[60, 70, 80, 90]



Upper class mean:



&#x20;   mu2 = 300 / 4

&#x20;       = 75



Updated threshold:



&#x20;   T1 = (30 + 75) / 2

&#x20;      = 52.5



The class memberships remain unchanged in the next

iteration.



&#x20;   T2 = 52.5



Convergence difference:



&#x20;   abs(T2 - T1) = 0



Expected final threshold = 52.5.



The original unit test incorrectly expected 55.

The expected value was corrected after manual verification.



No algorithm change or tolerance relaxation was required.



\## 7. Manual Adaptive Mean Calculation



Input image:



&#x20;   100  100  100

&#x20;   100   20  100

&#x20;   100  100  100



Block size = 3.

C = 10.



Neighborhood mean:



&#x20;   mean = (8 \* 100 + 20) / 9

&#x20;        = 91.1111



The OpenCV-compatible integer mean is 91.



Local threshold:



&#x20;   T = 91 - 10

&#x20;     = 81



The center pixel has intensity 20.



Since 20 <= 81, the center is classified as foreground.



Expected mask:



&#x20;   0  0  0

&#x20;   0  1  0

&#x20;   0  0  0



The NumPy implementation uses integral images for

efficient neighborhood sum calculations.



Replicated borders are used to match OpenCV adaptive

thresholding behavior.



\## 8. Manual Spatial Correlation



Input patch:



&#x20;   10  20  30

&#x20;   40  50  60

&#x20;   70  80  90



Kernel:



&#x20;   1  1  1

&#x20;   1  1  1

&#x20;   1  1  1



Center response:



&#x20;   R = 10 + 20 + 30

&#x20;     + 40 + 50 + 60

&#x20;     + 70 + 80 + 90



&#x20;   R = 450



The NumPy implementation uses sliding windows and

elementwise kernel multiplication.



Reflect-101 border handling is used for comparison

with OpenCV spatial correlation.



\## 9. Manual Roberts Calculation



Input patch:



&#x20;   10  20  30

&#x20;   40  50  60

&#x20;   70  80  90



Roberts X kernel:



&#x20;    1   0

&#x20;    0  -1



Roberts Y kernel:



&#x20;    0   1

&#x20;   -1   0



Using the implemented kernel anchor, the neighborhood

for the tested center is:



&#x20;   10  20

&#x20;   40  50



Gradient components:



&#x20;   Gx = 10 - 50 = -40

&#x20;   Gy = 20 - 40 = -20



Gradient magnitude:



&#x20;   G = sqrt(Gx^2 + Gy^2)

&#x20;     = sqrt(2000)

&#x20;     = 44.7214



\## 10. Manual Prewitt Calculation



Prewitt X kernel:



&#x20;   -1  0  1

&#x20;   -1  0  1

&#x20;   -1  0  1



Prewitt Y kernel:



&#x20;   -1  -1  -1

&#x20;    0   0   0

&#x20;    1   1   1



Using the same 3x3 input patch:



&#x20;   Gx = (30 + 60 + 90) - (10 + 40 + 70)

&#x20;      = 60



&#x20;   Gy = (70 + 80 + 90) - (10 + 20 + 30)

&#x20;      = 180



&#x20;   G = sqrt(60^2 + 180^2)

&#x20;     = 189.7367



\## 11. Manual Sobel Calculation



Sobel X kernel:



&#x20;   -1  0  1

&#x20;   -2  0  2

&#x20;   -1  0  1



Sobel Y kernel:



&#x20;   -1  -2  -1

&#x20;    0   0   0

&#x20;    1   2   1



Using the same input patch:



&#x20;   Gx = -10 + 30 - 80 + 120 - 70 + 90

&#x20;      = 80



&#x20;   Gy = -10 - 40 - 30 + 70 + 160 + 90

&#x20;      = 240



&#x20;   G = sqrt(80^2 + 240^2)

&#x20;     = 252.9822



Gradient magnitudes cannot be compared directly between

operators without considering their different scales.



\## 12. Manual Laplacian Calculation



Input image:



&#x20;   10   10   10

&#x20;   10  100   10

&#x20;   10   10   10



Laplacian kernel:



&#x20;   0   1   0

&#x20;   1  -4   1

&#x20;   0   1   0



Center response:



&#x20;   R = 10 + 10 - 4\*100 + 10 + 10

&#x20;     = -360



Signed floating-point storage prevents the negative

response from being lost.



\## 13. Laplacian of Gaussian



The image is first smoothed using a Gaussian filter.



The Laplacian operator is then applied to the smoothed

image.



Significant zero crossings are used to detect edges.



Preliminary settings:



\- Gaussian kernel size: 5.

\- Sigma: 1.0.

\- Minimum zero-crossing difference: 10.



\## 14. Canny Edge Detection



Canny edge detection includes:



1\. Gaussian smoothing.

2\. Gradient calculation.

3\. Non-maximum suppression.

4\. Double thresholding.

5\. Edge tracking by hysteresis.



Preliminary settings:



\- Gaussian kernel size: 3.

\- Gaussian sigma: 1.0.

\- Low threshold: 50.

\- High threshold: 150.

\- L2 gradient magnitude.



Canny detects boundaries rather than complete crack

regions. Additional processing may be required.



\## 15. Manual Point Detection



Input image:



&#x20;   10   10   10

&#x20;   10  100   10

&#x20;   10   10   10



Point detection kernel:



&#x20;   -1  -1  -1

&#x20;   -1   8  -1

&#x20;   -1  -1  -1



Center response:



&#x20;   R = 8\*100 - 8\*10

&#x20;     = 720



The absolute response is compared against a threshold

to identify strong local intensity changes.



\## 16. Manual Directional Line Detection



Input image containing a dark horizontal line:



&#x20;   200  200  200

&#x20;    40   40   40

&#x20;   200  200  200



Horizontal line kernel:



&#x20;   -1  -1  -1

&#x20;    2   2   2

&#x20;   -1  -1  -1



Center response:



&#x20;   R = -3\*200 + 6\*40 - 3\*200

&#x20;     = -960



A negative response indicates a dark line aligned

with this kernel.



Four orientations are implemented:



\- Horizontal.

\- Vertical.

\- 45 degrees.

\- 135 degrees.



The strongest dark-line response is used for detection.



\## 17. Experimental Dataset



Ten images were selected exclusively from the fixed

development dataset.



Image identifiers:



\- 109

\- 525

\- 025

\- 087

\- 094

\- 275

\- 566

\- 205

\- 466

\- 120



Images 025, 109 and 525 were retained from previous

frequency-domain experiments.



Seven additional images were sampled using seed 42.



The final test dataset was not used for these experiments.



\## 18. Experiment Design



Four preprocessing approaches were evaluated:



1\. Original grayscale.

2\. Gaussian smoothing.

3\. Median filtering.

4\. Illumination correction followed by CLAHE.



Fourteen segmentation methods were evaluated for each

preprocessing approach.



Main segmentation evaluations:



&#x20;   10 images \* 14 methods \* 4 preprocessing methods

&#x20;   = 560 evaluations



Additional experiments:



\- Threshold sensitivity: 200 evaluations.

\- Edge linking: 120 evaluations.

\- NumPy/OpenCV verification: 190 comparisons.



Total:



&#x20;   560 + 200 + 120 + 190 = 1070



\## 19. Evaluation Metrics



Primary metric:



\- Intersection over Union (IoU).



Secondary metrics:



\- Dice coefficient.

\- Precision.

\- Recall.

\- Crack area error in percentage points.

\- Processing time.



Metrics are calculated against the original-resolution

ground truth masks.



Processing time in the main segmentation comparison

excludes preprocessing, loading, resizing and metric

calculation.



\## 20. Segmentation Results



| Preprocessing | Method | Mean IoU |

|---|---|---:|

| Gaussian | Fixed | 0.477431 |

| Median | Fixed | 0.464408 |

| Original | Fixed | 0.452097 |

| Median | Canny | 0.253574 |

| Gaussian | Canny | 0.251994 |

| Median | Points | 0.240185 |

| Gaussian | Adaptive Gaussian | 0.217573 |

| Original | Canny | 0.216827 |

| Median | Adaptive Gaussian | 0.209939 |

| Gaussian | Adaptive Mean | 0.200874 |

| Illumination + CLAHE | Fixed | 0.199046 |



The best preliminary configuration is Gaussian smoothing

followed by fixed thresholding.



Best configuration metrics:



| Metric | Value |

|---|---:|

| Mean IoU | 0.477431 |

| Mean Dice | 0.628599 |

| Mean Precision | 0.816900 |

| Mean Recall | 0.583879 |

| Mean Segmentation Time | 0.000881 s |



Relative IoU improvement compared with the original

grayscale fixed-threshold configuration:



&#x20;   (0.477431 - 0.452097) / 0.452097 \* 100

&#x20;   = approximately 5.60 percent



The relatively high precision and lower recall indicate

that additional crack pixels still need to be recovered.



\## 21. Fixed Threshold Sensitivity



| Threshold | Mean IoU |

|---:|---:|

| 90 | 0.332522 |

| 110 | 0.412894 |

| 127 | 0.452097 |

| 145 | 0.296446 |

| 165 | 0.080746 |



Threshold 127 achieved the highest mean IoU among

the tested values on original grayscale images.



Higher thresholds may incorrectly include background

pixels, while lower thresholds may miss faint cracks.



\## 22. Adaptive Threshold Sensitivity



| C | Adaptive Mean IoU | Adaptive Gaussian IoU |

|---:|---:|---:|

| 5 | 0.057232 | 0.059783 |

| 10 | 0.137900 | 0.138887 |

| 15 | 0.211476 | 0.208974 |

| 20 | 0.280909 | 0.273001 |



Increasing C improved both adaptive methods throughout

the tested range.



Additional values should be investigated during

development-set optimization.



\### Adaptive Gaussian Block Size



| Block Size | Mean IoU |

|---:|---:|

| 15 | 0.138096 |

| 31 | 0.138887 |

| 51 | 0.139612 |



Changing the block size had a relatively small effect

at C = 10.



\## 23. Sobel Percentile Sensitivity



| Percentile | Mean IoU |

|---:|---:|

| 80 | 0.043487 |

| 90 | 0.079571 |

| 95 | 0.140971 |

| 98 | 0.272587 |



Selecting stronger gradient responses improved IoU.



The result suggests that weaker responses frequently

represent background texture rather than actual cracks.



\## 24. Edge Linking Results



Morphological closing was applied to Sobel, Canny and

directional line detection masks.



| Kernel Size | Canny IoU | Sobel IoU | Lines IoU |

|---:|---:|---:|---:|

| None | 0.216827 | 0.079571 | 0.062316 |

| 3 | 0.296324 | 0.074122 | 0.064790 |

| 5 | 0.381595 | 0.060157 | 0.047241 |

| 7 | 0.399773 | 0.046537 | 0.034542 |



Canny achieved its best tested result with a 7x7

closing kernel.



Relative improvement:



&#x20;   (0.399773 - 0.216827) / 0.216827 \* 100

&#x20;   = approximately 84.37 percent



Larger closing kernels did not improve every method.



For Sobel and directional line detection, larger

kernels can connect unwanted background responses.



\## 25. NumPy and OpenCV Verification



A total of 190 numerical comparisons were performed.



Nineteen quantities were compared across ten images.



Verified quantities:



\- Fixed threshold mask.

\- Otsu threshold value.

\- Otsu mask.

\- Adaptive mean mask.

\- Roberts Gx, Gy and magnitude.

\- Prewitt Gx, Gy and magnitude.

\- Sobel Gx, Gy and magnitude.

\- Laplacian response.

\- Point detection response.

\- Horizontal line response.

\- Vertical line response.

\- 45-degree line response.

\- 135-degree line response.



Maximum reported absolute difference: 0.0.



Verification failures: 0.



All comparisons passed on the selected inputs.



\## 26. Unit Testing



Segmentation unit tests: 98 passed.



Total project unit tests: 222 passed.



The tests cover:



\- Manual calculations.

\- NumPy/OpenCV comparisons.

\- Synthetic crack segmentation.

\- Constant images.

\- Invalid inputs.

\- Binary output validation.

\- Edge linking.

\- Gradient responses.



The six region segmentation methods achieved perfect

IoU on the simple synthetic crack test.



This does not imply perfect accuracy on real images.



\## 27. Generated Outputs



Results directory:



&#x20;   experiments/results/milestone3/segmentation/



Generated CSV files:



\- selected\_images.csv

\- segmentation\_results.csv

\- segmentation\_summary.csv

\- segmentation\_verification.csv

\- verification\_summary.csv

\- threshold\_results.csv

\- threshold\_summary.csv

\- edge\_linking\_results.csv

\- edge\_linking\_summary.csv



Figures directory:



&#x20;   experiments/figures/milestone3/segmentation/



Total generated figures: 21.



Total experiment runtime: 312.59 seconds.



\## 28. Reproduction



Run the segmentation unit tests:



&#x20;   python -m pytest tests/test\_segmentation.py -q



Run all project unit tests:



&#x20;   python -m pytest tests -q



Run the segmentation experiments:



&#x20;   python -m src.compare\_segmentation --author "Hany Ziad Abdelaal" --count 10



\## 29. Limitations



\- Only ten development images were evaluated.

\- The final test dataset remains reserved.

\- Threshold values are preliminary.

\- Resizing may remove very fine crack details.

\- Edge maps do not necessarily represent complete

&#x20; crack regions.

\- Concrete texture can produce false-positive responses.

\- Uneven illumination can affect global thresholding.

\- Segmentation timings exclude preprocessing.

\- Physical crack dimensions cannot be estimated without

&#x20; spatial calibration.

\- Numerical equivalence does not establish segmentation

&#x20; accuracy or generalization.

\- The generated figures require visual inspection.



\## 30. Implications for Pipeline Integration



Promising candidates include:



Pipeline A:

\- Gaussian smoothing.

\- Fixed thresholding.

\- Crack area measurement.



Pipeline B:

\- Noise removal.

\- Adaptive thresholding.

\- Morphological refinement.



Pipeline C:

\- Enhanced segmentation.

\- Edge-assisted crack recovery.

\- Morphological refinement.

\- Connected component analysis.

\- Crack area measurement.



These are preliminary candidates rather than finalized

pipeline designs.



The final configurations will be selected using

development-set experiments.



The final test dataset will only be evaluated after

the pipeline configurations are frozen.


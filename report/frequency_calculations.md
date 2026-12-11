

\# Milestone 3 - Frequency-Domain Processing



\## 1. Objective



The objective is to investigate classical frequency-domain

processing techniques for concrete crack detection.



The experiments evaluate noise removal, preservation of crack

structures, ringing artifacts, reconstruction accuracy and

computational efficiency.



No machine learning or neural networks are used.



\## 2. Discrete Fourier Transform



The two-dimensional DFT converts an image from the spatial

domain into the frequency domain.



For an image f(x,y) with dimensions M x N:



F(u,v) = sum\_x sum\_y f(x,y) \*

&#x20;        exp(-j \* 2\*pi \* (u\*x/M + v\*y/N))



where:



\- f(x,y): spatial-domain pixel intensity.

\- F(u,v): complex frequency coefficient.

\- M and N: image dimensions.

\- u and v: frequency coordinates.

\- j: imaginary unit.



Low frequencies represent slowly varying intensity regions.



High frequencies represent edges, fine details, texture

and potentially noise.



\## 3. Inverse Discrete Fourier Transform



The inverse transform reconstructs the spatial-domain image.



f(x,y) = (1/(M\*N)) \* sum\_u sum\_v F(u,v) \*

&#x20;        exp(j \* 2\*pi \* (u\*x/M + v\*y/N))



The direct implementations use Fourier matrices.



The production implementations use NumPy FFT for efficiency.



OpenCV DFT and IDFT are used as reference implementations.



\## 4. Manual DFT Calculation



Consider the following 3 x 3 image:



&#x20;   1  2  3

&#x20;   4  5  6

&#x20;   7  8  9



The DC component is the sum of all pixel intensities.



F(0,0) = 1+2+3+4+5+6+7+8+9



F(0,0) = 45



For F(0,1), the column sums are:



&#x20;   Column 0 = 12

&#x20;   Column 1 = 15

&#x20;   Column 2 = 18



Using the Fourier coefficients:



&#x20;   exp(-j\*2\*pi/3) = -0.5 - j\*sqrt(3)/2



&#x20;   exp(-j\*4\*pi/3) = -0.5 + j\*sqrt(3)/2



Therefore:



&#x20;   F(0,1) = 12

&#x20;            + 15\*(-0.5-j\*sqrt(3)/2)

&#x20;            + 18\*(-0.5+j\*sqrt(3)/2)



&#x20;   F(0,1) = -4.5 + j\*2.598076211



The complete uncentered DFT is:



&#x20;   45              -4.5+2.598076211j  -4.5-2.598076211j

&#x20;   -13.5+7.794228634j       0                  0

&#x20;   -13.5-7.794228634j       0                  0



Applying the inverse DFT reconstructs the original image.



For example:



&#x20;   f(0,0) = sum of all frequency coefficients / 9



&#x20;   f(0,0) = (45 - 9 - 27) / 9



&#x20;   f(0,0) = 1



The manual results are verified by unit tests.



\## 5. Frequency Centering



FFT shift moves the DC component to the center of the

frequency spectrum.



The centered distance is:



D(u,v) = sqrt((u-floor(M/2))^2 + (v-floor(N/2))^2)



For a 3 x 3 spectrum, the distance matrix is:



&#x20;   sqrt(2)    1    sqrt(2)

&#x20;      1       0       1

&#x20;   sqrt(2)    1    sqrt(2)



The logarithmic magnitude spectrum is:



S(u,v) = log(1 + abs(F(u,v)))



Logarithmic scaling makes weak frequency components visible.



\## 6. Ideal Low-Pass Filter



The Ideal low-pass transfer function is:



H(u,v) = 1 when D(u,v) <= D0

H(u,v) = 0 when D(u,v) > D0



where D0 is the cutoff frequency.



For D0 = 1 and a 3 x 3 spectrum:



&#x20;   0  1  0

&#x20;   1  1  1

&#x20;   0  1  0



Advantages:



\- Simple implementation.

\- Exact frequency cutoff.



Disadvantages:



\- Abrupt frequency transition.

\- Significant ringing near sharp edges.

\- Potential loss of fine crack structures.



\## 7. Butterworth Low-Pass Filter



The Butterworth transfer function is:



H(u,v) = 1 / (1 + (D(u,v)/D0)^(2\*n))



where:



\- D0: cutoff frequency.

\- n: filter order.



For D0 = 1 and n = 2:



At the center:



&#x20;   H(0) = 1



At distance 1:



&#x20;   H(1) = 1/(1+1^4)

&#x20;        = 0.5



At distance sqrt(2):



&#x20;   H(sqrt(2)) = 1/(1+4)

&#x20;              = 0.2



The resulting transfer matrix is:



&#x20;   0.2  0.5  0.2

&#x20;   0.5  1.0  0.5

&#x20;   0.2  0.5  0.2



Advantages:



\- Adjustable frequency transition.

\- Less abrupt than the Ideal filter at low orders.



Disadvantages:



\- Requires cutoff and order selection.

\- Higher orders may increase ringing.



\## 8. Gaussian Low-Pass Filter



The Gaussian transfer function is:



H(u,v) = exp(-D(u,v)^2 / (2\*D0^2))



For D0 = 1:



At distance 0:



&#x20;   H(0) = 1



At distance 1:



&#x20;   H(1) = exp(-0.5)

&#x20;        = 0.60653066



At distance sqrt(2):



&#x20;   H(sqrt(2)) = exp(-1)

&#x20;              = 0.36787944



The resulting transfer matrix is:



&#x20;   0.36787944  0.60653066  0.36787944

&#x20;   0.60653066  1.00000000  0.60653066

&#x20;   0.36787944  0.60653066  0.36787944



Advantages:



\- Smooth frequency attenuation.

\- Minimal ringing in the tested step-edge experiment.



Disadvantages:



\- Small cutoff frequencies may blur thin cracks.

\- Frequency-domain implementation has computational overhead.



\## 9. High-Pass Filtering



A complementary high-pass filter is calculated using:



H\_HP(u,v) = 1 - H\_LP(u,v)



Therefore:



H\_HP(u,v) + H\_LP(u,v) = 1



For the Ideal filter with D0 = 1:



&#x20;   1  0  1

&#x20;   0  0  0

&#x20;   1  0  1



High-pass filtering suppresses low-frequency components

and extracts high-frequency details.



Signed high-pass outputs are retained as floating-point

values for reconstruction and sharpening.



For visualization only, an offset of 128 is added

before conversion to uint8.



\## 10. Frequency-Domain Filtering



The frequency-domain filtering operation is:



G(u,v) = H(u,v) \* F(u,v)



The processed image is:



g(x,y) = IDFT(G(u,v))



Reflection padding of 32 pixels is applied before filtering

to reduce boundary discontinuities.



After inverse transformation, the padding is removed.



The low-pass output is rounded and clipped to \[0,255]

before conversion to uint8.



\## 11. Frequency Sharpening



Frequency sharpening is implemented as:



g(x,y) = f(x,y) + alpha \* h(x,y)



where:



\- f(x,y): original image.

\- h(x,y): signed high-pass response.

\- alpha: sharpening strength.



The tested sharpening strength is alpha = 0.5.



Sharpening can enhance crack edges but may also enhance

background texture and noise.



\## 12. Evaluation Metrics



\### Mean Squared Error



MSE = sum((reference - restored)^2) / (M\*N)



Lower MSE indicates smaller pixel-level reconstruction error.



\### Peak Signal-to-Noise Ratio



PSNR = 10 \* log10(255^2 / MSE)



Higher PSNR indicates greater similarity to the reference.



\### Intersection over Union



IoU = intersection(predicted\_mask, ground\_truth)

&#x20;     / union(predicted\_mask, ground\_truth)



IoU measures the accuracy of crack segmentation.



Higher IoU is preferred.



The frequency experiments use a fixed dark-pixel threshold

of 127 to evaluate downstream segmentation.



Predicted masks are resized to the original ground-truth

dimensions using nearest-neighbor interpolation.



\## 13. Experimental Configuration



\- Dataset: concrete crack segmentation.

\- Development images: 025, 109 and 525.

\- Test images: not used.

\- Maximum processing dimension: 1024 pixels.

\- Random seed: 42.

\- Gaussian noise standard deviation: 15.

\- Salt-and-pepper corruption amount: 0.03.

\- Cutoff frequencies: 20, 40 and 80.

\- Butterworth orders: 1, 2 and 4.

\- Reflection padding: 32 pixels.

\- Sharpening strength: 0.5.

\- Fixed segmentation threshold: 127.



The cutoff values represent distances in the discrete

frequency grid, rather than physical frequencies in Hz.



\## 14. Numerical Verification Results



All 48 frequency-domain unit tests passed.



All 124 project unit tests passed.



Maximum observed numerical differences:



| Verification | Maximum error |

|---|---:|

| NumPy vs OpenCV DFT | 2.796392e-09 |

| NumPy vs OpenCV IDFT | 8.606903e-14 |

| Reconstruction absolute error | 5.684342e-14 |

| Reconstruction MSE | 3.419553e-30 |

| Reconstruction imaginary error | 3.702832e-14 |



The differences are consistent with floating-point

numerical precision.



\## 15. Gaussian Noise Results



| Method | Mean PSNR | Mean IoU |

|---|---:|---:|

| No filter | 24.607879 | 0.161285 |

| Spatial mean | 32.574971 | 0.467127 |

| Spatial Gaussian | 32.505887 | 0.462521 |

| Spatial median | 31.244745 | 0.436000 |

| Frequency Gaussian D0=80 | 33.553668 | 0.426563 |

| Frequency Butterworth D0=80 | 33.186427 | 0.412123 |

| Frequency Ideal D0=80 | 32.183102 | 0.406567 |



Frequency Gaussian filtering achieves the highest

mean PSNR among the tested methods.



Spatial mean filtering achieves the highest mean IoU.



This demonstrates that restoration quality and

segmentation quality are different objectives.



\## 16. Salt-and-Pepper Noise Results



| Method | Mean PSNR | Mean IoU |

|---|---:|---:|

| No filter | 20.766145 | 0.208817 |

| Spatial median | 39.500555 | 0.481293 |

| Frequency Gaussian D0=80 | 32.148738 | 0.415953 |

| Frequency Butterworth D0=80 | 32.043437 | 0.406198 |

| Frequency Ideal D0=80 | 31.129614 | 0.402660 |

| Spatial mean | 29.473788 | 0.320235 |

| Spatial Gaussian | 29.179750 | 0.266595 |



Spatial median filtering achieves the highest

mean PSNR and mean IoU.



Median filtering is therefore a strong candidate for

impulse-noise restoration.



\## 17. Cutoff Frequency Analysis



The following mean IoU values were measured under

Gaussian noise:



| Filter | D0=20 | D0=40 | D0=80 |

|---|---:|---:|---:|

| Ideal | 0.070673 | 0.187773 | 0.406567 |

| Butterworth | 0.083554 | 0.205516 | 0.412123 |

| Gaussian | 0.102398 | 0.235424 | 0.426563 |



Smaller cutoff frequencies remove more high-frequency

information and may destroy thin crack structures.



D0=80 is the strongest tested cutoff.



Higher cutoff values should be investigated during

Milestone 4.



\## 18. Butterworth Order Analysis



The cutoff frequency is fixed at D0=40.



| Order | Mean MSE | Mean PSNR | Mean IoU |

|---|---:|---:|---:|

| 1 | 56.769553 | 32.095217 | 0.221837 |

| 2 | 65.574121 | 31.494658 | 0.205516 |

| 4 | 70.834332 | 31.147965 | 0.195817 |



Order 1 provides the strongest tested performance

at this cutoff.



The result does not establish the optimal order at

other cutoff frequencies.



\## 19. High-Pass Sharpening Analysis



The unsharpened image achieves mean IoU of 0.477296.



The strongest tested sharpening configuration is

Butterworth high-pass filtering with D0=20.



Its mean IoU is 0.433130.



All tested sharpening configurations reduce IoU

relative to the unsharpened image.



Sharpening should therefore remain optional until

evaluated with improved segmentation methods.



\## 20. Ringing Analysis



A synthetic 256 x 256 step-edge image is used.



The left half has intensity 0.

The right half has intensity 255.



Overshoot = max(0, maximum\_output - 255)



Undershoot = max(0, -minimum\_output)



Total ringing = overshoot + undershoot



Measurements use raw floating-point values before

clipping.



| Filter | Overshoot | Undershoot | Total ringing |

|---|---:|---:|---:|

| Ideal | 22.592548 | 22.592548 | 45.185096 |

| Butterworth | 8.598919 | 8.598919 | 17.197839 |

| Gaussian | Approximately 0 | Approximately 0 | Approximately 0 |



Butterworth reduces ringing compared with Ideal filtering.



Gaussian produces negligible ringing in this experiment.



Ringing is relevant to crack detection because artificial

oscillations may create false crack-like structures.



\## 21. Computational Efficiency



Under Gaussian noise:



| Method | Mean processing time (seconds) |

|---|---:|

| Spatial mean | 0.000751 |

| Spatial Gaussian | 0.000419 |

| Spatial median | 0.000300 |

| Frequency Gaussian D0=80 | 0.124473 |

| Frequency Butterworth D0=80 | 0.251428 |

| Frequency Ideal D0=80 | 0.198269 |



Spatial filtering is substantially faster in the

current implementation.



Frequency filtering includes padding, transfer-function

generation, forward FFT and inverse FFT.



The measurements exclude image loading, metric calculation

and figure generation.



These timings are implementation- and hardware-dependent.



\## 22. Experimental Outputs



Generated results:



\- selected\_images.csv

\- fourier\_verification.csv

\- lowpass\_results.csv

\- lowpass\_summary.csv

\- highpass\_results.csv

\- highpass\_summary.csv

\- butterworth\_results.csv

\- butterworth\_summary.csv

\- ringing\_results.csv



Results directory:



experiments/results/milestone3/frequency/



Figures directory:



experiments/figures/milestone3/frequency/



Total generated figures: 23.



Total experimental evaluations: 123.



Total experiment runtime: 59.68 seconds.



\## 23. Limitations



\- Only three development images were evaluated.

\- Only one noise level per noise type was used.

\- Only one random seed was used.

\- Original images are not guaranteed to be noise-free.

\- IoU depends on the fixed threshold of 127.

\- Resizing may remove fine crack structures.

\- The tested cutoff values are not optimized.

\- Spatial and frequency filters were not matched for

&#x20; equivalent smoothing strength or boundary handling.

\- Results cannot establish generalization to the test set.



Broader development-set experiments and robustness

analysis will be conducted during Milestone 4.



\## 24. Implications for Pipeline Design



Based on the preliminary experiments:



\- Spatial mean and Gaussian filtering are candidates

&#x20; for Gaussian noise removal.

\- Median filtering is a candidate for impulse noise.

\- Frequency Gaussian filtering is a candidate when

&#x20; frequency-domain processing is beneficial.

\- Butterworth filtering remains a configurable alternative.

\- Ideal filtering is retained for experimental comparison.

\- Sharpening is optional rather than mandatory.

\- IoU is the primary metric for pipeline selection.



Final methods will be selected after integration with

segmentation and morphological processing.



The final test set remains untouched.




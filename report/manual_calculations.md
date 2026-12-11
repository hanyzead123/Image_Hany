\# Milestone 3 — Manual Mathematical Verification



\## 1. Negative Transformation



Input:



```

&#x20; 0   50  100

120  128  150

200  230  255

```



Formula: s = 255 − r



Expected output:



```

255  205  155

135  127  105

&#x20;55   25    0

```



\## 2. Gamma Transformation



For gamma = 2:



s = 255 × (r / 255)²



For r = 128:



s = 255 × (128 / 255)²



s ≈ 64.25



Rounded output = 64.



\## 3. Histogram Equalization



Input:



```

0  0  1

1  2  2

2  3  3

```



Histogram counts: \[2, 2, 3, 2]



Cumulative counts: \[2, 4, 7, 9]



Minimum nonzero cumulative count = 2.



Normalization denominator = 9 − 2 = 7.



Intensity mapping:



\- 0 → 0

\- 1 → 73

\- 2 → 182

\- 3 → 255



Expected output:



```

&#x20; 0    0   73

&#x20;73  182  182

182  255  255

```



\## 4. Arithmetic Mean Filter



Input neighborhood:



```

10  20  30

40  50  60

70  80  90

```



Sum = 450.



Number of pixels = 9.



Center output = 450 / 9 = 50.



\## 5. Median Filter



Input neighborhood:



```

10   20  30

40  255  60

70   80  90

```



Sorted values:



10, 20, 30, 40, 60, 70, 80, 90, 255.



The fifth value is 60.



Expected center output = 60.



\## 6. Maximum Filter



Using the same neighborhood:



Maximum = 255.



Expected center output = 255.



\## 7. Minimum Filter



Using the same neighborhood:



Minimum = 10.



Expected center output = 10.



\## 8. Midpoint Filter



Midpoint = (10 + 255) / 2 = 132.5.



The implementation uses NumPy rounding to the nearest even integer.



Expected center output = 132.



\## 9. Alpha-Trimmed Mean Filter



Trim parameter d = 2.



Remove the smallest and largest values.



Remaining values:



20, 30, 40, 60, 70, 80, 90.



Sum = 390.



Mean = 390 / 7 ≈ 55.71.



Expected center output = 56.



\## 10. Geometric Mean Filter



For a 3×3 neighborhood containing nine values of 50:



Geometric mean = (50⁹)^(1/9) = 50.



Expected center output = 50.



\## 11. Border Handling



NumPy reflection padding corresponds to OpenCV BORDER\_REFLECT\_101 and SciPy mirror mode.



The median filter explicitly applies reflection padding before calling the OpenCV implementation.



This ensures consistent neighborhood definitions during implementation verification.



\## 12. Verification Criteria



Exact array equality is used where appropriate.



A maximum absolute intensity difference of one is permitted for histogram equalization and mean filtering to accommodate implementation-dependent rounding.



All image differences must be calculated using a signed numeric type to prevent unsigned integer underflow.



Actual test results and maximum observed differences will be recorded after execution.


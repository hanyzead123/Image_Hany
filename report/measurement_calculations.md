

\# Crack Measurement: Manual Calculations



\## Crack Area



Consider a 5x5 binary mask:



&#x20;   0 0 0 0 0

&#x20;   0 1 1 0 0

&#x20;   0 1 1 0 0

&#x20;   0 0 0 0 0

&#x20;   0 0 0 0 0



Foreground pixels = 4.



Total pixels = 25.



Crack area = 4 pixels.



Crack percentage = 4 / 25 \* 100 = 16 percent.



\## Connected Components



The example contains one connected foreground component.



Using zero-based image coordinates:



&#x20;   x = 1

&#x20;   y = 1

&#x20;   width = 2

&#x20;   height = 2

&#x20;   area = 4



\## Skeleton Length



A horizontal skeleton containing five connected pixels

has four unit-length connections.



Estimated length = 4 pixels.



A diagonal skeleton containing five connected pixels

has four diagonal connections.



Estimated length = 4 \* sqrt(2) = 5.6569 pixels.



\## Width Estimation



The Euclidean distance transform measures distance

from foreground pixels to the nearest background pixel.



The implemented approximate local width is:



&#x20;   width = max(1, 2 \* distance - 1)



For a centered pixel in a three-pixel-wide straight crack:



&#x20;   distance = 2

&#x20;   width = 2 \* 2 - 1 = 3 pixels



This is a digital approximation, not a calibrated

physical measurement.



\## Experimental Coverage Categories



&#x20;   None: 0 percent

&#x20;   Trace: below 0.1 percent

&#x20;   Low: 0.1 to below 1 percent

&#x20;   Moderate: 1 to below 5 percent

&#x20;   High: 5 percent or greater



These thresholds are demonstration settings and

do not represent engineering safety classifications.



\## Limitations



Connected components are not necessarily distinct

physical cracks.



Skeleton length is sensitive to branching, noise

and digital connectivity.



Width estimation is sensitive to segmentation errors

and pixel resolution.



Physical crack dimensions require spatial calibration.



The system is not a replacement for professional

structural inspection.

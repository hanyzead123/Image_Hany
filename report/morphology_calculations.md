

\# Morphology: Manual Calculations



\## Input and Output



Binary uint8 masks are used throughout.

Background is represented by 0 and foreground by 1.



Morphological operations use zero padding.

The structuring elements are rectangular, elliptical,

or cross-shaped.



\## Erosion



Input:



&#x20;   0 0 0 0 0

&#x20;   0 1 1 1 0

&#x20;   0 1 1 1 0

&#x20;   0 1 1 1 0

&#x20;   0 0 0 0 0



Structuring element:



&#x20;   1 1 1

&#x20;   1 1 1

&#x20;   1 1 1



Erosion requires all selected neighborhood pixels

to be foreground.



Expected output:



&#x20;   0 0 0 0 0

&#x20;   0 0 0 0 0

&#x20;   0 0 1 0 0

&#x20;   0 0 0 0 0

&#x20;   0 0 0 0 0



Foreground area changes from 9 to 1 pixel.



\## Dilation



Dilation requires at least one selected neighborhood

pixel to be foreground.



Using the same input and structuring element:



&#x20;   1 1 1 1 1

&#x20;   1 1 1 1 1

&#x20;   1 1 1 1 1

&#x20;   1 1 1 1 1

&#x20;   1 1 1 1 1



Foreground area changes from 9 to 25 pixels.



\## Opening



Opening is erosion followed by dilation.



It removes isolated foreground pixels but may also

remove thin cracks.



\## Closing



Closing is dilation followed by erosion.



It can connect fragmented crack regions and close

small gaps.



\## Boundary Extraction



Boundary = Original mask - Eroded mask.



For the previous square:



&#x20;   9 - 1 = 8 boundary pixels.



\## Morphological Gradient



Gradient = Dilated mask - Eroded mask.



For the previous square:



&#x20;   25 - 1 = 24 gradient pixels.



\## Connected Components



Four-connectivity uses horizontal and vertical neighbors.



Eight-connectivity also includes diagonal neighbors.



For a 3x3 identity matrix, four-connectivity produces

three components, while eight-connectivity produces one.



\## Small-Object Removal



Components below a configurable area threshold are removed.



This may remove isolated noise, but very small genuine

crack fragments may also be lost.



\## Hole Filling



Enclosed background regions are filled.



Size-limited hole filling avoids filling unnecessarily

large enclosed regions.



\## Top-Hat and Black-Hat



Top-hat = Original image - Opening.



Black-hat = Closing - Original image.



Black-hat is useful for detecting small dark structures

on brighter backgrounds.



\## Verification



NumPy erosion, dilation, opening and closing are compared

against OpenCV using identical structuring elements and

zero-padding behavior.



See morphology\_verification.csv for measured differences.



\## Limitations



Morphological kernel sizes depend on processing resolution.



Zero padding can remove foreground near image boundaries.



Morphological refinement is not guaranteed to improve IoU.



The experimental results must determine the final settings.

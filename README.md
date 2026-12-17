# Principal Component Analysis as a Truncated Singular Value Decomposition for MRI Compression: A Comparison with the Discrete Cosine Transform

MATH 176 Numerical Analysis I mini project, DMPCS, University of the Philippines Mindanao. 

Authors: MATH176 Group-16

Group 16 Members:
- Badaran, Nerba Rain
- Rabadon, Alexandra
- Restajo, GheanahKym
- Visca, Erica

Compresses a grayscale brain MRI image with PCA (equivalent to a truncated SVD of the mean-centered image) and with an 8x8 block DCT (a simplified JPEG), then compares their MSE at the same storage. It also finds the break-even k, the largest k for which PCA still uses less space than the original image.

Files
- huntington.m: Full script for the Huntington's disease image (442 x 442)
- dementia.m:	Full script for the posterior cortical atrophy image (1578 x 1249)
- Images of Dementia and Huntingman

How to run
- Check the imread path at the top of each script and change it to where the image is on your computer.
- Run both scripts, one at a time

Output
- Each script prints a results table (storage, PCA compression rate, PCA MSE, DCT MSE for each k) and shows three figures: the PCA reconstructions, the DCT reconstructions, and MSE vs. storage (Fig. 1 in the paper). Figures are not saved automatically.

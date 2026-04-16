# Perfect collinearity: when linear regression methods disagree

A small numerical experiment on what happens when you add a redundant column to a design matrix in a linear regression problem (solving A*beta = y).

## Files

### `main.sci` (Scilab)
Main script that solves the linear regression problem:
- Generate matrix A (100x10) with AR(1) correlation
- Add redundant column (opposite case and linear combination case)
- Solve A*beta = y using:
  - Normal equations
  - QR decomposition
- Compute condition number, error, stability test
- VIF calculation for redundancy detection
- Ridge regression for regularization
- Generate tables and plots

### `svd_pseudoinverse.m` (MATLAB)
Solves the regression using Singular Value Decomposition:
- Compute SVD of augmented matrix
- Ignore smallest singular values
- Solve A*beta = y using Moore-Penrose pseudoinverse
- Compare with manual column removal

### `pca_regression.m` (MATLAB)
Solves the regression using Principal Component Analysis:
- Center the data
- Compute PCA via SVD
- Keep components explaining 99.9% of variance
- Regress y on principal components
- Attempt back-transformation to original coefficients beta

## Results summary

- **Opposite column (col11 = -col1)** : QR explodes, normal equations stable. Removing col11 works.
- **Linear combination (col11 = col1 + 2*col3)** : No automatic method works. VIF and QR pivot remove wrong column. Ridge is stable but biased. SVD gives minimum norm solution. PCA fails during back-transformation.

## Conclusion

Detecting collinearity is easy. Fixing it automatically is not. Sometimes knowing your data matters more than the algorithm.
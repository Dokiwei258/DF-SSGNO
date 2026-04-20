# Four-PDE cross-model comparison

| PDE | Model | GMean100 | Final nRMSE | One-step nRMSE | RMS err | Energy spectrum err | Temporal spectrum err | Reynolds err | Train s | Eval s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Burgers 2D | dfssgno | 0.780644 | 1.024913 | 0.099802 | 0.921631 | 1.000428 | 0.500836 | 0.001295 | 66.42 | 0.41 |
| Decaying Turbulence 2D | dfssgno | 0.612964 | 1.068538 | 0.009497 | 0.123356 | 0.138017 | 0.027350 | 0.691777 | 68.13 | 0.41 |
| Kolmogorov 2D | dfssgno | 0.790042 | 0.968672 | 0.013856 | 0.796614 | 0.960947 | 0.770640 | 27.397646 | 69.54 | 0.43 |
| Kuramoto-Sivashinsky 1D | dfssgno | 0.573534 | 2.848778 | 0.007448 | 1.190412 | 11.496037 | 1.037599 | n/a | 73.14 | 0.45 |
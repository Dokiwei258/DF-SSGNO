# Four-PDE demo summary for unet

| PDE | GMean100 | Final nRMSE | One-step nRMSE | RMS err | Energy spectrum err | Temporal spectrum err | Reynolds err | Train s | Eval s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kolmogorov 2D | 0.836047 | 1.345140 | 0.039462 | 0.104341 | 0.528941 | 0.134023 | 0.015341 | 48.41 | 0.31 |
| Decaying Turbulence 2D | 3.001e+08 | 4.367e+33 | 0.017248 | 4.801e+33 | 5.737e+66 | 2.068e+67 | 4.579e+63 | 47.17 | 0.21 |
| Burgers 2D | 0.501793 | 3.600266 | 0.013573 | 2.425213 | 7.381466 | 0.770997 | 0.030628 | 48.60 | 0.31 |
| Kuramoto-Sivashinsky 1D | 21.446403 | 5.814e+11 | 0.010939 | 5.727e+11 | 8.058e+23 | 1.805e+23 | n/a | 29.11 | 0.12 |

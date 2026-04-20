# Four-PDE demo summary for dfssgno

| PDE | GMean100 | Final nRMSE | One-step nRMSE | RMS err | Energy spectrum err | Temporal spectrum err | Reynolds err | Train s | Eval s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kolmogorov 2D | 0.790042 | 0.968672 | 0.013856 | 0.796614 | 0.960947 | 0.770640 | 27.397646 | 69.54 | 0.43 |
| Decaying Turbulence 2D | 0.612964 | 1.068538 | 0.009497 | 0.123356 | 0.138017 | 0.027350 | 0.691777 | 68.13 | 0.41 |
| Burgers 2D | 0.780644 | 1.024913 | 0.099802 | 0.921631 | 1.000428 | 0.500836 | 0.001295 | 66.42 | 0.41 |
| Kuramoto-Sivashinsky 1D | 0.573534 | 2.848778 | 0.007448 | 1.190412 | 11.496037 | 1.037599 | n/a | 73.14 | 0.45 |

## Artifacts

### Kolmogorov 2D

- checkpoint: runs/formal_four_pdes/dfssgno/kolmogorov_2d/best.pt
- history json: runs/formal_four_pdes/dfssgno/kolmogorov_2d/history.json
- metadata json: runs/formal_four_pdes/dfssgno/kolmogorov_2d/metadata.json
- evaluation json: reports/formal_four_pdes/dfssgno/kolmogorov_2d/evaluation.json
- rollout npz: reports/formal_four_pdes/dfssgno/kolmogorov_2d/rollout_analysis.npz
- training plot: reports/formal_four_pdes/dfssgno/kolmogorov_2d/training_history.png
- nrmse plot: reports/formal_four_pdes/dfssgno/kolmogorov_2d/rollout_nrmse.png
- observables plot: reports/formal_four_pdes/dfssgno/kolmogorov_2d/observable_curves.png
- spectrum evolution plot: reports/formal_four_pdes/dfssgno/kolmogorov_2d/energy_spectrum_evolution.png
- final spectrum plot: reports/formal_four_pdes/dfssgno/kolmogorov_2d/final_energy_spectrum.png

### Decaying Turbulence 2D

- checkpoint: runs/formal_four_pdes/dfssgno/decaying_turbulence_2d/best.pt
- history json: runs/formal_four_pdes/dfssgno/decaying_turbulence_2d/history.json
- metadata json: runs/formal_four_pdes/dfssgno/decaying_turbulence_2d/metadata.json
- evaluation json: reports/formal_four_pdes/dfssgno/decaying_turbulence_2d/evaluation.json
- rollout npz: reports/formal_four_pdes/dfssgno/decaying_turbulence_2d/rollout_analysis.npz
- training plot: reports/formal_four_pdes/dfssgno/decaying_turbulence_2d/training_history.png
- nrmse plot: reports/formal_four_pdes/dfssgno/decaying_turbulence_2d/rollout_nrmse.png
- observables plot: reports/formal_four_pdes/dfssgno/decaying_turbulence_2d/observable_curves.png
- spectrum evolution plot: reports/formal_four_pdes/dfssgno/decaying_turbulence_2d/energy_spectrum_evolution.png
- final spectrum plot: reports/formal_four_pdes/dfssgno/decaying_turbulence_2d/final_energy_spectrum.png

### Burgers 2D

- checkpoint: runs/formal_four_pdes/dfssgno/burgers_2d/best.pt
- history json: runs/formal_four_pdes/dfssgno/burgers_2d/history.json
- metadata json: runs/formal_four_pdes/dfssgno/burgers_2d/metadata.json
- evaluation json: reports/formal_four_pdes/dfssgno/burgers_2d/evaluation.json
- rollout npz: reports/formal_four_pdes/dfssgno/burgers_2d/rollout_analysis.npz
- training plot: reports/formal_four_pdes/dfssgno/burgers_2d/training_history.png
- nrmse plot: reports/formal_four_pdes/dfssgno/burgers_2d/rollout_nrmse.png
- observables plot: reports/formal_four_pdes/dfssgno/burgers_2d/observable_curves.png
- spectrum evolution plot: reports/formal_four_pdes/dfssgno/burgers_2d/energy_spectrum_evolution.png
- final spectrum plot: reports/formal_four_pdes/dfssgno/burgers_2d/final_energy_spectrum.png

### Kuramoto-Sivashinsky 1D

- checkpoint: runs/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/best.pt
- history json: runs/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/history.json
- metadata json: runs/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/metadata.json
- evaluation json: reports/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/evaluation.json
- rollout npz: reports/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/rollout_analysis.npz
- training plot: reports/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/training_history.png
- nrmse plot: reports/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/rollout_nrmse.png
- observables plot: reports/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/observable_curves.png
- spectrum evolution plot: reports/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/energy_spectrum_evolution.png
- final spectrum plot: reports/formal_four_pdes/dfssgno/kuramoto_sivashinsky_1d/final_energy_spectrum.png

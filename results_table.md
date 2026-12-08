Seeds: [0, 1, 2, 3, 4]  (mean ± sample std)
Chosen config: {'raw_1dcnn': {'lr': 0.0003, 'cw': 'balanced'}, 'stft_2dcnn': {'lr': 0.001, 'cw': 'sqrt'}}

| Metric | Raw ECG + 1D-CNN | STFT + 2D-CNN |
|---|---|---|
| Accuracy | 0.801 ± 0.046 | 0.867 ± 0.013 |
| Macro-F1 (N,S,V,F) | 0.421 ± 0.029 | 0.399 ± 0.028 |
| Macro-F1 (N,S,V) | 0.552 ± 0.035 | 0.513 ± 0.015 |

Per-class results (mean ± std):

| Metric | Model | N | S | V | F |
|---|---|---|---|---|---|
| Sensitivity | Raw ECG + 1D-CNN | 0.833 ± 0.059 | 0.196 ± 0.198 | 0.796 ± 0.050 | 0.070 ± 0.074 |
| Sensitivity | STFT + 2D-CNN | 0.911 ± 0.013 | 0.021 ± 0.018 | 0.847 ± 0.070 | 0.100 ± 0.185 |
| Precision | Raw ECG + 1D-CNN | 0.947 ± 0.009 | 0.064 ± 0.042 | 0.609 ± 0.146 | 0.018 ± 0.012 |
| Precision | STFT + 2D-CNN | 0.953 ± 0.005 | 0.086 ± 0.102 | 0.446 ± 0.049 | 0.041 ± 0.062 |
| F1 | Raw ECG + 1D-CNN | 0.885 ± 0.031 | 0.094 ± 0.066 | 0.677 ± 0.094 | 0.026 ± 0.021 |
| F1 | STFT + 2D-CNN | 0.931 ± 0.008 | 0.028 ± 0.022 | 0.581 ± 0.032 | 0.056 ± 0.094 |

Paired macro-F1 difference (STFT - raw) per seed: [-0.06, -0.036, 0.018, -0.002, -0.028]
Mean difference -0.022; STFT better in 1 of 5 seeds.
Parameters: raw 29988, STFT 23892
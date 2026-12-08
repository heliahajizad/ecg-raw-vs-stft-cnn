# Raw ECG + 1D-CNN vs. STFT spectrogram + 2D-CNN: inter-patient arrhythmia classification

Does converting a single ECG beat into a time–frequency image (STFT spectrogram) help a small CNN classify heartbeats **on patients it has never seen**, compared with feeding it the raw signal?

This repository contains a controlled comparison on the MIT-BIH Arrhythmia Database. **Short answer: in this setup the spectrogram gave no consistent benefit.** Details, including where both models fail, are below.

## Setup

**Data.** MIT-BIH Arrhythmia Database (PhysioNet), lead MLII, 360 Hz. Each beat is a 1 s window (360 samples) around the annotated R peak, z-score normalised per beat.

**Classes (AAMI).** N (normal and bundle-branch-block/escape beats), S (supraventricular ectopic), V (ventricular ectopic), F (fusion). Class Q is dropped: very few beats remain after excluding paced records.

**Inter-patient split** (de Chazal et al., 2004). No patient appears in more than one set.

| Set | Records | N | S | V | F |
|---|---|---|---|---|---|
| Train | 18 records of DS1 | 36,441 | 485 | 2,706 | 399 |
| Validation | 4 records of DS1 (119, 209, 215, 223) | 9,400 | 459 | 1,082 | 15 |
| Test | 21 records of DS2 | 42,175 | 1,782 | 3,201 | 387 |

Paced records (102, 104, 107, 217) are excluded. Record 202 is excluded because it is the same patient as record 201 (which is in DS1).

**Models.** Two small CNNs of similar size, each with 3 conv blocks (Conv, BatchNorm, ReLU, MaxPool), global average pooling and dropout 0.3.

| | Input | Parameters |
|---|---|---|
| Raw + 1D-CNN | 360 samples | 29,988 |
| STFT + 2D-CNN | log-magnitude STFT (window 64, overlap 56), image of 33 x 46, normalised with training statistics | 23,892 |

**Protocol.**
1. For each model, the learning rate (1e-3 or 3e-4) and class-weight mode (balanced or square-root-balanced) were chosen on the **validation patients only** (criterion: macro-F1 over N, S, V; class F has only 15 validation beats). Chosen: raw `{'lr': 0.0003, 'cw': 'balanced'}`, STFT `{'lr': 0.001, 'cw': 'sqrt'}`.
2. The test patients were used only for the final runs: 5 random seeds per model, Adam, up to 30 epochs with early stopping on validation loss.
3. Results are mean ± sample standard deviation over the 5 seeds.

## Results (test set, unseen patients)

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

![Per-class sensitivity](fig_sensitivity.png)
![Confusion matrices](fig_confusion.png)
![Example beat and its spectrogram](fig_example.png)

## What the results show

- **Accuracy favours STFT** (0.867 vs 0.801), but this is mostly the majority class: N makes up 89% of test beats, and STFT recognises N better (sensitivity 0.911 vs 0.833).
- **Macro-F1 does not favour STFT.** Raw 0.421 ± 0.029 vs STFT 0.399 ± 0.028; STFT was better in only 1 of 5 seeds (mean paired difference -0.022). With 5 seeds this is a small, not clearly significant difference, so the honest reading is "no evidence that the spectrogram helps", not "raw is better".
- **Class V:** STFT finds more V beats (sensitivity 0.847 vs 0.796) but with lower precision (0.446 vs 0.609), so raw has the higher V F1 (0.677 vs 0.581).
- **Classes S and F are not solved by either model.** Precision for S is below 0.1 for both, and sensitivities for S and F vary enormously between seeds (for example S, raw: 0.196 ± 0.198). Neither model is useful for these classes.

## Limitations

- **Very few patients behind the rare classes.** 93% of training F beats come from record 208, and 94% of test F beats from record 213. Class F is therefore effectively learned from one patient and tested on one other. In the test set, 78% of S beats come from record 232, and 83% of validation S beats come from record 209. Per-class scores for S and F mostly reflect a few individual patients. Per-record counts are saved in `results.json`.
- Small CNNs, a small hyper-parameter grid, and only 5 seeds.
- Single lead (MLII) and a single database; no external validation.
- Beat morphology only. Many published inter-patient systems add RR-interval features; they are deliberately left out here to isolate the effect of the input representation. Numbers are therefore not comparable with such systems.
- The STFT parameters were fixed (not tuned), so a different window setting might change the picture.
- Seeds are fixed, but GPU training is not guaranteed to be bit-for-bit reproducible.

## Reproduce

```bash
git clone https://github.com/heliahajizad/ecg-raw-vs-stft-cnn
cd ecg-raw-vs-stft-cnn
pip install -r requirements.txt
python ecg_raw_vs_stft.py          # downloads MIT-BIH from PhysioNet, runs everything, writes ./results
python ecg_raw_vs_stft.py --smoke  # tiny synthetic run that only checks the code works
```

Run on Google Colab with a GPU, the full experiment takes roughly an hour. The results above were produced with TensorFlow 2.21.0 on Google Colab.

## Files

- `ecg_raw_vs_stft.py`: full pipeline (data, split, models, selection, final runs, report)
- `results.json` (all raw numbers, per-record counts, selection log), `results_table.md`, `fig_*.png`: outputs of the run reported above (the script writes them to a `results/` folder when you re-run it)
- `requirements.txt`

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol Mag* 2001;20(3):45-50.
- Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 2000;101(23):e215-e220.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng* 2004;51(7):1196-1206.
- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.

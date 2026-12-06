"""
Raw ECG + 1D-CNN  vs  STFT spectrogram + 2D-CNN
Patient-independent arrhythmia classification on MIT-BIH (AAMI classes N, S, V, F).

Protocol (decided before looking at the test set):
  * Split by patient: DS1 -> train / validation, DS2 -> test (de Chazal et al.).
  * Hyper-parameters (learning rate, class-weight mode) are chosen for EACH model
    on the validation patients only. The test set is used once, for the final runs.
  * Final runs are repeated with several random seeds; results are mean +- std.

Usage:
    python ecg_raw_vs_stft.py            # full experiment (needs internet for PhysioNet)
    python ecg_raw_vs_stft.py --smoke    # tiny synthetic run, only checks that the code works
"""
import os, sys, json, platform, itertools
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from scipy.signal import stft
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, confusion_matrix)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SMOKE = "--smoke" in sys.argv

# ------------------------------------------------------------------ settings
DATA_DIR = "mitdb"
OUT = "results_smoke" if SMOKE else "results"
FS, HALF = 360, 180                      # sampling rate (Hz), half beat window (samples)
CLASSES = ["N", "S", "V", "F"]
AAMI = {"N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
        "A": "S", "a": "S", "J": "S", "S": "S",
        "V": "V", "E": "V", "F": "F"}

# Paced records (102, 104, 107, 217) are excluded.
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
# Record 202 is excluded: same patient as record 201, which is in DS1.
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213,
       214, 219, 221, 222, 228, 231, 232, 233, 234]
VAL_RECS = [119, 209, 215, 223]          # whole patients held out from DS1
TRAIN_RECS = [r for r in DS1 if r not in VAL_RECS]

SEEDS = [0, 1, 2, 3, 4]                  # final runs
SELECTION_SEED = 100                     # used only for hyper-parameter selection
GRID = [{"lr": lr, "cw": cw} for lr, cw in itertools.product([1e-3, 3e-4], ["balanced", "sqrt"])]
EPOCHS, BATCH = 30, 256
if SMOKE:
    SEEDS, GRID, EPOCHS = [0, 1], GRID[:2], 2

os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------ data
def load_record(rec):
    import wfdb
    r = wfdb.rdrecord(f"{DATA_DIR}/{rec}")
    a = wfdb.rdann(f"{DATA_DIR}/{rec}", "atr")
    sig = r.p_signal[:, r.sig_name.index("MLII")]      # always the MLII lead
    X, y = [], []
    for s, sym in zip(a.sample, a.symbol):
        if sym not in AAMI:
            continue                                   # Q class / non-beat annotations dropped
        if s - HALF < 0 or s + HALF > len(sig):
            continue
        beat = sig[s - HALF:s + HALF]
        beat = (beat - beat.mean()) / (beat.std() + 1e-8)   # z-score per beat
        X.append(beat)
        y.append(CLASSES.index(AAMI[sym]))
    return np.array(X, np.float32), np.array(y)


def load_set(recs):
    Xs, ys, per_record = [], [], {}
    for r in recs:
        X, y = load_record(r)
        Xs.append(X); ys.append(y)
        per_record[int(r)] = {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
    return np.concatenate(Xs), np.concatenate(ys), per_record


def load_all():
    import wfdb
    need = [str(r) for r in DS1 + DS2]
    os.makedirs(DATA_DIR, exist_ok=True)
    if not all(os.path.exists(f"{DATA_DIR}/{r}.dat") for r in need):
        wfdb.dl_database("mitdb", DATA_DIR, records=need)
    return load_set(TRAIN_RECS), load_set(VAL_RECS), load_set(DS2)


def make_smoke_data():
    """Synthetic data. ONLY to check that the pipeline runs. Results are meaningless."""
    rng = np.random.default_rng(0)
    def part(n):
        y = rng.integers(0, 4, n)
        t = np.linspace(-1, 1, 2 * HALF)
        X = np.stack([np.exp(-((t * (3 + k)) ** 2)) for k in y]).astype(np.float32)
        X += 0.3 * rng.standard_normal(X.shape).astype(np.float32)
        return X, y, {0: {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}}
    return part(1200), part(300), part(600)


def to_spec(X):
    _, _, Z = stft(X, fs=FS, nperseg=64, noverlap=56, axis=-1)
    return np.log1p(np.abs(Z)).astype(np.float32)[..., None]      # (n, freq, time, 1)


# ------------------------------------------------------------------ models
def conv_block(x, ch, k, conv, pool):
    x = conv(ch, k, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return pool(2)(x)


def cnn1d(n):
    i = layers.Input((n, 1)); x = i
    for ch, k in [(32, 5), (64, 5), (96, 3)]:
        x = conv_block(x, ch, k, layers.Conv1D, layers.MaxPooling1D)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    return models.Model(i, layers.Dense(len(CLASSES), activation="softmax")(x))


def cnn2d(shape):
    i = layers.Input(shape); x = i
    for ch in [16, 32, 64]:
        x = conv_block(x, ch, 3, layers.Conv2D, layers.MaxPooling2D)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return models.Model(i, layers.Dense(len(CLASSES), activation="softmax")(x))


# ------------------------------------------------------------------ train / eval
def class_weights(y, mode):
    w = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y)
    if mode == "sqrt":
        w = np.sqrt(w)
    return dict(enumerate(w))


def train(build, Xtr, ytr, Xva, yva, cfg, seed):
    tf.keras.utils.set_random_seed(seed)
    m = build()
    m.compile(tf.keras.optimizers.Adam(cfg["lr"]), "sparse_categorical_crossentropy")
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=BATCH,
          class_weight=class_weights(ytr, cfg["cw"]), verbose=2,
          callbacks=[callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                     callbacks.ReduceLROnPlateau(factor=0.5, patience=2)])
    return m


def evaluate(m, X, y):
    p = m.predict(X, batch_size=1024, verbose=0).argmax(1)
    lab = list(range(len(CLASSES)))
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=lab, zero_division=0)),
        "macro_f1_NSV": float(f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)),
        "sensitivity": recall_score(y, p, average=None, labels=lab, zero_division=0).tolist(),
        "precision": precision_score(y, p, average=None, labels=lab, zero_division=0).tolist(),
        "f1": f1_score(y, p, average=None, labels=lab, zero_division=0).tolist(),
        "confusion": confusion_matrix(y, p, labels=lab).tolist(),
        "params": int(m.count_params()),
    }


# ------------------------------------------------------------------ main
def main():
    (Xtr, ytr, rec_tr), (Xva, yva, rec_va), (Xte, yte, rec_te) = (
        make_smoke_data() if SMOKE else load_all())
    counts = {n: {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
              for n, y in [("train", ytr), ("val", yva), ("test", yte)]}
    print("Beat counts:", counts)

    R = [a[..., None] for a in (Xtr, Xva, Xte)]
    S = [to_spec(a) for a in (Xtr, Xva, Xte)]
    mu, sd = S[0].mean(), S[0].std() + 1e-8          # normalisation statistics from TRAIN only
    S = [(a - mu) / sd for a in S]
    inputs = {"raw_1dcnn": (R, lambda: cnn1d(2 * HALF)),
              "stft_2dcnn": (S, lambda: cnn2d(S[0].shape[1:]))}

    # ---- 1) hyper-parameter selection on validation patients only
    # Criterion: macro-F1 over N, S, V on the validation patients
    # (class F has only a handful of validation beats, too few to select on).
    chosen, selection_log = {}, {}
    for name, (D, build) in inputs.items():
        best, log = None, []
        for cfg in GRID:
            print(f"\n=== selection | {name} | {cfg} ===")
            m = train(build, D[0], ytr, D[1], yva, cfg, SELECTION_SEED)
            score = evaluate(m, D[1], yva)["macro_f1_NSV"]
            log.append({"cfg": cfg, "val_macro_f1_NSV": score})
            if best is None or score > best[0]:
                best = (score, cfg)
            tf.keras.backend.clear_session()
        chosen[name], selection_log[name] = best[1], log
        print(f"chosen for {name}: {best[1]}")

    # ---- 2) final runs on the untouched test patients
    results = {"counts": counts, "classes": CLASSES, "seeds": SEEDS, "smoke": SMOKE,
               "chosen_config": chosen, "selection_log": selection_log,
               "per_record_counts": {"train": rec_tr, "val": rec_va, "test": rec_te},
               "raw_shape": list(R[0].shape[1:]), "spec_shape": list(S[0].shape[1:]),
               "environment": {"python": platform.python_version(), "tensorflow": tf.__version__},
               "raw_1dcnn": [], "stft_2dcnn": []}
    for seed in SEEDS:
        for name, (D, build) in inputs.items():
            print(f"\n=== final | seed {seed} | {name} | {chosen[name]} ===")
            m = train(build, D[0], ytr, D[1], yva, chosen[name], seed)
            results[name].append(evaluate(m, D[2], yte))
            tf.keras.backend.clear_session()
    json.dump(results, open(f"{OUT}/results.json", "w"), indent=2)
    report(results, R, S, ytr)


# ------------------------------------------------------------------ reporting
def agg(results, name, key):
    v = np.array([r[key] for r in results[name]], float)
    return v.mean(0), v.std(0, ddof=1)             # sample std over seeds


def report(results, R, S, ytr):
    names = {"raw_1dcnn": "Raw ECG + 1D-CNN", "stft_2dcnn": "STFT + 2D-CNN"}
    f = lambda m, s: f"{m:.3f} ± {s:.3f}"
    L = [f"Seeds: {results['seeds']}  (mean ± sample std)",
         f"Chosen config: {results['chosen_config']}", "",
         "| Metric | " + " | ".join(names.values()) + " |", "|---|---|---|"]
    for key, label in [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1 (N,S,V,F)"),
                       ("macro_f1_NSV", "Macro-F1 (N,S,V)")]:
        L.append(f"| {label} | " + " | ".join(f(*agg(results, n, key)) for n in names) + " |")
    L += ["", "Per-class results (mean ± std):", "",
          "| Metric | Model | " + " | ".join(CLASSES) + " |", "|---|---|---|---|---|---|"]
    for key, label in [("sensitivity", "Sensitivity"), ("precision", "Precision"), ("f1", "F1")]:
        for n, nm in names.items():
            m, s = agg(results, n, key)
            L.append(f"| {label} | {nm} | " + " | ".join(f(a, b) for a, b in zip(m, s)) + " |")
    d = np.array([b["macro_f1"] - a["macro_f1"]
                  for a, b in zip(results["raw_1dcnn"], results["stft_2dcnn"])])
    L += ["", f"Paired macro-F1 difference (STFT - raw) per seed: {np.round(d, 3).tolist()}",
          f"Mean difference {d.mean():.3f}; STFT better in {(d > 0).sum()} of {len(d)} seeds.",
          f"Parameters: raw {results['raw_1dcnn'][0]['params']}, STFT {results['stft_2dcnn'][0]['params']}"]
    open(f"{OUT}/results_table.md", "w").write("\n".join(L))
    print("\n" + "\n".join(L))

    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    i = int(np.where(ytr == 0)[0][0])
    ax[0].plot(R[0][i, :, 0]); ax[0].set_title("Raw beat (1 s)"); ax[0].set_xlabel("sample")
    ax[1].imshow(S[0][i, ..., 0], origin="lower", aspect="auto")
    ax[1].set_title("STFT spectrogram"); ax[1].set_xlabel("time frame"); ax[1].set_ylabel("freq bin")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_example.png", dpi=200); plt.close()

    plt.figure(figsize=(6, 3.5))
    for k, (n, nm) in enumerate(names.items()):
        m, s = agg(results, n, "sensitivity")
        plt.bar(x + (k - 0.5) * w, m, w, yerr=s, label=nm, capsize=2)
    plt.xticks(x, CLASSES); plt.ylabel("Sensitivity"); plt.ylim(0, 1.05); plt.legend()
    plt.title("Per-class sensitivity on unseen patients"); plt.tight_layout()
    plt.savefig(f"{OUT}/fig_sensitivity.png", dpi=200); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, (n, nm) in zip(ax, names.items()):
        cm = np.mean([np.array(r["confusion"], float) / np.maximum(np.array(r["confusion"]).sum(1, keepdims=True), 1)
                      for r in results[n]], axis=0)
        a.imshow(cm, vmin=0, vmax=1)
        a.set_xticks(x); a.set_xticklabels(CLASSES); a.set_yticks(x); a.set_yticklabels(CLASSES)
        a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(nm + " (mean over seeds)")
        for r in range(4):
            for c in range(4):
                a.text(c, r, f"{cm[r, c]:.2f}", ha="center", va="center",
                       color="w" if cm[r, c] < 0.5 else "k")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_confusion.png", dpi=200); plt.close()
    print(f"\nDONE. Everything is in the '{OUT}' folder.")


if __name__ == "__main__":
    main()

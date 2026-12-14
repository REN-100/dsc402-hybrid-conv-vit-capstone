"""
DSC 402 Module 8 Capstone Mini-Project
Hybrid ConvStem-ViT for Automated E-Commerce Apparel Classification on Fashion-MNIST
Author: Rewel Mumbo (ST01/0033/2023), The Open University of Kenya
"""

import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_DIR, "figures")
RESULTS_PATH = os.path.join(REPO_DIR, "src", "capstone_results.json")
os.makedirs(FIG_DIR, exist_ok=True)

FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
UPPER_BODY_IDX = [0, 2, 4, 6]   # Fine-grained overlapping upper-body garments
FOOTWEAR_BAG_IDX = [1, 3, 5, 7, 8, 9]

IMG_SIZE = 28
NUM_CLASSES = 10
PATCH_SIZE = 4                  # 28 / 4 = 7 -> 7 x 7 = 49 tokens
NUM_PATCHES = 49
EMBED_DIM = 48
NUM_HEADS = 4
MLP_DIM = 96
BATCH_SIZE = 256
EPOCHS = 8

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.4,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.4,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.2,
})


class RawPatches(layers.Layer):
    """Extracts non-overlapping 4x4 grayscale patches (N = 49, dim = 16) for Vanilla ViT."""
    def __init__(self, patch_size=4, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        b = tf.shape(images)[0]
        p = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        return tf.reshape(p, [b, -1, p.shape[-1]])


class TokenPositionalEncoder(layers.Layer):
    """Prepends learnable [CLS] token and adds 1D positional embeddings to visual tokens."""
    def __init__(self, num_tokens, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim
        self.pos_emb = layers.Embedding(input_dim=num_tokens + 1, output_dim=embed_dim)

    def build(self, input_shape):
        self.cls_token = self.add_weight(
            name="cls_token",
            shape=(1, 1, self.embed_dim),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, tokens):
        b = tf.shape(tokens)[0]
        cls_tok = tf.repeat(self.cls_token, repeats=b, axis=0)
        seq = tf.concat([cls_tok, tokens], axis=1)
        positions = tf.range(start=0, limit=self.num_tokens + 1, delta=1)
        return seq + self.pos_emb(positions)


def transformer_encoder_stack(x, num_layers=2, embed_dim=64, num_heads=4, mlp_dim=128, prefix="vit"):
    """Pre-Norm Multi-Head Self-Attention + GELU MLP Transformer stack returning final states & attention."""
    last_scores = None
    for idx in range(1, num_layers + 1):
        n1 = layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln1_{idx}")(x)
        mha = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=0.10, name=f"{prefix}_mha_{idx}"
        )
        att_out, last_scores = mha(n1, n1, return_attention_scores=True)
        x = layers.Add(name=f"{prefix}_add1_{idx}")([x, att_out])

        n2 = layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln2_{idx}")(x)
        h = layers.Dense(mlp_dim, activation="gelu", name=f"{prefix}_mlp1_{idx}")(n2)
        h = layers.Dropout(0.10, name=f"{prefix}_drop_{idx}")(h)
        h = layers.Dense(embed_dim, name=f"{prefix}_mlp2_{idx}")(h)
        x = layers.Add(name=f"{prefix}_add2_{idx}")([x, h])
    return x, last_scores


def build_vanilla_vit():
    """Pure Patch-Based Vision Transformer baseline (raw 4x4 patches -> 2 Transformer blocks)."""
    inp = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="garment_image")
    patches = RawPatches(PATCH_SIZE, name="raw_patches")(inp)
    proj = layers.Dense(EMBED_DIM, name="linear_patch_proj")(patches)
    x = TokenPositionalEncoder(NUM_PATCHES, EMBED_DIM, name="pos_enc")(proj)
    x = layers.Dropout(0.10)(x)

    x, _ = transformer_encoder_stack(x, num_layers=2, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, mlp_dim=MLP_DIM, prefix="van_vit")
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    cls_tok = layers.Lambda(lambda t: t[:, 0, :])(x)
    mean_tok = layers.Lambda(lambda t: tf.reduce_mean(t[:, 1:, :], axis=1))(x)
    rep = layers.Concatenate()([cls_tok, mean_tok])
    h = layers.Dropout(0.20)(rep)
    h = layers.Dense(96, activation="gelu")(h)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(h)

    model = keras.Model(inp, out, name="Vanilla_Patch_ViT")
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2.4e-3,
        decay_steps=EPOCHS * int(np.ceil(50000 / BATCH_SIZE)),
        alpha=0.05,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_pure_cnn():
    """Parameter-matched pure Convolutional Neural Network baseline."""
    inp = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="garment_image")
    x = layers.Conv2D(24, 3, strides=2, padding="same", use_bias=False, kernel_initializer="he_normal")(inp)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.Dropout(0.10)(x)

    x = layers.Conv2D(48, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.15)(x)

    x = layers.Conv2D(72, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    h = layers.Dense(64, activation="relu")(x)
    h = layers.Dropout(0.20)(h)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(h)

    model = keras.Model(inp, out, name="Baseline_Pure_CNN")
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2.4e-3,
        decay_steps=EPOCHS * int(np.ceil(50000 / BATCH_SIZE)),
        alpha=0.05,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_hybrid_conv_vit():
    """
    Proposed Capstone Architecture: Hybrid ConvStem-ViT.
    Replaces brittle raw-pixel linear patching with a two-stage overlapping Convolutional Stem
    (28x28 -> 14x14 -> 7x7 = 49 local-edge-aware visual tokens of dim 48) followed by a 2-layer
    Multi-Head Self-Attention Transformer Encoder for global silhouette reasoning.
    """
    inp = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="garment_image")

    # Stage 1 ConvStem: 28x28 -> 14x14 (strided local fabric texture & seam edge extraction)
    c = layers.Conv2D(24, 3, strides=2, padding="same", use_bias=False, kernel_initializer="he_normal", name="stem_down1")(inp)
    c = layers.BatchNormalization(name="stem_bn1")(c)
    c = layers.Activation("gelu", name="stem_act1")(c)

    # Stage 2 ConvStem: 14x14 refinement -> 7x7x48 (49 overlapping convolutional visual tokens)
    c = layers.Conv2D(36, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name="stem_conv2")(c)
    c = layers.BatchNormalization(name="stem_bn2")(c)
    c = layers.Activation("gelu", name="stem_act2")(c)
    c = layers.Conv2D(EMBED_DIM, 3, strides=2, padding="same", use_bias=False, kernel_initializer="he_normal", name="stem_down2")(c)
    c = layers.BatchNormalization(name="stem_bn3")(c)
    c = layers.Activation("gelu", name="stem_act3")(c)

    tokens = layers.Reshape((NUM_PATCHES, EMBED_DIM), name="spatial_to_49_tokens")(c)
    x = TokenPositionalEncoder(NUM_PATCHES, EMBED_DIM, name="hybrid_pos_enc")(tokens)
    x = layers.Dropout(0.10)(x)

    # Global Multi-Head Self-Attention Transformer Encoder
    x, attn_scores = transformer_encoder_stack(
        x, num_layers=2, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, mlp_dim=MLP_DIM, prefix="hyb_vit"
    )
    x = layers.LayerNormalization(epsilon=1e-6, name="hyb_final_ln")(x)
    cls_tok = layers.Lambda(lambda t: t[:, 0, :], name="hyb_cls")(x)
    mean_tok = layers.Lambda(lambda t: tf.reduce_mean(t[:, 1:, :], axis=1), name="hyb_mean")(x)
    rep = layers.Concatenate(name="hyb_fusion")([cls_tok, mean_tok])

    h = layers.Dropout(0.20)(rep)
    h = layers.Dense(96, activation="gelu", name="hyb_head_fc")(h)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="garment_probs")(h)

    clf = keras.Model(inp, out, name="Hybrid_ConvStem_ViT")
    attn_m = keras.Model(inp, [out, attn_scores], name="Hybrid_ConvStem_ViT_Attn")
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2.4e-3,
        decay_steps=EPOCHS * int(np.ceil(50000 / BATCH_SIZE)),
        alpha=0.05,
    )
    clf.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return clf, attn_m


class AugmentedFashionDataset(keras.utils.PyDataset):
    """Pure-NumPy horizontal flip + +-1px shift generator on training set."""
    def __init__(self, x_arr, y_arr, batch_size, seed=42):
        super().__init__()
        self.x = x_arr
        self.y = y_arr
        self.bs = batch_size
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(x_arr))
        self.rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.x) / self.bs))

    def __getitem__(self, idx):
        sl = self.indices[idx * self.bs : (idx + 1) * self.bs]
        bx = self.x[sl].copy()
        by = self.y[sl].copy()
        flips = self.rng.random(len(bx)) > 0.5
        bx[flips] = bx[flips, :, ::-1, :]
        dx = int(self.rng.integers(-1, 2))
        dy = int(self.rng.integers(-1, 2))
        if dx != 0 or dy != 0:
            pad = np.pad(bx, ((0, 0), (2, 2), (2, 2), (0, 0)), mode="edge")
            bx = pad[:, 2 + dy : 2 + dy + IMG_SIZE, 2 + dx : 2 + dx + IMG_SIZE, :]
        return bx, by

    def on_epoch_end(self):
        self.rng.shuffle(self.indices)


def evaluate_classifier(y_true, probs, seed=42):
    preds = np.argmax(probs, axis=-1)
    top1 = float(accuracy_score(y_true, preds))
    top3 = float(np.mean(np.any(np.argsort(probs, axis=-1)[:, -3:] == y_true[:, None], axis=-1)))
    prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y_true, preds, labels=range(NUM_CLASSES), zero_division=0)
    macro_f1 = float(np.mean(f1_c))
    macro_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    cm = confusion_matrix(y_true, preds, labels=range(NUM_CLASSES))

    ub_mask = np.isin(y_true, UPPER_BODY_IDX)
    fb_mask = np.isin(y_true, FOOTWEAR_BAG_IDX)
    ub_acc = float(accuracy_score(y_true[ub_mask], preds[ub_mask]))
    fb_acc = float(accuracy_score(y_true[fb_mask], preds[fb_mask]))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    corr = (y_true == preds).astype(float)
    boots = np.array([float(np.mean(corr[rng.integers(0, n, size=n)])) for _ in range(600)])
    ci95 = [round(float(v), 4) for v in np.percentile(boots, [2.5, 97.5])]

    return {
        "top1_accuracy": round(top1, 4),
        "top1_ci95": ci95,
        "top3_accuracy": round(top3, 4),
        "macro_precision": round(float(np.mean(prec_c)), 4),
        "macro_recall": round(float(np.mean(rec_c)), 4),
        "macro_f1": round(macro_f1, 4),
        "macro_roc_auc": round(macro_auc, 4),
        "upper_body_slice_acc": round(ub_acc, 4),
        "distinct_silhouette_slice_acc": round(fb_acc, 4),
        "per_class": {
            FASHION_CLASSES[c]: {
                "precision": round(float(prec_c[c]), 4),
                "recall": round(float(rec_c[c]), 4),
                "f1": round(float(f1_c[c]), 4),
            }
            for c in range(NUM_CLASSES)
        },
        "confusion_matrix": cm.tolist(),
    }


def main():
    print("Loading Fashion-MNIST dataset via keras.datasets.fashion_mnist...", flush=True)
    (x_train_all, y_train_all), (x_test_raw, y_test_raw) = keras.datasets.fashion_mnist.load_data()
    y_train_all = y_train_all.astype(np.int32)
    y_test = y_test_raw.astype(np.int32)

    null_count = int(np.isnan(x_train_all).sum() + np.isnan(x_test_raw).sum())

    # Stratified split: 50,000 train + 10,000 validation + 10,000 official test
    tr_idx, va_idx = train_test_split(
        np.arange(len(x_train_all)),
        test_size=10000,
        stratify=y_train_all,
        random_state=SEED,
    )
    x_tr_01 = x_train_all[tr_idx, ..., None].astype(np.float32) / 255.0
    y_tr = y_train_all[tr_idx]
    x_va_01 = x_train_all[va_idx, ..., None].astype(np.float32) / 255.0
    y_va = y_train_all[va_idx]
    x_te_01 = x_test_raw[..., None].astype(np.float32) / 255.0

    # Fit standardisation strictly on 50,000 training images
    px_mean = float(x_tr_01.mean())
    px_std = float(x_tr_01.std())
    X_tr = (x_tr_01 - px_mean) / px_std
    X_va = (x_va_01 - px_mean) / px_std
    X_te = (x_te_01 - px_mean) / px_std

    # Figure 1: Fashion-MNIST Gallery & Per-Class Mean Foreground Intensity Profile
    fig = plt.figure(figsize=(11.5, 4.2), dpi=260)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22)
    sub_l = gs[0].subgridspec(2, 5, wspace=0.10, hspace=0.30)
    for c_i in range(NUM_CLASSES):
        ax_c = fig.add_subplot(sub_l[c_i // 5, c_i % 5])
        s_idx = int(np.where(y_tr == c_i)[0][1])
        ax_c.imshow(x_tr_01[s_idx, ..., 0], cmap="gray_r")
        ax_c.set_title(FASHION_CLASSES[c_i], fontsize=8.3, pad=3)
        ax_c.axis("off")

    ax_r = fig.add_subplot(gs[1])
    fg_means = [float((x_tr_01[y_tr == c] > 0.10).mean() * 100.0) for c in range(NUM_CLASSES)]
    cols_r = ["#DC2626" if c in UPPER_BODY_IDX else "#0F766E" for c in range(NUM_CLASSES)]
    y_p = np.arange(NUM_CLASSES)
    ax_r.barh(y_p, fg_means, color=cols_r, edgecolor="#1F2937", linewidth=0.55, height=0.66)
    ax_r.set_yticks(y_p)
    ax_r.set_yticklabels(FASHION_CLASSES)
    ax_r.set_xlabel("Active Foreground Pixel Footprint (% of 28x28 Frame)")
    ax_r.set_title("(B) Garment Foreground Footprint (Red = Overlapping Tops)", pad=9)
    ax_r.grid(axis="x", linestyle="--", alpha=0.35)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    fig.text(0.28, 0.96, "(A) Representative Apparel Samples Across All Ten Categories", ha="center", fontsize=10.3)

    fig1_path = os.path.join(FIG_DIR, "capstone_fig1_eda.png")
    plt.savefig(fig1_path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Baseline 1: Regularised Ridge Linear Classifier
    print("Training Ridge linear baseline...", flush=True)
    t0 = time.perf_counter()
    ridge = RidgeClassifier(alpha=50.0)
    ridge.fit(X_tr.reshape(len(X_tr), -1), y_tr)
    ridge_time = float(time.perf_counter() - t0)
    r_sc = ridge.decision_function(X_te.reshape(len(X_te), -1))
    e_r = np.exp(r_sc - r_sc.max(axis=-1, keepdims=True))
    r_probs = e_r / e_r.sum(axis=-1, keepdims=True)
    ridge_metrics = evaluate_classifier(y_test, r_probs, seed=SEED)
    ridge_metrics["params"] = int(IMG_SIZE * IMG_SIZE * NUM_CLASSES + NUM_CLASSES)
    ridge_metrics["train_time_sec"] = round(ridge_time, 2)

    # Train Vanilla Patch ViT, Baseline Pure CNN, and Proposed Hybrid ConvStem-ViT
    histories = {}
    all_probs = {}
    all_metrics = {"ridge_linear": ridge_metrics}

    vit_m = build_vanilla_vit()
    cnn_m = build_pure_cnn()
    hyb_m, hyb_attn_m = build_hybrid_conv_vit()

    for key, model_obj in [
        ("vanilla_vit", vit_m),
        ("pure_cnn", cnn_m),
        ("hybrid_conv_vit", hyb_m),
    ]:
        n_p = int(model_obj.count_params())
        print(f"Training {model_obj.name} (params={n_p:,}) for {EPOCHS} epochs...", flush=True)
        seq = AugmentedFashionDataset(X_tr, y_tr, BATCH_SIZE, seed=SEED)
        ckpt = os.path.join(REPO_DIR, "src", f"best_{key}.weights.h5")
        cbs = [
            keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", mode="max", save_best_only=True, save_weights_only=True),
        ]
        t_s = time.perf_counter()
        h = model_obj.fit(seq, validation_data=(X_va, y_va), epochs=EPOCHS, callbacks=cbs, verbose=2)
        tr_sec = float(time.perf_counter() - t_s)
        model_obj.load_weights(ckpt)

        t_i = time.perf_counter()
        p_te = model_obj.predict(X_te, batch_size=256, verbose=0)
        inf_ms = float((time.perf_counter() - t_i) / len(X_te) * 1000.0)

        m_eval = evaluate_classifier(y_test, p_te, seed=SEED)
        m_eval["params"] = n_p
        m_eval["train_time_sec"] = round(tr_sec, 2)
        m_eval["sec_per_epoch"] = round(tr_sec / EPOCHS, 2)
        m_eval["inf_ms_per_image"] = round(inf_ms, 4)
        m_eval["best_epoch"] = int(np.argmax(h.history["val_accuracy"]) + 1)

        histories[key] = {k: [round(float(v), 4) for v in vals] for k, vals in h.history.items()}
        all_probs[key] = p_te
        all_metrics[key] = m_eval
        print(
            f"[{model_obj.name}] Top-1={m_eval['top1_accuracy']*100:.2f}% | Macro F1={m_eval['macro_f1']:.4f} | "
            f"Upper-Body Slice={m_eval['upper_body_slice_acc']*100:.2f}% | Time={tr_sec:.1f}s",
            flush=True,
        )

    # Figure 2: Learning Curves Across All Three Deep Architectures
    ep_ax = np.arange(1, EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=260)
    styles = [
        ("hybrid_conv_vit", "Hybrid ConvStem-ViT (Ours)", "#1D4ED8", "o"),
        ("pure_cnn", "Baseline Pure CNN", "#059669", "s"),
        ("vanilla_vit", "Vanilla Patch ViT", "#D97706", "^"),
    ]
    for k, lbl, col, mk in styles:
        ax1.plot(ep_ax, np.array(histories[k]["val_accuracy"]) * 100, color=col, linewidth=1.9, marker=mk, markersize=3.5, label=f"{lbl} (Val)")
        ax1.plot(ep_ax, np.array(histories[k]["accuracy"]) * 100, color=col, linewidth=1.1, linestyle="--", alpha=0.65)
        ax2.plot(ep_ax, histories[k]["val_loss"], color=col, linewidth=1.9, marker=mk, markersize=3.5, label=f"{lbl} (Val)")
        ax2.plot(ep_ax, histories[k]["loss"], color=col, linewidth=1.1, linestyle="--", alpha=0.65)

    ax1.set_title("(A) Validation (Solid) and Training (Dashed) Accuracy", pad=10)
    ax1.set_xlabel("Training Epoch"); ax1.set_ylabel("Top-1 Accuracy (%)")
    ax1.set_xticks(range(1, EPOCHS + 1)); ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94)

    ax2.set_title("(B) Validation (Solid) and Training (Dashed) Cross-Entropy Loss", pad=10)
    ax2.set_xlabel("Training Epoch"); ax2.set_ylabel("Categorical Cross-Entropy")
    ax2.set_xticks(range(1, EPOCHS + 1)); ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)

    plt.tight_layout(pad=1.5)
    fig2_path = os.path.join(FIG_DIR, "capstone_fig2_learning_curves.png")
    plt.savefig(fig2_path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Hybrid ConvStem-ViT Confusion Matrix & Per-Class F1 Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=260)
    cm_hyb = np.array(all_metrics["hybrid_conv_vit"]["confusion_matrix"], dtype=float)
    cm_pct = cm_hyb / cm_hyb.sum(axis=1, keepdims=True) * 100.0
    im = ax1.imshow(cm_pct, cmap="Blues", vmin=0, vmax=98)
    for r_i in range(NUM_CLASSES):
        for c_i in range(NUM_CLASSES):
            vp = cm_pct[r_i, c_i]
            if vp >= 3.0 or r_i == c_i:
                ax1.text(c_i, r_i, f"{vp:.0f}", ha="center", va="center", fontsize=7.2, color="white" if vp > 50 else "#111827")
    ax1.set_xticks(range(NUM_CLASSES)); ax1.set_yticks(range(NUM_CLASSES))
    ax1.set_xticklabels(FASHION_CLASSES, rotation=38, ha="right", fontsize=8.0)
    ax1.set_yticklabels(FASHION_CLASSES, fontsize=8.0)
    ax1.set_xlabel("Predicted Apparel Category"); ax1.set_ylabel("True Apparel Category")
    ax1.set_title("(A) Hybrid ConvStem-ViT Confusion Matrix (%)", pad=10)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    xc = np.arange(NUM_CLASSES)
    wc = 0.26
    ax2.bar(xc - wc, [all_metrics["hybrid_conv_vit"]["per_class"][cn]["f1"] for cn in FASHION_CLASSES], width=wc, color="#1D4ED8", edgecolor="#1F2937", linewidth=0.5, label="Hybrid ConvStem-ViT")
    ax2.bar(xc, [all_metrics["pure_cnn"]["per_class"][cn]["f1"] for cn in FASHION_CLASSES], width=wc, color="#059669", edgecolor="#1F2937", linewidth=0.5, label="Baseline Pure CNN")
    ax2.bar(xc + wc, [all_metrics["vanilla_vit"]["per_class"][cn]["f1"] for cn in FASHION_CLASSES], width=wc, color="#D97706", edgecolor="#1F2937", linewidth=0.5, label="Vanilla Patch ViT")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(FASHION_CLASSES, rotation=38, ha="right", fontsize=8.0)
    ax2.set_ylim(0.45, 1.15)
    ax2.set_ylabel("Test F1-Score")
    ax2.set_title("(B) Per-Category F1-Score Across All Ten Garment Classes", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.94)

    plt.tight_layout(pad=1.5)
    fig3_path = os.path.join(FIG_DIR, "capstone_fig3_cm_and_f1.png")
    plt.savefig(fig3_path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Qualitative Predictions + Hybrid [CLS]-to-7x7 Token Spatial Attention Heatmaps
    hyb_preds = np.argmax(all_probs["hybrid_conv_vit"], axis=-1)
    sel_ids = []
    for cls_t in [9, 4, 8]:  # Ankle boot, Coat, Bag correct
        m_ids = np.where((y_test == cls_t) & (hyb_preds == cls_t) & (all_probs["hybrid_conv_vit"][:, cls_t] > 0.90))[0]
        sel_ids.append(int(m_ids[0]) if len(m_ids) > 0 else int(np.where(y_test == cls_t)[0][0]))
    # Include 1 Shirt vs T-shirt/top or Pullover failure case for honest error analysis
    err_ids = np.where((y_test == 6) & (hyb_preds != 6))[0]
    sel_ids.append(int(err_ids[0]) if len(err_ids) > 0 else int(np.where(y_test != hyb_preds)[0][0]))

    _, att_sub = hyb_attn_m.predict(X_te[sel_ids], verbose=0)
    cls_grid = np.mean(att_sub[:, :, 0, 1:], axis=1).reshape(4, 7, 7)

    fig, axes = plt.subplots(2, 4, figsize=(11.4, 5.3), dpi=260)
    for col_i, tid in enumerate(sel_ids):
        im_g = x_te_01[tid, ..., 0]
        tr_lbl = FASHION_CLASSES[y_test[tid]]
        pr_lbl = FASHION_CLASSES[hyb_preds[tid]]
        cf = float(all_probs["hybrid_conv_vit"][tid, hyb_preds[tid]])
        tag = "Correct" if tr_lbl == pr_lbl else "Ambiguous Failure"

        axes[0, col_i].imshow(im_g, cmap="gray_r")
        axes[0, col_i].set_title(f"True: {tr_lbl}\nPred: {pr_lbl} ({cf*100:.0f}%, {tag})", fontsize=8.3)
        axes[0, col_i].axis("off")

        a7 = cls_grid[col_i]
        a7_n = (a7 - a7.min()) / max(float(a7.max() - a7.min()), 1e-8)
        a28 = tf.image.resize(a7_n[..., None], (IMG_SIZE, IMG_SIZE), method="bilinear").numpy()[..., 0]
        axes[1, col_i].imshow(im_g, cmap="gray")
        axes[1, col_i].imshow(a28, cmap="inferno", alpha=0.50)
        axes[1, col_i].set_title("Hybrid [CLS] Spatial Attention", fontsize=8.3)
        axes[1, col_i].axis("off")

    plt.tight_layout(pad=1.2)
    fig4_path = os.path.join(FIG_DIR, "capstone_fig4_attention_cases.png")
    plt.savefig(fig4_path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "tf_version": tf.__version__,
        "dataset": {
            "name": "Fashion-MNIST (Zalando Research / keras.datasets.fashion_mnist)",
            "img_size": IMG_SIZE,
            "n_train": int(len(X_tr)),
            "n_val": int(len(X_va)),
            "n_test": int(len(X_te)),
            "null_count": null_count,
            "train_mean": round(px_mean, 4),
            "train_std": round(px_std, 4),
            "classes": FASHION_CLASSES,
        },
        "hyperparameters": {
            "embed_dim": EMBED_DIM,
            "num_heads": NUM_HEADS,
            "mlp_dim": MLP_DIM,
            "num_tokens": NUM_PATCHES,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
        },
        "histories": histories,
        "models": all_metrics,
        "figures": {
            "fig1": fig1_path,
            "fig2": fig2_path,
            "fig3": fig3_path,
            "fig4": fig4_path,
        },
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Capstone experiments complete. Saved {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()

"""Aquaguard Edge AI Model Trainer & Exporter.

Trains a compact 7 -> 16 -> 12 -> 4 Multi-Layer Perceptron (MLP) in pure Python
for on-device ESP32 TinyML inference and identical browser-side fallback inference.

Outputs:
  1. esp32_firmware/aquaguard_edge_model.h (C++ header for ESP32)
  2. aquaguard-dashboard/src/edgeAi/modelWeights.json (JSON weights + metrics)
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

SEED = 42
FEATURE_NAMES = [
    "ph",
    "phVoltage",
    "tds",
    "tdsVoltage",
    "flowRate",
    "dPh",
    "dTds",
]
CLASS_NAMES = [
    "Safe / Potable",
    "Caution / Marginal",
    "Contaminated / Non-Potable",
    "Sensor Fault",
]
MODEL_VERSION = "aquaguard-mlp-v1.0"


def expected_ph_voltage(ph: float) -> float:
    """Calibrated 3.3V-scaled pH ADC curve centered at 2.18V (pH 7.0, slope -5.70 pH/V)."""
    return max(0.0, min(3.3, 2.18 + (7.0 - ph) / 5.70))


def expected_tds_voltage(tds: float) -> float:
    """Approximate 3.3V-scaled TDS ADC voltage for 0..1000 ppm."""
    if tds <= 0:
        return 0.0
    # Smooth monotonic approximation inverted from Gravity TDS polynomial
    return max(0.0, min(3.3, (tds / 430.0) * 0.95 + 0.03 * math.sqrt(tds / 100.0)))


def generate_dataset(samples_per_class: int = 750) -> tuple[list[list[float]], list[int]]:
    rng = random.Random(SEED)
    X: list[list[float]] = []
    y: list[int] = []

    # Class 0: Safe / Potable
    for _ in range(samples_per_class):
        ph = rng.uniform(6.6, 8.3)
        ph_v = expected_ph_voltage(ph) + rng.gauss(0.0, 0.04)
        tds = rng.uniform(25.0, 170.0)
        tds_v = expected_tds_voltage(tds) + rng.gauss(0.0, 0.025)
        flow = rng.choice([0.0, rng.uniform(0.8, 12.5)])
        d_ph = rng.gauss(0.0, 0.08)
        d_tds = rng.gauss(0.0, 8.0)
        X.append([ph, max(0.2, min(3.1, ph_v)), tds, max(0.05, min(3.1, tds_v)), flow, d_ph, d_tds])
        y.append(0)

    # Class 1: Caution / Marginal
    for _ in range(samples_per_class):
        mode = rng.choice(["border_ph_low", "border_ph_high", "elevated_tds", "moderate_drift"])
        if mode == "border_ph_low":
            ph = rng.uniform(5.95, 6.55)
            tds = rng.uniform(80.0, 220.0)
            d_ph = rng.uniform(-0.35, 0.15)
            d_tds = rng.gauss(5.0, 12.0)
        elif mode == "border_ph_high":
            ph = rng.uniform(8.45, 9.05)
            tds = rng.uniform(80.0, 220.0)
            d_ph = rng.uniform(-0.15, 0.35)
            d_tds = rng.gauss(5.0, 12.0)
        elif mode == "elevated_tds":
            ph = rng.uniform(6.55, 8.35)
            tds = rng.uniform(178.0, 275.0)
            d_ph = rng.gauss(0.0, 0.1)
            d_tds = rng.uniform(5.0, 32.0)
        else:
            ph = rng.uniform(6.4, 8.6)
            tds = rng.uniform(120.0, 250.0)
            d_ph = rng.choice([-1, 1]) * rng.uniform(0.35, 0.72)
            d_tds = rng.uniform(25.0, 62.0)

        ph_v = expected_ph_voltage(ph) + rng.gauss(0.0, 0.04)
        tds_v = expected_tds_voltage(tds) + rng.gauss(0.0, 0.03)
        flow = rng.choice([0.0, rng.uniform(0.5, 16.0)])
        X.append([ph, max(0.2, min(3.1, ph_v)), tds, max(0.06, min(3.1, tds_v)), flow, d_ph, d_tds])
        y.append(1)

    # Class 2: Contaminated / Non-Potable
    for _ in range(samples_per_class):
        mode = rng.choice(["acidic", "alkaline", "high_tds", "chemical_spike"])
        if mode == "acidic":
            ph = rng.uniform(2.5, 5.85)
            tds = rng.uniform(120.0, 550.0)
            d_ph = rng.uniform(-1.5, 0.2)
            d_tds = rng.uniform(-10.0, 60.0)
        elif mode == "alkaline":
            ph = rng.uniform(9.15, 12.2)
            tds = rng.uniform(140.0, 550.0)
            d_ph = rng.uniform(-0.2, 1.5)
            d_tds = rng.uniform(-10.0, 60.0)
        elif mode == "high_tds":
            ph = rng.uniform(6.0, 8.9)
            tds = rng.uniform(290.0, 920.0)
            d_ph = rng.gauss(0.0, 0.15)
            d_tds = rng.uniform(0.0, 80.0)
        else:
            ph = rng.choice([rng.uniform(4.2, 5.9), rng.uniform(9.0, 10.8)])
            tds = rng.uniform(270.0, 750.0)
            d_ph = rng.choice([-1, 1]) * rng.uniform(0.85, 2.2)
            d_tds = rng.uniform(75.0, 220.0)

        ph_v = expected_ph_voltage(ph) + rng.gauss(0.0, 0.04)
        tds_v = expected_tds_voltage(tds) + rng.gauss(0.0, 0.035)
        flow = rng.uniform(0.0, 18.0)
        X.append([ph, max(0.2, min(3.1, ph_v)), tds, max(0.15, min(3.1, tds_v)), flow, d_ph, d_tds])
        y.append(2)

    # Class 3: Sensor Fault / Probe Anomaly
    for _ in range(samples_per_class):
        fault = rng.choice(["adc_zero", "adc_rail", "ph_mismatch", "tds_mismatch", "out_of_bounds"])
        if fault == "adc_zero":
            ph = rng.uniform(0.0, 14.0)
            ph_v = rng.uniform(0.0, 0.04)
            tds = rng.uniform(0.0, 400.0)
            tds_v = rng.uniform(0.0, 0.025)
            d_ph = rng.gauss(0.0, 0.5)
            d_tds = rng.gauss(0.0, 20.0)
        elif fault == "adc_rail":
            ph = rng.uniform(0.0, 14.0)
            ph_v = rng.uniform(3.22, 3.30)
            tds = rng.uniform(0.0, 500.0)
            tds_v = rng.uniform(3.22, 3.30)
            d_ph = rng.gauss(0.0, 0.5)
            d_tds = rng.gauss(0.0, 20.0)
        elif fault == "ph_mismatch":
            ph = rng.uniform(6.0, 8.5)
            # Voltage claims extreme pH or disconnected floating pin
            ph_v = rng.choice([rng.uniform(0.01, 0.35), rng.uniform(2.85, 3.30)])
            tds = rng.uniform(50.0, 200.0)
            tds_v = expected_tds_voltage(tds) + rng.gauss(0.0, 0.02)
            d_ph = rng.choice([-1, 1]) * rng.uniform(1.5, 4.5)
            d_tds = rng.gauss(0.0, 5.0)
        elif fault == "tds_mismatch":
            ph = rng.uniform(6.5, 8.0)
            ph_v = expected_ph_voltage(ph) + rng.gauss(0.0, 0.03)
            tds = rng.uniform(140.0, 600.0)
            tds_v = rng.uniform(0.0, 0.025)  # Probe disconnected despite high cached/noise reading
            d_ph = rng.gauss(0.0, 0.05)
            d_tds = rng.choice([-1, 1]) * rng.uniform(120.0, 350.0)
        else:
            ph = rng.choice([rng.uniform(-1.0, 0.4), rng.uniform(13.6, 15.0)])
            ph_v = rng.uniform(0.0, 3.3)
            tds = rng.choice([rng.uniform(-50.0, -1.0), rng.uniform(1200.0, 2000.0)])
            tds_v = rng.uniform(0.0, 0.2)
            d_ph = rng.choice([-1, 1]) * rng.uniform(2.0, 6.0)
            d_tds = rng.choice([-1, 1]) * rng.uniform(150.0, 400.0)

        flow = rng.uniform(0.0, 25.0)
        X.append([ph, ph_v, tds, tds_v, flow, d_ph, d_tds])
        y.append(3)

    combined = list(zip(X, y))
    rng.shuffle(combined)
    X_shuf, y_shuf = zip(*combined)
    return list(X_shuf), list(y_shuf)


def compute_norm_stats(X: list[list[float]]) -> tuple[list[float], list[float]]:
    n = len(X)
    d = len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X) / n
        stds.append(max(1e-6, math.sqrt(var)))
    return means, stds


def normalize(X: list[list[float]], means: list[float], stds: list[float]) -> list[list[float]]:
    return [[(row[j] - means[j]) / stds[j] for j in range(len(means))] for row in X]


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


class PurePythonMLP:
    """7 -> 16 -> 12 -> 4 MLP trained with Adam + L2 weight decay."""

    def __init__(self, layer_sizes: list[int], seed: int = SEED):
        self.layer_sizes = layer_sizes
        rng = random.Random(seed)
        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []

        for l in range(len(layer_sizes) - 1):
            in_dim = layer_sizes[l]
            out_dim = layer_sizes[l + 1]
            scale = math.sqrt(2.0 / in_dim)
            W = [[rng.gauss(0.0, scale) for _ in range(in_dim)] for _ in range(out_dim)]
            b = [0.0 for _ in range(out_dim)]
            self.weights.append(W)
            self.biases.append(b)

    def forward(self, x: list[float]) -> tuple[list[list[float]], list[list[float]]]:
        activations = [x]
        pre_activations = []
        curr = x
        num_layers = len(self.weights)
        for l in range(num_layers):
            W = self.weights[l]
            b = self.biases[l]
            z = [sum(W[i][j] * curr[j] for j in range(len(curr))) + b[i] for i in range(len(W))]
            pre_activations.append(z)
            if l < num_layers - 1:
                curr = [v if v > 0.0 else 0.0 for v in z]
            else:
                curr = softmax(z)
            activations.append(curr)
        return activations, pre_activations

    def predict_proba(self, x: list[float]) -> list[float]:
        activations, _ = self.forward(x)
        return activations[-1]

    def fit(
        self,
        X_train: list[list[float]],
        y_train: list[int],
        epochs: int = 85,
        batch_size: int = 32,
        lr: float = 0.008,
        weight_decay: float = 1e-4,
    ) -> list[float]:
        rng = random.Random(SEED)
        num_layers = len(self.weights)

        # Adam state
        mW = [[[0.0] * len(row) for row in W] for W in self.weights]
        vW = [[[0.0] * len(row) for row in W] for W in self.weights]
        mb = [[0.0] * len(b) for b in self.biases]
        vb = [[0.0] * len(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        loss_history: list[float] = []

        indices = list(range(len(X_train)))
        for epoch in range(epochs):
            rng.shuffle(indices)
            epoch_loss = 0.0

            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start : start + batch_size]
                bs = len(batch_idx)
                gW = [[[0.0] * len(row) for row in W] for W in self.weights]
                gb = [[0.0] * len(b) for b in self.biases]

                for idx in batch_idx:
                    x = X_train[idx]
                    target = y_train[idx]
                    acts, pre_acts = self.forward(x)
                    probs = acts[-1]
                    epoch_loss += -math.log(max(1e-12, probs[target]))

                    # Output gradient (softmax + cross-entropy)
                    delta = [probs[k] - (1.0 if k == target else 0.0) for k in range(len(probs))]

                    for l in reversed(range(num_layers)):
                        a_prev = acts[l]
                        for i in range(len(delta)):
                            gb[l][i] += delta[i]
                            for j in range(len(a_prev)):
                                gW[l][i][j] += delta[i] * a_prev[j]

                        if l > 0:
                            W_curr = self.weights[l]
                            z_prev = pre_acts[l - 1]
                            next_delta = [0.0] * len(a_prev)
                            for j in range(len(a_prev)):
                                if z_prev[j] > 0.0:
                                    s = 0.0
                                    for i in range(len(delta)):
                                        s += W_curr[i][j] * delta[i]
                                    next_delta[j] = s
                            delta = next_delta

                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                inv_bs = 1.0 / bs

                for l in range(num_layers):
                    for i in range(len(self.biases[l])):
                        grad_b = gb[l][i] * inv_bs
                        mb[l][i] = beta1 * mb[l][i] + (1.0 - beta1) * grad_b
                        vb[l][i] = beta2 * vb[l][i] + (1.0 - beta2) * (grad_b * grad_b)
                        m_hat = mb[l][i] / bc1
                        v_hat = vb[l][i] / bc2
                        self.biases[l][i] -= lr * m_hat / (math.sqrt(v_hat) + eps)

                        for j in range(len(self.weights[l][i])):
                            grad_w = gW[l][i][j] * inv_bs + weight_decay * self.weights[l][i][j]
                            mW[l][i][j] = beta1 * mW[l][i][j] + (1.0 - beta1) * grad_w
                            vW[l][i][j] = beta2 * vW[l][i][j] + (1.0 - beta2) * (grad_w * grad_w)
                            mw_hat = mW[l][i][j] / bc1
                            vw_hat = vW[l][i][j] / bc2
                            self.weights[l][i][j] -= lr * mw_hat / (math.sqrt(vw_hat) + eps)

            loss_history.append(round(epoch_loss / len(X_train), 5))
        return loss_history


def evaluate(model: PurePythonMLP, X: list[list[float]], y: list[int]) -> tuple[float, list[list[int]]]:
    n_classes = len(CLASS_NAMES)
    cm = [[0] * n_classes for _ in range(n_classes)]
    correct = 0
    for x, target in zip(X, y):
        probs = model.predict_proba(x)
        pred = max(range(n_classes), key=lambda k: probs[k])
        cm[target][pred] += 1
        if pred == target:
            correct += 1
    return correct / len(X), cm


def format_c_array_1d(name: str, vals: list[float]) -> str:
    body = ", ".join(f"{v:.7f}f" for v in vals)
    return f"static const float {name}[{len(vals)}] = {{ {body} }};"


def format_c_array_2d(name: str, mat: list[list[float]]) -> str:
    rows = len(mat)
    cols = len(mat[0])
    lines = [f"static const float {name}[{rows}][{cols}] = {{"]
    for r in mat:
        lines.append("  { " + ", ".join(f"{v:.7f}f" for v in r) + " },")
    lines.append("};")
    return "\n".join(lines)


def export_cpp_header(
    path: Path,
    means: list[float],
    stds: list[float],
    model: PurePythonMLP,
    test_acc: float,
) -> None:
    l0_in, l0_out = model.layer_sizes[0], model.layer_sizes[1]
    l1_out = model.layer_sizes[2]
    l2_out = model.layer_sizes[3]

    header = f"""#ifndef AQUAGUARD_EDGE_MODEL_H
#define AQUAGUARD_EDGE_MODEL_H

// Auto-generated by edge-ai/train_edge_model.py
// Model: {MODEL_VERSION} | Architecture: {l0_in}->{l0_out}->{l1_out}->{l2_out} MLP
// Validation Accuracy: {test_acc * 100:.2f}%

#include <math.h>
#include <stdint.h>

#define AQUAGUARD_NUM_FEATURES {l0_in}
#define AQUAGUARD_H1_SIZE {l0_out}
#define AQUAGUARD_H2_SIZE {l1_out}
#define AQUAGUARD_NUM_CLASSES {l2_out}
#define AQUAGUARD_MODEL_VERSION "{MODEL_VERSION}"

static const char* AQUAGUARD_CLASS_LABELS[AQUAGUARD_NUM_CLASSES] = {{
  "Safe / Potable",
  "Caution / Marginal",
  "Contaminated / Non-Potable",
  "Sensor Fault"
}};

{format_c_array_1d("AQUAGUARD_FEATURE_MEAN", means)}
{format_c_array_1d("AQUAGUARD_FEATURE_STD", stds)}

{format_c_array_2d("AQUAGUARD_W1", model.weights[0])}
{format_c_array_1d("AQUAGUARD_B1", model.biases[0])}

{format_c_array_2d("AQUAGUARD_W2", model.weights[1])}
{format_c_array_1d("AQUAGUARD_B2", model.biases[1])}

{format_c_array_2d("AQUAGUARD_W3", model.weights[2])}
{format_c_array_1d("AQUAGUARD_B3", model.biases[2])}

struct AquaguardEdgeResult {{
  int predictedClass;
  const char* label;
  float confidence;
  float riskScore;
  float probabilities[AQUAGUARD_NUM_CLASSES];
}};

inline AquaguardEdgeResult aquaguardEdgePredict(
    float ph,
    float phVoltage,
    float tds,
    float tdsVoltage,
    float flowRate,
    float dPh,
    float dTds
) {{
  float raw[AQUAGUARD_NUM_FEATURES] = {{ ph, phVoltage, tds, tdsVoltage, flowRate, dPh, dTds }};
  float x[AQUAGUARD_NUM_FEATURES];
  for (int i = 0; i < AQUAGUARD_NUM_FEATURES; i++) {{
    x[i] = (raw[i] - AQUAGUARD_FEATURE_MEAN[i]) / AQUAGUARD_FEATURE_STD[i];
  }}

  float h1[AQUAGUARD_H1_SIZE];
  for (int i = 0; i < AQUAGUARD_H1_SIZE; i++) {{
    float sum = AQUAGUARD_B1[i];
    for (int j = 0; j < AQUAGUARD_NUM_FEATURES; j++) {{
      sum += AQUAGUARD_W1[i][j] * x[j];
    }}
    h1[i] = (sum > 0.0f) ? sum : 0.0f;
  }}

  float h2[AQUAGUARD_H2_SIZE];
  for (int i = 0; i < AQUAGUARD_H2_SIZE; i++) {{
    float sum = AQUAGUARD_B2[i];
    for (int j = 0; j < AQUAGUARD_H1_SIZE; j++) {{
      sum += AQUAGUARD_W2[i][j] * h1[j];
    }}
    h2[i] = (sum > 0.0f) ? sum : 0.0f;
  }}

  float logits[AQUAGUARD_NUM_CLASSES];
  float maxLogit = -1e9f;
  for (int i = 0; i < AQUAGUARD_NUM_CLASSES; i++) {{
    float sum = AQUAGUARD_B3[i];
    for (int j = 0; j < AQUAGUARD_H2_SIZE; j++) {{
      sum += AQUAGUARD_W3[i][j] * h2[j];
    }}
    logits[i] = sum;
    if (sum > maxLogit) maxLogit = sum;
  }}

  float expSum = 0.0f;
  float probs[AQUAGUARD_NUM_CLASSES];
  for (int i = 0; i < AQUAGUARD_NUM_CLASSES; i++) {{
    probs[i] = expf(logits[i] - maxLogit);
    expSum += probs[i];
  }}

  int bestIdx = 0;
  float bestProb = 0.0f;
  for (int i = 0; i < AQUAGUARD_NUM_CLASSES; i++) {{
    probs[i] /= expSum;
    if (probs[i] > bestProb) {{
      bestProb = probs[i];
      bestIdx = i;
    }}
  }}

  // Composite contamination/fault risk score (0-100)
  float risk = (probs[1] * 45.0f) + (probs[2] * 100.0f) + (probs[3] * 85.0f);
  if (risk > 100.0f) risk = 100.0f;
  if (risk < 0.0f) risk = 0.0f;

  AquaguardEdgeResult res;
  res.predictedClass = bestIdx;
  res.label = AQUAGUARD_CLASS_LABELS[bestIdx];
  res.confidence = bestProb;
  res.riskScore = risk;
  for (int i = 0; i < AQUAGUARD_NUM_CLASSES; i++) {{
    res.probabilities[i] = probs[i];
  }}
  return res;
}}

#endif // AQUAGUARD_EDGE_MODEL_H
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header, encoding="utf-8")


def export_json_weights(
    path: Path,
    means: list[float],
    stds: list[float],
    model: PurePythonMLP,
    train_acc: float,
    test_acc: float,
    confusion_matrix: list[list[int]],
) -> None:
    payload = {
        "modelVersion": MODEL_VERSION,
        "architecture": model.layer_sizes,
        "featureNames": FEATURE_NAMES,
        "classNames": CLASS_NAMES,
        "normalization": {
            "mean": [round(v, 7) for v in means],
            "std": [round(v, 7) for v in stds],
        },
        "layers": [
            {
                "weights": [[round(v, 7) for v in row] for row in W],
                "biases": [round(v, 7) for v in b],
                "activation": "relu" if idx < len(model.weights) - 1 else "softmax",
            }
            for idx, (W, b) in enumerate(zip(model.weights, model.biases))
        ],
        "metrics": {
            "trainAccuracy": round(train_acc, 4),
            "testAccuracy": round(test_acc, 4),
            "confusionMatrix": confusion_matrix,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    X, y = generate_dataset(samples_per_class=750)
    split = int(len(X) * 0.8)
    X_train_raw, y_train = X[:split], y[:split]
    X_test_raw, y_test = X[split:], y[split:]

    means, stds = compute_norm_stats(X_train_raw)
    X_train = normalize(X_train_raw, means, stds)
    X_test = normalize(X_test_raw, means, stds)

    model = PurePythonMLP([len(FEATURE_NAMES), 16, 12, len(CLASS_NAMES)], seed=SEED)
    losses = model.fit(X_train, y_train, epochs=85, batch_size=32, lr=0.008)

    train_acc, _ = evaluate(model, X_train, y_train)
    test_acc, cm = evaluate(model, X_test, y_test)

    cpp_path = repo_root / "esp32_firmware" / "aquaguard_edge_model.h"
    sketch_cpp_path = repo_root / "esp32_firmware" / "aquaguard_edge_ai" / "aquaguard_edge_model.h"
    json_path = repo_root / "aquaguard-dashboard" / "src" / "edgeAi" / "modelWeights.json"

    export_cpp_header(cpp_path, means, stds, model, test_acc)
    export_cpp_header(sketch_cpp_path, means, stds, model, test_acc)
    export_json_weights(json_path, means, stds, model, train_acc, test_acc, cm)

    print(f"Trained {MODEL_VERSION} | Final loss: {losses[-1]:.5f}")
    print(f"Train Acc: {train_acc * 100:.2f}% | Test Acc: {test_acc * 100:.2f}%")
    print("Confusion Matrix:", cm)
    print(f"Wrote C++ header: {cpp_path}")
    print(f"Wrote Sketch header: {sketch_cpp_path}")
    print(f"Wrote JS weights: {json_path}")


if __name__ == "__main__":
    main()

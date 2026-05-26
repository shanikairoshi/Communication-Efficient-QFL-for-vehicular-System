"""
NGSIM Accuracy-Controlled Predictive Residual Quantum Federated Learning
=======================================================================

Purpose
-------
This script implements a fast, academically structured QFL prototype for the
Next Generation Simulation (NGSIM) vehicle trajectory dataset.

Research idea
-------------
We compare standard QFL against an accuracy-controlled predictive residual QFL
scheme. Instead of forcing every client to transmit a full local QNN update in
every round, the server predicts each client's next update from previous QFL
behaviour. The client then communicates only the prediction correction
(residual) when necessary. If the prediction error is too large, the client
falls back to a full update to protect accuracy.

This first implementation intentionally avoids a fragile Qiskit dependency and
uses a small exact statevector QNN simulator. This gives quick, reproducible
results while preserving the essential QFL ingredients:

1. angle-encoded classical vehicle features,
2. variational QNN parameters,
3. explicit SPSA learning rate and perturbation,
4. federated client training,
5. non-IID client partitions,
6. communication-cost accounting,
7. accuracy-controlled predictive residual communication.

Recommended quick run
---------------------
python ngsim_accuracy_controlled_predictive_qfl.py \
    --csv /path/to/NGSIM.csv \
    --rows 50000 \
    --samples 600 \
    --n_qubits 2 \
    --clients 3 \
    --rounds 6 \
    --local_iter 12 \
    --out_dir results_ngsim_prqfl

Recommended stronger run
------------------------
python ngsim_accuracy_controlled_predictive_qfl.py \
    --csv /path/to/NGSIM.csv \
    --rows 200000 \
    --samples 1500 \
    --n_qubits 3 \
    --clients 5 \
    --rounds 10 \
    --local_iter 20 \
    --seeds 1 2 3 \
    --out_dir results_ngsim_prqfl_strong

Expected NGSIM columns
----------------------
The official NGSIM trajectory data commonly includes columns such as:
Vehicle_ID, Frame_ID, Global_Time, Local_X, Local_Y, v_Vel, v_Acc, Lane_ID,
Preceding, Following, Space_Headway, Time_Headway.

The loader is tolerant to lowercase and whitespace differences.

Task definition
---------------
Binary lane-change prediction:
label = 1 if a vehicle changes lane within a future horizon, otherwise 0.
The default horizon is 30 frames, approximately 3 seconds for 0.1s trajectory
sampling.

Outputs
-------
- round_metrics.csv
- client_metrics.csv
- summary.csv
- accuracy_curve.png
- communication_curve.png
- residual_curve.png

Author note
-----------
This is a compact research prototype. For a journal-grade extension, repeat
experiments over more seeds, add Qiskit SamplerQNN backend as a second backend,
and compare against FedAvg-QNN, FedProx-QNN, compressed residual QFL, and the
proposed accuracy-controlled predictive residual QFL.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Reproducibility utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> np.random.Generator:
    """Set NumPy global seed and return a local random generator."""
    np.random.seed(seed)
    return np.random.default_rng(seed)


# -----------------------------------------------------------------------------
# Data preprocessing for NGSIM
# -----------------------------------------------------------------------------


def normalise_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names while preserving the original table values."""
    out = df.copy()
    out.columns = [str(c).strip().replace(" ", "_") for c in out.columns]
    return out


def find_col(df: pd.DataFrame, candidates: Sequence[str]) -> str:
    """Find a column using case-insensitive candidate names."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().strip().replace(" ", "_")
        if key in lower_map:
            return lower_map[key]
    raise KeyError(
        f"None of the candidate columns {candidates} found. Available columns: {list(df.columns)[:30]}..."
    )


def load_ngsim_csv(csv_path: str, rows: Optional[int] = None) -> pd.DataFrame:
    """Load a NGSIM CSV file. For speed, optionally read only the first N rows."""
    csv_path = str(csv_path)
    if rows is not None and rows > 0:
        df = pd.read_csv(csv_path, nrows=rows)
    else:
        df = pd.read_csv(csv_path)
    return normalise_column_names(df)


def build_lane_change_dataset(
    df: pd.DataFrame,
    horizon_frames: int = 30,
    max_samples: int = 600,
    n_qubits: int = 2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], pd.DataFrame]:
    """
    Build a compact binary classification dataset from NGSIM trajectories.

    Label definition:
        y = 1 if Lane_ID changes within `horizon_frames` for the same vehicle.
        y = 0 otherwise.

    To avoid an extremely imbalanced classification task, the function performs
    class balancing after label construction. This is important because lane
    changes are much rarer than lane keeping in trajectory data.
    """
    rng = set_seed(seed)

    vehicle_col = find_col(df, ["Vehicle_ID", "Vehicle_ID ", "vehicle_id", "veh_id"])
    frame_col = find_col(df, ["Frame_ID", "frame_id"])
    lane_col = find_col(df, ["Lane_ID", "lane_id"])

    # Candidate features commonly available in NGSIM. Missing ones are ignored.
    feature_candidates = [
        ["Local_X", "local_x"],
        ["Local_Y", "local_y"],
        ["v_Vel", "Velocity", "speed", "v_vel"],
        ["v_Acc", "Acceleration", "acc", "v_acc"],
        ["Lane_ID", "lane_id"],
        ["Space_Headway", "space_headway", "s_headway"],
        ["Time_Headway", "time_headway", "t_headway"],
        ["v_Length", "vehicle_length", "v_length"],
        ["v_Width", "vehicle_width", "v_width"],
    ]

    feature_cols = []
    for candidates in feature_candidates:
        try:
            c = find_col(df, candidates)
            if c not in feature_cols:
                feature_cols.append(c)
        except KeyError:
            pass

    required_min_features = 3
    if len(feature_cols) < required_min_features:
        raise ValueError(
            f"Only found {len(feature_cols)} usable features: {feature_cols}. "
            "Please inspect your NGSIM file columns."
        )

    work = df[[vehicle_col, frame_col, lane_col] + feature_cols].copy()
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    work = work.sort_values([vehicle_col, frame_col]).reset_index(drop=True)

    # Future lane after horizon_frames for the same vehicle.
    work["Future_Lane_ID"] = work.groupby(vehicle_col)[lane_col].shift(-horizon_frames)
    work = work.dropna(subset=["Future_Lane_ID"])

    work["lane_change_label"] = (work["Future_Lane_ID"].astype(int) != work[lane_col].astype(int)).astype(int)

    # Remove possible duplicated feature columns caused by lane_col already in feature_cols.
    feature_cols = list(dict.fromkeys(feature_cols))

    # Class balancing for quick and meaningful learning.
    pos = work[work["lane_change_label"] == 1]
    neg = work[work["lane_change_label"] == 0]

    if len(pos) == 0 or len(neg) == 0:
        raise ValueError(
            "The constructed lane-change label has only one class. "
            "Try increasing --rows or reducing/increasing --horizon_frames."
        )

    per_class = min(len(pos), len(neg), max_samples // 2)
    if per_class < 30:
        raise ValueError(
            f"Only {per_class} samples per class available after balancing. "
            "Use more rows or adjust the lane-change horizon."
        )

    pos_s = pos.sample(n=per_class, random_state=seed)
    neg_s = neg.sample(n=per_class, random_state=seed)
    data = pd.concat([pos_s, neg_s], axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    X_raw = data[feature_cols].astype(float).to_numpy()
    y = data["lane_change_label"].astype(int).to_numpy()
    vehicle_ids = data[vehicle_col].to_numpy()

    # Standardize and compress to n_qubits features for angle encoding.
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw)

    pca = PCA(n_components=n_qubits, random_state=seed)
    X_pca = pca.fit_transform(X_std)

    # Map each feature dimension to [-pi, pi] for angle encoding.
    angle_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_angles = angle_scaler.fit_transform(X_pca)

    return X_angles.astype(float), y.astype(int), vehicle_ids, feature_cols, data


def split_by_vehicle(
    X: np.ndarray,
    y: np.ndarray,
    vehicle_ids: np.ndarray,
    test_size: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train/test split at vehicle level to reduce trajectory leakage."""
    unique_vehicles = np.unique(vehicle_ids)
    train_veh, test_veh = train_test_split(unique_vehicles, test_size=test_size, random_state=seed)

    train_mask = np.isin(vehicle_ids, train_veh)
    test_mask = np.isin(vehicle_ids, test_veh)

    # If vehicle-level split accidentally produces a single class, fallback to stratified row split.
    if len(np.unique(y[train_mask])) < 2 or len(np.unique(y[test_mask])) < 2:
        idx = np.arange(len(y))
        train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    return X[train_mask], X[test_mask], y[train_mask], y[test_mask]


def make_dirichlet_clients(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int = 3,
    alpha: float = 0.5,
    min_client_size: int = 20,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create non-IID client splits using label-skew Dirichlet partitioning.

    alpha small  -> stronger non-IID.
    alpha large  -> more IID-like.
    """
    rng = np.random.default_rng(seed)
    labels = np.unique(y)

    for attempt in range(100):
        client_indices = [[] for _ in range(num_clients)]
        for label in labels:
            idx = np.where(y == label)[0]
            rng.shuffle(idx)
            proportions = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(proportions)[:-1] * len(idx)).astype(int)
            parts = np.split(idx, cuts)
            for cid, part in enumerate(parts):
                client_indices[cid].extend(part.tolist())

        sizes = [len(v) for v in client_indices]
        if min(sizes) >= min_client_size:
            clients = []
            for cid in range(num_clients):
                idx = np.array(client_indices[cid], dtype=int)
                rng.shuffle(idx)
                clients.append((X[idx], y[idx]))
            return clients

    # Fallback: equal shuffled split.
    idx_all = np.arange(len(y))
    rng.shuffle(idx_all)
    parts = np.array_split(idx_all, num_clients)
    return [(X[p], y[p]) for p in parts]


# -----------------------------------------------------------------------------
# Small exact statevector QNN
# -----------------------------------------------------------------------------


def wrap_pi(x: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""
    return (x + np.pi) % (2 * np.pi) - np.pi


def ry(theta: float) -> np.ndarray:
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex
    )


def apply_one_qubit_gate(state: np.ndarray, gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Apply a one-qubit gate to a full statevector using tensor reshaping."""
    tensor = state.reshape([2] * n_qubits)
    tensor = np.moveaxis(tensor, qubit, 0)
    tensor = np.tensordot(gate, tensor, axes=([1], [0]))
    tensor = np.moveaxis(tensor, 0, qubit)
    return tensor.reshape(-1)


def apply_cnot(state: np.ndarray, control: int, target: int, n_qubits: int) -> np.ndarray:
    """Apply CNOT to a statevector. Qubit indexing follows tensor-axis order."""
    out = np.zeros_like(state)
    for basis_index, amp in enumerate(state):
        bits = list(format(basis_index, f"0{n_qubits}b"))
        if bits[control] == "1":
            bits[target] = "0" if bits[target] == "1" else "1"
        new_index = int("".join(bits), 2)
        out[new_index] += amp
    return out


@dataclass
class QNNConfig:
    n_qubits: int = 2
    ansatz_layers: int = 2

    @property
    def n_params(self) -> int:
        # Two rotations Ry/Rz per qubit per layer.
        return self.ansatz_layers * self.n_qubits * 2


class StatevectorQNN:
    """
    Compact binary QNN classifier.

    Encoding:
        For each feature x_q, apply Ry(x_q) and Rz(0.5*x_q^2) to qubit q.

    Ansatz:
        Repeated layers of trainable Ry/Rz rotations plus nearest-neighbour CNOTs.

    Output:
        p(y=1 | x, theta) = (1 - <Z_0>) / 2.
    """

    def __init__(self, cfg: QNNConfig):
        self.cfg = cfg
        self.n = cfg.n_qubits
        self.dim = 2 ** self.n

    def forward_one(self, x: np.ndarray, theta: np.ndarray) -> float:
        state = np.zeros(self.dim, dtype=complex)
        state[0] = 1.0

        # Angle encoding.
        for q in range(self.n):
            state = apply_one_qubit_gate(state, ry(float(x[q])), q, self.n)
            state = apply_one_qubit_gate(state, rz(float(0.5 * x[q] * x[q])), q, self.n)

        # Variational ansatz.
        p = 0
        for _layer in range(self.cfg.ansatz_layers):
            for q in range(self.n):
                state = apply_one_qubit_gate(state, ry(float(theta[p])), q, self.n)
                p += 1
                state = apply_one_qubit_gate(state, rz(float(theta[p])), q, self.n)
                p += 1
            for q in range(self.n - 1):
                state = apply_cnot(state, q, q + 1, self.n)
            if self.n > 2:
                state = apply_cnot(state, self.n - 1, 0, self.n)

        # Expectation of Z on qubit 0.
        exp_z = 0.0
        probs = np.abs(state) ** 2
        for basis_index, prob in enumerate(probs):
            bit = format(basis_index, f"0{self.n}b")[0]
            z_val = 1.0 if bit == "0" else -1.0
            exp_z += z_val * prob

        p1 = (1.0 - exp_z) / 2.0
        return float(np.clip(p1, 1e-7, 1.0 - 1e-7))

    def predict_proba(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        p1 = np.array([self.forward_one(x, theta) for x in X], dtype=float)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X, theta)[:, 1] >= 0.5).astype(int)

    def bce_loss(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
        p = self.predict_proba(X, theta)[:, 1]
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# -----------------------------------------------------------------------------
# Explicit SPSA optimizer
# -----------------------------------------------------------------------------


@dataclass
class SPSAConfig:
    local_iter: int = 12
    learning_rate: float = 0.08
    perturbation: float = 0.12
    lr_decay: float = 0.0
    pert_decay: float = 0.0
    batch_size: int = 48
    max_step_norm: float = 0.35


def spsa_train(
    qnn: StatevectorQNN,
    X: np.ndarray,
    y: np.ndarray,
    theta0: np.ndarray,
    cfg: SPSAConfig,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Train local QNN parameters using explicit SPSA.

    We do not use automatic/default calibration. This is important because in
    QFL experiments default SPSA calibration can be unstable across small,
    non-IID clients.
    """
    rng = np.random.default_rng(seed)
    theta = theta0.copy()
    n = len(theta)
    losses = []

    for k in range(cfg.local_iter):
        lr_k = cfg.learning_rate / ((k + 1) ** cfg.lr_decay)
        pert_k = cfg.perturbation / ((k + 1) ** cfg.pert_decay)

        if len(y) > cfg.batch_size:
            batch_idx = rng.choice(len(y), size=cfg.batch_size, replace=False)
            Xb, yb = X[batch_idx], y[batch_idx]
        else:
            Xb, yb = X, y

        delta = rng.choice([-1.0, 1.0], size=n)
        loss_plus = qnn.bce_loss(Xb, yb, wrap_pi(theta + pert_k * delta))
        loss_minus = qnn.bce_loss(Xb, yb, wrap_pi(theta - pert_k * delta))
        grad_hat = ((loss_plus - loss_minus) / (2.0 * pert_k)) * delta

        step = -lr_k * grad_hat
        step_norm = np.linalg.norm(step)
        if step_norm > cfg.max_step_norm:
            step = step * (cfg.max_step_norm / (step_norm + 1e-12))

        theta = wrap_pi(theta + step)
        losses.append(qnn.bce_loss(Xb, yb, theta))

    return theta, {
        "loss_first": float(losses[0]) if losses else np.nan,
        "loss_last": float(losses[-1]) if losses else np.nan,
        "loss_delta": float(losses[-1] - losses[0]) if len(losses) > 1 else 0.0,
        "mean_loss": float(np.mean(losses)) if losses else np.nan,
    }


# -----------------------------------------------------------------------------
# Predictive residual communication layer
# -----------------------------------------------------------------------------


@dataclass
class PredictiveConfig:
    warmup_rounds: int = 2
    ema_rho: float = 0.70
    residual_small: float = 0.06
    residual_large: float = 0.35
    full_update_period: int = 4
    prediction_shrink: float = 0.75
    use_topk_residual: bool = True
    residual_topk_frac: float = 0.50


@dataclass
class FederatedConfig:
    clients: int = 3
    rounds: int = 6
    aggregation: str = "fedavg"
    seed: int = 42


@dataclass
class CommunicationCost:
    full_value_cost: float = 32.0       # proxy: 32 bits per transmitted parameter value
    residual_value_cost: float = 16.0   # proxy: quantized residual value cost
    metadata_cost: float = 64.0         # small scalar statistics / flags
    teleport_ebit_cost: float = 1.0     # ebits per active residual dimension proxy


def sparsify_topk(vec: np.ndarray, frac: float) -> Tuple[np.ndarray, int]:
    """Keep only the top-k absolute entries of a vector."""
    if frac >= 1.0:
        return vec.copy(), len(vec)
    k = max(1, int(math.ceil(frac * len(vec))))
    idx = np.argsort(np.abs(vec))[-k:]
    out = np.zeros_like(vec)
    out[idx] = vec[idx]
    return out, k


class UpdatePredictor:
    """
    Client-wise exponential moving average predictor.

    The predictor stores the server-side belief about each client's next update.
    It is deliberately simple for the first paper prototype. More advanced
    predictors, such as ridge regression or GRU, can be inserted later.
    """

    def __init__(self, num_clients: int, n_params: int, rho: float):
        self.num_clients = num_clients
        self.n_params = n_params
        self.rho = rho
        self.pred = {cid: np.zeros(n_params, dtype=float) for cid in range(num_clients)}
        self.has_history = {cid: False for cid in range(num_clients)}

    def predict(self, cid: int) -> np.ndarray:
        return self.pred[cid].copy()

    def update(self, cid: int, actual_update: np.ndarray) -> None:
        if not self.has_history[cid]:
            self.pred[cid] = actual_update.copy()
            self.has_history[cid] = True
        else:
            self.pred[cid] = wrap_pi(self.rho * actual_update + (1.0 - self.rho) * self.pred[cid])


def evaluate_model(qnn: StatevectorQNN, theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    pred = qnn.predict(X, theta)
    proba = qnn.predict_proba(X, theta)[:, 1]
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    try:
        if len(np.unique(y)) == 2:
            out["auc"] = float(roc_auc_score(y, proba))
        else:
            out["auc"] = np.nan
    except Exception:
        out["auc"] = np.nan
    return out


def client_weights(clients: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    sizes = np.array([len(yc) for _, yc in clients], dtype=float)
    return sizes / sizes.sum()


def aggregate_updates(global_theta: np.ndarray, updates: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    stacked = np.vstack(updates)
    avg_update = np.sum(weights[:, None] * stacked, axis=0)
    return wrap_pi(global_theta + avg_update)


def run_federated_experiment(
    method: str,
    qnn: StatevectorQNN,
    clients: List[Tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    fed_cfg: FederatedConfig,
    spsa_cfg: SPSAConfig,
    pred_cfg: PredictiveConfig,
    comm_cfg: CommunicationCost,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Run either:
        - method='tuned_qfl': full update every client every round.
        - method='predictive_residual_qfl': accuracy-controlled predictive residual communication.
    """
    assert method in {"tuned_qfl", "predictive_residual_qfl"}

    rng = np.random.default_rng(seed)
    n_params = qnn.cfg.n_params
    global_theta = rng.uniform(low=-0.05, high=0.05, size=n_params)
    w_clients = client_weights(clients)
    predictor = UpdatePredictor(len(clients), n_params, pred_cfg.ema_rho)

    round_rows = []
    client_rows = []

    for t in range(1, fed_cfg.rounds + 1):
        reconstructed_updates = []
        full_updates = []
        round_bits = 0.0
        round_ebits = 0.0
        residual_norms = []
        mode_counts = {"full": 0, "prediction_only": 0, "residual": 0, "full_fallback": 0}

        for cid, (Xc, yc) in enumerate(clients):
            local_theta, train_info = spsa_train(
                qnn=qnn,
                X=Xc,
                y=yc,
                theta0=global_theta,
                cfg=spsa_cfg,
                seed=seed + 1000 * t + cid,
            )

            actual_update = wrap_pi(local_theta - global_theta)
            full_updates.append(actual_update)

            # Default tuned QFL: always send the full update.
            if method == "tuned_qfl":
                reconstructed = actual_update.copy()
                mode = "full"
                sent_values = n_params
                bits = n_params * comm_cfg.full_value_cost
                ebits = 0.0

            else:
                pred_update = predictor.predict(cid)
                residual = wrap_pi(actual_update - pred_update)
                r_norm = float(np.linalg.norm(residual))
                residual_norms.append(r_norm)

                force_full = (t <= pred_cfg.warmup_rounds) or (
                    pred_cfg.full_update_period > 0 and t % pred_cfg.full_update_period == 0
                )

                if force_full:
                    # Warm-up and periodic full updates prevent long-term prediction drift.
                    reconstructed = actual_update.copy()
                    mode = "full"
                    sent_values = n_params
                    bits = n_params * comm_cfg.full_value_cost + comm_cfg.metadata_cost
                    ebits = 0.0

                elif r_norm <= pred_cfg.residual_small:
                    # Prediction is reliable enough. No vector communication.
                    reconstructed = pred_cfg.prediction_shrink * pred_update
                    mode = "prediction_only"
                    sent_values = 0
                    bits = comm_cfg.metadata_cost
                    ebits = 0.0

                elif r_norm <= pred_cfg.residual_large:
                    # Send only a sparse residual correction.
                    if pred_cfg.use_topk_residual:
                        residual_to_send, sent_values = sparsify_topk(residual, pred_cfg.residual_topk_frac)
                    else:
                        residual_to_send, sent_values = residual, n_params
                    reconstructed = wrap_pi(pred_update + residual_to_send)
                    mode = "residual"
                    bits = sent_values * comm_cfg.residual_value_cost + comm_cfg.metadata_cost
                    ebits = 0.0

                else:
                    # Accuracy protection: if prediction is very wrong, do not trust it.
                    reconstructed = actual_update.copy()
                    mode = "full_fallback"
                    sent_values = n_params
                    bits = n_params * comm_cfg.full_value_cost + comm_cfg.metadata_cost
                    # This is where a teleportation-assisted residual/full correction can be
                    # inserted later. We currently log the equivalent ebit demand as a proxy.
                    ebits = n_params * comm_cfg.teleport_ebit_cost

                round_bits += bits
                round_ebits += ebits

            reconstructed_updates.append(reconstructed)
            mode_counts[mode] += 1

            # Update predictor using the actual update after the round. In a real protocol,
            # this can be updated exactly for full/fallback rounds and approximately for
            # residual rounds. For simulation analysis, we use actual_update to study the
            # best possible predictor state.
            predictor.update(cid, actual_update)

            client_eval = evaluate_model(qnn, local_theta, Xc, yc)
            client_rows.append(
                {
                    "method": method,
                    "round": t,
                    "client_id": cid,
                    "client_size": len(yc),
                    "client_pos_rate": float(np.mean(yc)),
                    "mode": mode,
                    "sent_values": int(sent_values),
                    "bits": float(bits),
                    "ebits_proxy": float(ebits),
                    "update_norm": float(np.linalg.norm(actual_update)),
                    "residual_norm": float(np.linalg.norm(wrap_pi(actual_update - predictor.predict(cid)))),
                    **{f"local_{k}": v for k, v in client_eval.items()},
                    **train_info,
                }
            )

        global_theta = aggregate_updates(global_theta, reconstructed_updates, w_clients)
        test_eval = evaluate_model(qnn, global_theta, X_test, y_test)

        round_rows.append(
            {
                "method": method,
                "round": t,
                "bits": float(round_bits),
                "cumulative_bits": float(round_bits + (round_rows[-1]["cumulative_bits"] if round_rows else 0.0)),
                "ebits_proxy": float(round_ebits),
                "cumulative_ebits_proxy": float(round_ebits + (round_rows[-1]["cumulative_ebits_proxy"] if round_rows else 0.0)),
                "mean_residual_norm": float(np.mean(residual_norms)) if residual_norms else np.nan,
                "full_count": mode_counts["full"],
                "prediction_only_count": mode_counts["prediction_only"],
                "residual_count": mode_counts["residual"],
                "full_fallback_count": mode_counts["full_fallback"],
                **test_eval,
            }
        )

    return pd.DataFrame(round_rows), pd.DataFrame(client_rows), global_theta


# -----------------------------------------------------------------------------
# Plotting and experiment orchestration
# -----------------------------------------------------------------------------


def plot_metric(df: pd.DataFrame, metric: str, out_path: Path, ylabel: str) -> None:
    plt.figure(figsize=(5, 4))
    for method, g in df.groupby("method"):
        plt.plot(g["round"], g[metric], marker="o", label=method)
    plt.xlabel("Communication round", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_all(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rounds = []
    all_clients = []
    summaries = []

    for seed in args.seeds:
        print(f"\n=== Seed {seed} ===")
        df = load_ngsim_csv(args.csv, rows=args.rows)
        X, y, vehicle_ids, feature_cols, compact_df = build_lane_change_dataset(
            df=df,
            horizon_frames=args.horizon_frames,
            max_samples=args.samples,
            n_qubits=args.n_qubits,
            seed=seed,
        )
        X_train, X_test, y_train, y_test = split_by_vehicle(X, y, vehicle_ids, seed=seed)
        clients = make_dirichlet_clients(
            X_train,
            y_train,
            num_clients=args.clients,
            alpha=args.dirichlet_alpha,
            min_client_size=max(10, args.samples // (args.clients * 20)),
            seed=seed,
        )

        qnn_cfg = QNNConfig(n_qubits=args.n_qubits, ansatz_layers=args.ansatz_layers)
        qnn = StatevectorQNN(qnn_cfg)

        fed_cfg = FederatedConfig(clients=args.clients, rounds=args.rounds, seed=seed)
        spsa_cfg = SPSAConfig(
            local_iter=args.local_iter,
            learning_rate=args.learning_rate,
            perturbation=args.perturbation,
            lr_decay=args.lr_decay,
            pert_decay=args.pert_decay,
            batch_size=args.batch_size,
            max_step_norm=args.max_step_norm,
        )
        pred_cfg = PredictiveConfig(
            warmup_rounds=args.warmup_rounds,
            ema_rho=args.ema_rho,
            residual_small=args.residual_small,
            residual_large=args.residual_large,
            full_update_period=args.full_update_period,
            prediction_shrink=args.prediction_shrink,
            use_topk_residual=True,
            residual_topk_frac=args.residual_topk_frac,
        )
        comm_cfg = CommunicationCost()

        dataset_info = {
            "seed": seed,
            "feature_cols": feature_cols,
            "n_total": int(len(y)),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "pos_rate_total": float(np.mean(y)),
            "pos_rate_train": float(np.mean(y_train)),
            "pos_rate_test": float(np.mean(y_test)),
            "client_sizes": [int(len(cy)) for _, cy in clients],
            "client_pos_rates": [float(np.mean(cy)) for _, cy in clients],
            "qnn_config": asdict(qnn_cfg),
            "spsa_config": asdict(spsa_cfg),
            "predictive_config": asdict(pred_cfg),
        }
        with open(out_dir / f"dataset_info_seed{seed}.json", "w", encoding="utf-8") as f:
            json.dump(dataset_info, f, indent=2)

        for method in ["tuned_qfl", "predictive_residual_qfl"]:
            print(f"Running {method}...")
            round_df, client_df, theta_final = run_federated_experiment(
                method=method,
                qnn=qnn,
                clients=clients,
                X_test=X_test,
                y_test=y_test,
                fed_cfg=fed_cfg,
                spsa_cfg=spsa_cfg,
                pred_cfg=pred_cfg,
                comm_cfg=comm_cfg,
                seed=seed,
            )
            round_df["seed"] = seed
            client_df["seed"] = seed
            all_rounds.append(round_df)
            all_clients.append(client_df)

            last = round_df.iloc[-1].to_dict()
            summaries.append(
                {
                    "seed": seed,
                    "method": method,
                    "final_accuracy": last["accuracy"],
                    "final_balanced_accuracy": last["balanced_accuracy"],
                    "final_f1": last["f1"],
                    "final_auc": last["auc"],
                    "total_bits": last["cumulative_bits"],
                    "total_ebits_proxy": last["cumulative_ebits_proxy"],
                    "final_round": int(last["round"]),
                }
            )
            print(
                f"  final acc={last['accuracy']:.3f}, bal_acc={last['balanced_accuracy']:.3f}, "
                f"F1={last['f1']:.3f}, bits={last['cumulative_bits']:.0f}"
            )

    round_all = pd.concat(all_rounds, axis=0, ignore_index=True)
    client_all = pd.concat(all_clients, axis=0, ignore_index=True)
    summary = pd.DataFrame(summaries)

    round_all.to_csv(out_dir / "round_metrics.csv", index=False)
    client_all.to_csv(out_dir / "client_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Aggregate curves across seeds for plotting.
    curve = (
        round_all.groupby(["method", "round"], as_index=False)
        .agg(
            accuracy=("accuracy", "mean"),
            balanced_accuracy=("balanced_accuracy", "mean"),
            f1=("f1", "mean"),
            cumulative_bits=("cumulative_bits", "mean"),
            mean_residual_norm=("mean_residual_norm", "mean"),
            prediction_only_count=("prediction_only_count", "mean"),
            residual_count=("residual_count", "mean"),
            full_fallback_count=("full_fallback_count", "mean"),
        )
    )
    curve.to_csv(out_dir / "round_metrics_mean.csv", index=False)

    plot_metric(curve, "balanced_accuracy", out_dir / "accuracy_curve.png", "Balanced accuracy")
    plot_metric(curve, "cumulative_bits", out_dir / "communication_curve.png", "Cumulative communication cost")
    plot_metric(curve, "mean_residual_norm", out_dir / "residual_curve.png", "Mean residual norm")

    print("\n=== Summary ===")
    print(summary.groupby("method").agg(["mean", "std"]))
    print(f"\nSaved results to: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NGSIM accuracy-controlled predictive residual QFL prototype"
    )
    parser.add_argument("--csv", type=str, required=True, help="Path to NGSIM trajectory CSV file")
    parser.add_argument("--rows", type=int, default=50000, help="Rows to read from large NGSIM CSV")
    parser.add_argument("--samples", type=int, default=600, help="Balanced samples after label construction")
    parser.add_argument("--horizon_frames", type=int, default=30, help="Future horizon for lane-change label")
    parser.add_argument("--n_qubits", type=int, default=2, choices=[2, 3, 4], help="Number of QNN input qubits")
    parser.add_argument("--ansatz_layers", type=int, default=2, help="Variational ansatz depth")
    parser.add_argument("--clients", type=int, default=3, help="Number of federated clients")
    parser.add_argument("--rounds", type=int, default=6, help="Communication rounds")
    parser.add_argument("--local_iter", type=int, default=12, help="SPSA iterations per local client update")
    parser.add_argument("--learning_rate", type=float, default=0.08, help="Explicit SPSA learning rate")
    parser.add_argument("--perturbation", type=float, default=0.12, help="Explicit SPSA perturbation")
    parser.add_argument("--lr_decay", type=float, default=0.0, help="SPSA learning-rate decay exponent")
    parser.add_argument("--pert_decay", type=float, default=0.0, help="SPSA perturbation decay exponent")
    parser.add_argument("--batch_size", type=int, default=48, help="Local SPSA minibatch size")
    parser.add_argument("--max_step_norm", type=float, default=0.35, help="Maximum SPSA parameter step norm")
    parser.add_argument("--dirichlet_alpha", type=float, default=0.5, help="Non-IID label-skew strength")
    parser.add_argument("--warmup_rounds", type=int, default=2, help="Full-update warm-up rounds")
    parser.add_argument("--ema_rho", type=float, default=0.70, help="EMA predictor weight for latest update")
    parser.add_argument("--residual_small", type=float, default=0.06, help="Prediction-only residual threshold")
    parser.add_argument("--residual_large", type=float, default=0.35, help="Full fallback residual threshold")
    parser.add_argument("--full_update_period", type=int, default=4, help="Periodic full update interval")
    parser.add_argument("--prediction_shrink", type=float, default=0.75, help="Shrink predicted-only updates for stability")
    parser.add_argument("--residual_topk_frac", type=float, default=0.50, help="Fraction of residual entries sent")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1], help="Random seeds")
    parser.add_argument("--out_dir", type=str, default="results_ngsim_prqfl", help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    run_all(parse_args())

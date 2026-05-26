
"""
Processed-NGSIM Accuracy-Controlled Predictive Residual QFL
==========================================================

This version is designed for your already processed NGSIM files:

    NGSIM/processed/ngsim_encoded_train.csv
    NGSIM/processed/ngsim_encoded_test.csv

Expected columns:
    x1, x2, x3, x4, target, client_id

The code uses:
    - encoded vehicle-level NGSIM features,
    - target for binary classification,
    - client_id for federated client partitions,
    - explicit SPSA learning rate and perturbation,
    - a compact statevector QNN,
    - tuned QFL baseline,
    - accuracy-controlled predictive residual QFL.

Core idea:
    Instead of every client sending the full local QNN update in every round,
    the server predicts each client's update from previous behaviour. The
    client sends only the residual correction when needed. If prediction error
    is too large, the client falls back to a full update to protect accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler


# =============================================================================
# 1. Configuration
# =============================================================================

@dataclass
class DataConfig:
    train_csv: str = r"NGSIM\processed\ngsim_encoded_train.csv"
    test_csv: str = r"NGSIM\processed\ngsim_encoded_test.csv"
    target_col: str = "target"
    client_col: str = "client_id"
    feature_prefix: str = "x"
    n_qubits: int = 4
    values_already_angles: bool = False
    # If False, features are rescaled to [-pi, pi] using train-set statistics.


@dataclass
class QNNConfig:
    n_qubits: int = 4
    ansatz_layers: int = 2

    @property
    def n_params(self) -> int:
        # Trainable Ry/Rz per qubit per layer.
        return self.ansatz_layers * self.n_qubits * 2


@dataclass
class SPSAConfig:
    local_iter: int = 12
    learning_rate: float = 0.08
    perturbation: float = 0.12
    lr_decay: float = 0.0
    pert_decay: float = 0.0
    batch_size: int = 48
    max_step_norm: float = 0.35


@dataclass
class PredictiveConfig:
    warmup_rounds: int = 2
    ema_rho: float = 0.70
    residual_small: float = 0.06
    residual_large: float = 0.35
    full_update_period: int = 4
    prediction_shrink: float = 0.75
    residual_topk_frac: float = 0.50


@dataclass
class FederatedConfig:
    rounds: int = 8
    seed: int = 42


@dataclass
class CommunicationCost:
    full_value_cost: float = 32.0
    residual_value_cost: float = 16.0
    metadata_cost: float = 64.0
    teleport_ebit_cost: float = 1.0


# =============================================================================
# 2. Utility functions
# =============================================================================

def set_seed(seed: int) -> np.random.Generator:
    np.random.seed(seed)
    return np.random.default_rng(seed)


def wrap_pi(x: np.ndarray) -> np.ndarray:
    """Wrap QNN angle parameters to [-pi, pi)."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def detect_feature_cols(df: pd.DataFrame, prefix: str = "x") -> List[str]:
    """Find feature columns x1, x2, ... and sort them numerically."""
    cols = []
    for c in df.columns:
        cs = str(c)
        if cs.startswith(prefix):
            suffix = cs[len(prefix):]
            if suffix.isdigit():
                cols.append(cs)
    cols = sorted(cols, key=lambda c: int(c[len(prefix):]))
    if not cols:
        raise ValueError(f"No feature columns found using prefix '{prefix}'. Available columns: {list(df.columns)}")
    return cols


# =============================================================================
# 3. Load processed NGSIM data
# =============================================================================

def load_processed_ngsim(cfg: DataConfig):
    """
    Load your processed train/test files.

    Expected train/test columns:
        x1, x2, x3, x4, target, client_id

    If values_already_angles=False, x1..x4 are rescaled to [-pi, pi].
    This is recommended unless you explicitly saved them as angle features.
    """
    train_df = pd.read_csv(cfg.train_csv)
    test_df = pd.read_csv(cfg.test_csv)

    feature_cols = detect_feature_cols(train_df, cfg.feature_prefix)
    feature_cols = feature_cols[:cfg.n_qubits]

    required = feature_cols + [cfg.target_col]
    if cfg.client_col not in train_df.columns:
        raise ValueError(f"Train file must contain '{cfg.client_col}' for federated client splits.")
    for col in required:
        if col not in train_df.columns:
            raise ValueError(f"Missing column '{col}' in train file.")
        if col not in test_df.columns:
            raise ValueError(f"Missing column '{col}' in test file.")

    X_train_raw = train_df[feature_cols].astype(float).to_numpy()
    X_test_raw = test_df[feature_cols].astype(float).to_numpy()

    if cfg.values_already_angles:
        X_train = np.clip(X_train_raw, -np.pi, np.pi)
        X_test = np.clip(X_test_raw, -np.pi, np.pi)
    else:
        scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)
        X_train = np.clip(X_train, -np.pi, np.pi)
        X_test = np.clip(X_test, -np.pi, np.pi)

    y_train = train_df[cfg.target_col].astype(int).to_numpy()
    y_test = test_df[cfg.target_col].astype(int).to_numpy()

    clients = []
    client_ids = sorted(train_df[cfg.client_col].unique())
    for cid in client_ids:
        sub = train_df[train_df[cfg.client_col] == cid]
        Xc_raw = sub[feature_cols].astype(float).to_numpy()
        if cfg.values_already_angles:
            Xc = np.clip(Xc_raw, -np.pi, np.pi)
        else:
            Xc = scaler.transform(Xc_raw)
            Xc = np.clip(Xc, -np.pi, np.pi)
        yc = sub[cfg.target_col].astype(int).to_numpy()
        clients.append((int(cid), Xc, yc))

    info = {
        "feature_cols": feature_cols,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "target_distribution_train": train_df[cfg.target_col].value_counts().to_dict(),
        "target_distribution_test": test_df[cfg.target_col].value_counts().to_dict(),
        "client_sizes": {int(cid): int(len(yc)) for cid, _, yc in clients},
        "client_pos_rates": {int(cid): float(np.mean(yc)) for cid, _, yc in clients},
    }

    return X_train, X_test, y_train, y_test, clients, info


# =============================================================================
# 4. Compact statevector QNN
# =============================================================================

def ry(theta: float) -> np.ndarray:
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]],
        dtype=complex,
    )


def apply_one_qubit_gate(state: np.ndarray, gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    tensor = state.reshape([2] * n_qubits)
    tensor = np.moveaxis(tensor, qubit, 0)
    tensor = np.tensordot(gate, tensor, axes=([1], [0]))
    tensor = np.moveaxis(tensor, 0, qubit)
    return tensor.reshape(-1)


def apply_cnot(state: np.ndarray, control: int, target: int, n_qubits: int) -> np.ndarray:
    out = np.zeros_like(state)
    for basis_index, amp in enumerate(state):
        bits = list(format(basis_index, f"0{n_qubits}b"))
        if bits[control] == "1":
            bits[target] = "0" if bits[target] == "1" else "1"
        out[int("".join(bits), 2)] += amp
    return out


class StatevectorQNN:
    """
    Small binary QNN classifier.

    Input:
        x = [x1, x2, x3, x4] angle-encoded to n_qubits.

    Circuit:
        Data encoding: Ry(x_q), Rz(0.5*x_q^2)
        Ansatz: trainable Ry/Rz rotations + nearest-neighbour CNOT entanglement.

    Output:
        Probability of class 1 from measurement expectation of Z on qubit 0.
    """

    def __init__(self, cfg: QNNConfig):
        self.cfg = cfg
        self.n = cfg.n_qubits
        self.dim = 2 ** self.n

    def forward_one(self, x: np.ndarray, theta: np.ndarray) -> float:
        state = np.zeros(self.dim, dtype=complex)
        state[0] = 1.0

        # Data encoding
        for q in range(self.n):
            state = apply_one_qubit_gate(state, ry(float(x[q])), q, self.n)
            state = apply_one_qubit_gate(state, rz(float(0.5 * x[q] * x[q])), q, self.n)

        # Variational ansatz
        p = 0
        for _ in range(self.cfg.ansatz_layers):
            for q in range(self.n):
                state = apply_one_qubit_gate(state, ry(float(theta[p])), q, self.n)
                p += 1
                state = apply_one_qubit_gate(state, rz(float(theta[p])), q, self.n)
                p += 1

            for q in range(self.n - 1):
                state = apply_cnot(state, q, q + 1, self.n)
            if self.n > 2:
                state = apply_cnot(state, self.n - 1, 0, self.n)

        # Measure Z on qubit 0 and map to class probability.
        probs = np.abs(state) ** 2
        exp_z = 0.0
        for basis_index, prob in enumerate(probs):
            bit0 = format(basis_index, f"0{self.n}b")[0]
            exp_z += (1.0 if bit0 == "0" else -1.0) * prob

        p1 = (1.0 - exp_z) / 2.0
        return float(np.clip(p1, 1e-7, 1.0 - 1e-7))

    def predict_proba(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        p1 = np.array([self.forward_one(x, theta) for x in X], dtype=float)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X, theta)[:, 1] >= 0.5).astype(int)

    def loss(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
        p = self.predict_proba(X, theta)[:, 1]
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


# =============================================================================
# 5. Explicit SPSA local optimizer
# =============================================================================

def spsa_train(
    qnn: StatevectorQNN,
    X: np.ndarray,
    y: np.ndarray,
    theta0: np.ndarray,
    cfg: SPSAConfig,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Local QNN training with explicit SPSA hyperparameters.

    This avoids relying on default SPSA calibration, which can be unstable in
    small non-IID QFL clients.
    """
    rng = np.random.default_rng(seed)
    theta = theta0.copy()
    n_params = len(theta)
    losses = []

    for k in range(cfg.local_iter):
        lr_k = cfg.learning_rate / ((k + 1) ** cfg.lr_decay)
        pert_k = cfg.perturbation / ((k + 1) ** cfg.pert_decay)

        if len(y) > cfg.batch_size:
            idx = rng.choice(len(y), size=cfg.batch_size, replace=False)
            Xb, yb = X[idx], y[idx]
        else:
            Xb, yb = X, y

        delta = rng.choice([-1.0, 1.0], size=n_params)

        loss_plus = qnn.loss(Xb, yb, wrap_pi(theta + pert_k * delta))
        loss_minus = qnn.loss(Xb, yb, wrap_pi(theta - pert_k * delta))
        grad_hat = ((loss_plus - loss_minus) / (2.0 * pert_k)) * delta

        step = -lr_k * grad_hat
        step_norm = np.linalg.norm(step)
        if step_norm > cfg.max_step_norm:
            step = step * (cfg.max_step_norm / (step_norm + 1e-12))

        theta = wrap_pi(theta + step)
        losses.append(qnn.loss(Xb, yb, theta))

    return theta, {
        "loss_first": float(losses[0]) if losses else np.nan,
        "loss_last": float(losses[-1]) if losses else np.nan,
        "loss_delta": float(losses[-1] - losses[0]) if len(losses) > 1 else 0.0,
    }


# =============================================================================
# 6. Prediction, residual communication, and aggregation
# =============================================================================

class UpdatePredictor:
    """
    Client-wise exponential moving-average update predictor.

    The server uses previous client updates to predict the next client update.
    This is the simplest robust predictor and is enough for quick experiments.
    """

    def __init__(self, client_ids: List[int], n_params: int, rho: float):
        self.rho = rho
        self.pred = {cid: np.zeros(n_params, dtype=float) for cid in client_ids}
        self.ready = {cid: False for cid in client_ids}

    def predict(self, cid: int) -> np.ndarray:
        return self.pred[cid].copy()

    def update(self, cid: int, actual_update: np.ndarray) -> None:
        if not self.ready[cid]:
            self.pred[cid] = actual_update.copy()
            self.ready[cid] = True
        else:
            self.pred[cid] = wrap_pi(self.rho * actual_update + (1.0 - self.rho) * self.pred[cid])


def sparsify_topk(vec: np.ndarray, frac: float) -> Tuple[np.ndarray, int]:
    """Send only the largest residual coordinates."""
    if frac >= 1.0:
        return vec.copy(), len(vec)
    k = max(1, int(math.ceil(frac * len(vec))))
    idx = np.argsort(np.abs(vec))[-k:]
    out = np.zeros_like(vec)
    out[idx] = vec[idx]
    return out, k


def evaluate(qnn: StatevectorQNN, theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    pred = qnn.predict(X, theta)
    proba = qnn.predict_proba(X, theta)[:, 1]
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    try:
        out["auc"] = float(roc_auc_score(y, proba)) if len(np.unique(y)) == 2 else np.nan
    except Exception:
        out["auc"] = np.nan
    return out


def aggregate(global_theta: np.ndarray, updates: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    avg_update = np.sum(weights[:, None] * np.vstack(updates), axis=0)
    return wrap_pi(global_theta + avg_update)


def run_qfl(
    method: str,
    qnn: StatevectorQNN,
    clients: List[Tuple[int, np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    fed_cfg: FederatedConfig,
    spsa_cfg: SPSAConfig,
    pred_cfg: PredictiveConfig,
    comm_cfg: CommunicationCost,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    method:
        'tuned_qfl'                 : every client sends full update every round.
        'predictive_residual_qfl'  : clients send prediction correction only when needed.
    """
    assert method in {"tuned_qfl", "predictive_residual_qfl"}

    rng = np.random.default_rng(fed_cfg.seed)
    client_ids = [cid for cid, _, _ in clients]
    n_params = qnn.cfg.n_params
    global_theta = rng.uniform(-0.05, 0.05, size=n_params)

    sizes = np.array([len(yc) for _, _, yc in clients], dtype=float)
    weights = sizes / sizes.sum()

    predictor = UpdatePredictor(client_ids, n_params, pred_cfg.ema_rho)

    round_rows = []
    client_rows = []

    for t in range(1, fed_cfg.rounds + 1):
        reconstructed_updates = []
        round_bits = 0.0
        round_ebits_proxy = 0.0
        mode_counts = {"full": 0, "prediction_only": 0, "residual": 0, "full_fallback": 0}
        residual_norms = []

        for local_idx, (cid, Xc, yc) in enumerate(clients):
            local_theta, train_info = spsa_train(
                qnn, Xc, yc, global_theta, spsa_cfg, seed=fed_cfg.seed + 1000 * t + local_idx
            )

            actual_update = wrap_pi(local_theta - global_theta)

            if method == "tuned_qfl":
                reconstructed_update = actual_update
                mode = "full"
                sent_values = n_params
                bits = n_params * comm_cfg.full_value_cost
                ebits_proxy = 0.0
                residual_norm = np.nan

            else:
                pred_update = predictor.predict(cid)
                residual = wrap_pi(actual_update - pred_update)
                residual_norm = float(np.linalg.norm(residual))
                residual_norms.append(residual_norm)

                force_full = (t <= pred_cfg.warmup_rounds) or (
                    pred_cfg.full_update_period > 0 and t % pred_cfg.full_update_period == 0
                )

                if force_full:
                    reconstructed_update = actual_update
                    mode = "full"
                    sent_values = n_params
                    bits = n_params * comm_cfg.full_value_cost + comm_cfg.metadata_cost
                    ebits_proxy = 0.0

                elif residual_norm <= pred_cfg.residual_small:
                    # Prediction is trusted, but shrunk for stability.
                    reconstructed_update = pred_cfg.prediction_shrink * pred_update
                    mode = "prediction_only"
                    sent_values = 0
                    bits = comm_cfg.metadata_cost
                    ebits_proxy = 0.0

                elif residual_norm <= pred_cfg.residual_large:
                    residual_to_send, sent_values = sparsify_topk(residual, pred_cfg.residual_topk_frac)
                    reconstructed_update = wrap_pi(pred_update + residual_to_send)
                    mode = "residual"
                    bits = sent_values * comm_cfg.residual_value_cost + comm_cfg.metadata_cost
                    ebits_proxy = 0.0

                else:
                    # Accuracy protection: if the prediction is very wrong, use the real update.
                    reconstructed_update = actual_update
                    mode = "full_fallback"
                    sent_values = n_params
                    bits = n_params * comm_cfg.full_value_cost + comm_cfg.metadata_cost
                    # This is a proxy for future teleportation-assisted correction cost.
                    ebits_proxy = n_params * comm_cfg.teleport_ebit_cost

            predictor.update(cid, actual_update)
            reconstructed_updates.append(reconstructed_update)
            round_bits += bits
            round_ebits_proxy += ebits_proxy
            mode_counts[mode] += 1

            local_eval = evaluate(qnn, local_theta, Xc, yc)
            client_rows.append({
                "method": method,
                "round": t,
                "client_id": cid,
                "client_size": len(yc),
                "client_pos_rate": float(np.mean(yc)),
                "mode": mode,
                "sent_values": int(sent_values),
                "bits": float(bits),
                "ebits_proxy": float(ebits_proxy),
                "update_norm": float(np.linalg.norm(actual_update)),
                "residual_norm": residual_norm,
                **{f"local_{k}": v for k, v in local_eval.items()},
                **train_info,
            })

        global_theta = aggregate(global_theta, reconstructed_updates, weights)
        test_eval = evaluate(qnn, global_theta, X_test, y_test)

        prev_bits = round_rows[-1]["cumulative_bits"] if round_rows else 0.0
        prev_ebits = round_rows[-1]["cumulative_ebits_proxy"] if round_rows else 0.0

        round_rows.append({
            "method": method,
            "round": t,
            "bits": float(round_bits),
            "cumulative_bits": float(prev_bits + round_bits),
            "ebits_proxy": float(round_ebits_proxy),
            "cumulative_ebits_proxy": float(prev_ebits + round_ebits_proxy),
            "mean_residual_norm": float(np.nanmean(residual_norms)) if residual_norms else np.nan,
            "full_count": mode_counts["full"],
            "prediction_only_count": mode_counts["prediction_only"],
            "residual_count": mode_counts["residual"],
            "full_fallback_count": mode_counts["full_fallback"],
            **test_eval,
        })

    return pd.DataFrame(round_rows), pd.DataFrame(client_rows)


# =============================================================================
# 7. Experiment runner and plotting
# =============================================================================

def plot_metric(df: pd.DataFrame, metric: str, out_path: Path, ylabel: str) -> None:
    plt.figure(figsize=(5, 4))
    for method, g in df.groupby("method"):
        plt.plot(g["round"], g[metric], marker="o", linewidth=2, label=method)
    plt.xlabel("Communication round", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_experiment(
    data_cfg: DataConfig,
    qnn_cfg: QNNConfig,
    spsa_cfg: SPSAConfig,
    pred_cfg: PredictiveConfig,
    fed_cfg: FederatedConfig,
    out_dir: str = "NGSIM/results_predictive_residual_qfl",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, clients, data_info = load_processed_ngsim(data_cfg)

    print("Loaded processed NGSIM:")
    print("  Train:", X_train.shape, "Test:", X_test.shape)
    print("  Features:", data_info["feature_cols"])
    print("  Client sizes:", data_info["client_sizes"])
    print("  Client positive rates:", data_info["client_pos_rates"])

    qnn = StatevectorQNN(qnn_cfg)
    comm_cfg = CommunicationCost()

    all_rounds = []
    all_clients = []
    summary_rows = []

    for method in ["tuned_qfl", "predictive_residual_qfl"]:
        print(f"\nRunning {method}...")
        round_df, client_df = run_qfl(
            method=method,
            qnn=qnn,
            clients=clients,
            X_test=X_test,
            y_test=y_test,
            fed_cfg=fed_cfg,
            spsa_cfg=spsa_cfg,
            pred_cfg=pred_cfg,
            comm_cfg=comm_cfg,
        )
        all_rounds.append(round_df)
        all_clients.append(client_df)

        last = round_df.iloc[-1].to_dict()
        summary_rows.append({
            "method": method,
            "final_accuracy": last["accuracy"],
            "final_balanced_accuracy": last["balanced_accuracy"],
            "final_f1": last["f1"],
            "final_auc": last["auc"],
            "total_bits": last["cumulative_bits"],
            "total_ebits_proxy": last["cumulative_ebits_proxy"],
            "final_prediction_only_count": last["prediction_only_count"],
            "final_residual_count": last["residual_count"],
            "final_full_fallback_count": last["full_fallback_count"],
        })
        print(
            f"  final acc={last['accuracy']:.3f}, "
            f"bal_acc={last['balanced_accuracy']:.3f}, "
            f"F1={last['f1']:.3f}, "
            f"bits={last['cumulative_bits']:.0f}"
        )

    round_all = pd.concat(all_rounds, axis=0, ignore_index=True)
    client_all = pd.concat(all_clients, axis=0, ignore_index=True)
    summary = pd.DataFrame(summary_rows)

    round_all.to_csv(out / "round_metrics.csv", index=False)
    client_all.to_csv(out / "client_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    with open(out / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "data_info": data_info,
            "data_config": asdict(data_cfg),
            "qnn_config": asdict(qnn_cfg),
            "spsa_config": asdict(spsa_cfg),
            "predictive_config": asdict(pred_cfg),
            "federated_config": asdict(fed_cfg),
        }, f, indent=2)

    plot_metric(round_all, "balanced_accuracy", out / "balanced_accuracy_curve.png", "Balanced accuracy")
    plot_metric(round_all, "cumulative_bits", out / "communication_curve.png", "Cumulative communication cost")
    plot_metric(round_all, "mean_residual_norm", out / "residual_curve.png", "Mean residual norm")

    print("\nSummary:")
    print(summary)
    print(f"\nSaved results to: {out.resolve()}")

    return summary, round_all, client_all


# =============================================================================
# 8. Default execution
# =============================================================================

if __name__ == "__main__":
    data_cfg = DataConfig(
        train_csv=r"NGSIM\processed\ngsim_encoded_train.csv",
        test_csv=r"NGSIM\processed\ngsim_encoded_test.csv",
        n_qubits=4,
        values_already_angles=False,
    )

    qnn_cfg = QNNConfig(n_qubits=4, ansatz_layers=2)

    spsa_cfg = SPSAConfig(
        local_iter=12,
        learning_rate=0.08,
        perturbation=0.12,
        batch_size=48,
        max_step_norm=0.35,
    )

    pred_cfg = PredictiveConfig(
        warmup_rounds=2,
        ema_rho=0.70,
        residual_small=0.06,
        residual_large=0.35,
        full_update_period=4,
        prediction_shrink=0.75,
        residual_topk_frac=0.50,
    )

    fed_cfg = FederatedConfig(rounds=8, seed=42)

    run_experiment(
        data_cfg=data_cfg,
        qnn_cfg=qnn_cfg,
        spsa_cfg=spsa_cfg,
        pred_cfg=pred_cfg,
        fed_cfg=fed_cfg,
        out_dir="NGSIM/results_predictive_residual_qfl",
    )

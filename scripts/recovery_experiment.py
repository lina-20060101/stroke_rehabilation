"""卒中上肢运动结局实验：患者级验证、训练和新患者预测。"""

import argparse
import json
from pathlib import Path

import joblib
import mne
import numpy as np
import pandas as pd

from evaluate_window_quality import fit_rankers, load_windows, make_design, score_windows
from prepare_recovery_data import read_clinical
from stroke_qafusion.recovery_prediction import EEG, FNIRS, JOINT, SCALES, EndpointRegressor
from stroke_qafusion.recovery_prediction import PrecisionFusion


# 下列岭回归对照共用患者、预测时点和岭惩罚强度。
MODELS = {
    "signals_only": ("local", EEG + FNIRS),
    "fma_only": ("local", ["fma_ue_before"]),
    "scales_only": ("local", SCALES),
    "scales_eeg": ("local", SCALES + EEG),
    "scales_fnirs": ("local", SCALES + FNIRS),
    "joint_equal": ("equal", JOINT),
    "joint_run_shared": ("run_shared", JOINT),
    "joint_local": ("local", JOINT),
    "joint_direct": ("local", JOINT),
}


def signal_coverage(windows, subjects):
    """使用结果未知时也能核验的纳入条件。允许个别窗或特征缺失。"""
    response = windows.loc[windows.phase.gt(0)]
    coverage = []
    for modality, names in (("eeg", ["alpha", "beta"]), ("fnirs", ["hbo_um"])):
        rows = response[response.modality.eq(modality)]
        valid = np.isfinite(rows[names]).any(axis=1).groupby(rows.subject_id).any()
        coverage.append(valid.reindex(subjects, fill_value=False).rename(f"has_{modality}"))
    return pd.concat(coverage, axis=1)


def joint_available(design):
    """每种模态至少有一个经过局部质量加权后仍有效的患者级特征。"""
    return design[EEG].notna().any(axis=1) & design[FNIRS].notna().any(axis=1)


def neural_backend():
    try:
        import torch
        from stroke_qafusion import neural_recovery
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise SystemExit(
            "CNN＋Transformer 需要 PyTorch，请运行 python -m pip install -e '.[train]'"
        ) from exc
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return neural_recovery


def cross_validate(windows, clinical, *, cnn_epochs=None, seed=42, attention_frames=None,
                   hybrid_selections=None, primary="cnn-transformer-hybrid"):
    neural = neural_backend() if cnn_epochs is not None else None
    outcome = clinical.fma_ue_after
    records = []
    for held_out in clinical.index:
        train_ids = clinical.index.drop(held_out)
        rankers = fit_rankers(windows[windows.subject_id.isin(train_ids)])
        response = score_windows(windows, rankers)
        designs = {
            weight: make_design(response, clinical, weight)
            for weight in ("local", "equal", "run_shared")
        }
        baseline = float(clinical.at[held_out, "fma_ue_before"])
        # 将该患者的入组分数直接结转，及加上训练患者的平均改善，作为简单参照。
        mean_gain = (outcome.loc[train_ids] - clinical.loc[train_ids, "fma_ue_before"]).mean()
        estimates = {"carry_forward": baseline, "mean_gain": np.clip(baseline + mean_gain, 0, 66)}
        for method, (weight, columns) in MODELS.items():
            design = designs[weight][columns]
            model = EndpointRegressor(direct=method == "joint_direct")
            model.fit(design.loc[train_ids], outcome.loc[train_ids])
            estimates[method] = model.predict(design.loc[[held_out]])[0]
        route = "joint_local" if joint_available(designs["local"]).at[held_out] else "scales_only"
        estimates["quality_routed"] = estimates[route]
        sources = {"quality_routed": route}
        if neural is not None:
            train = neural.patient_batch(response, clinical.loc[train_ids, SCALES])
            test = neural.patient_batch(response, clinical.loc[[held_out], SCALES])
            changes = outcome.loc[train_ids] - clinical.loc[train_ids, "fma_ue_before"]
            can_predict = train.available.any().item() and test.available.any().item()
            base_cnn = pd.Series(np.nan, index=test.baseline.index)
            held_attention = None
            for method, prior_mode in (
                ("cnn_transformer", "local"),
                ("cnn_transformer_no_quality_bias", "none"),
                ("cnn_transformer_run_shared", "run_shared"),
            ):
                if not can_predict:
                    estimates[method] = estimates["scales_only"]
                    sources[method] = "scales_only"
                    continue
                network = neural.fit_transformer(
                    train, changes, epochs=cnn_epochs, seed=seed, prior_mode=prior_mode
                )
                predicted, attention = neural.predict_transformer(
                    network, test, prior_mode=prior_mode
                )
                estimates[method] = float(predicted.at[held_out])
                if prior_mode == "local":
                    base_cnn, held_attention = predicted, attention
            if hybrid_selections is not None:
                from precision_validation import precision_fold

                extra, routes, setting, held_attention = precision_fold(
                    windows[windows.subject_id.isin(train_ids)], clinical.loc[train_ids],
                    designs["local"], train, test, base_cnn, held_attention, cnn_epochs, seed,
                    primary,
                )
                estimates.update(extra)
                sources.update(routes)
                hybrid_selections.append({"subject_id": held_out, **setting})
            if attention_frames is not None and held_attention is not None:
                attention_frames.append(held_attention)
        actual = float(outcome.at[held_out])
        for method, predicted in estimates.items():
            records.append(
                {
                    "subject_id": held_out,
                    "method": method,
                    "prediction_source": sources.get(method, method),
                    "fma_ue_before": baseline,
                    "actual": actual,
                    "predicted": predicted,
                    "actual_change": actual - baseline,
                    "absolute_error": abs(predicted - actual),
                }
            )
    return pd.DataFrame(records)


def summarize(predictions, seed):
    metrics = []
    for method, group in predictions.groupby("method", sort=False):
        errors = group.predicted - group.actual
        squared = (errors**2).sum()
        # 变化量 R² 的参照是队列实际改善幅度的方差，用于识别基线严重度的影响。
        change_ss = ((group.actual_change - group.actual_change.mean()) ** 2).sum()
        metrics.append(
            {
                "method": method,
                "patients": len(group),
                "mae": errors.abs().mean(),
                "rmse": np.sqrt((errors**2).mean()),
                "bias": errors.mean(),
                "change_r2": 1 - squared / change_ss if change_ss > 0 else np.nan,
            }
        )
    errors = predictions.pivot(index="subject_id", columns="method", values="absolute_error")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(errors), size=(10000, len(errors)))
    comparisons = []
    pairs = [
        ("joint_local", "scales_only"),
        ("quality_routed", "scales_only"),
        ("joint_direct", "signals_only"),
        ("scales_only", "fma_only"),
        ("joint_local", "joint_equal"),
        ("joint_local", "joint_run_shared"),
        ("joint_local", "mean_gain"),
    ]
    if "cnn_transformer" in errors:
        pairs.extend(
            ("cnn_transformer", ref)
            for ref in (
                "cnn_transformer_no_quality_bias",
                "cnn_transformer_run_shared",
                "quality_routed",
                "scales_only",
                "mean_gain",
            )
        )
    if "cnn_transformer_hybrid" in errors:
        pairs.extend(
            ("cnn_transformer_hybrid", ref) for ref in (
                "cnn_transformer", "cnn_transformer_selected_epochs", "cnn_transformer_fixed_blend",
                "physiology_ridge", "hybrid_scales_only", "scales_curve", "scales_only",
                "mean_gain",
            )
        )
        pairs.extend(
            ("cnn_transformer_tuned", ref) for ref in (
                "cnn_transformer", "cnn_transformer_hybrid", "tuned_scales_only", "scales_only",
            )
        )
    for model, reference in pairs:
        gain = (errors[reference] - errors[model]).to_numpy()
        lower, upper = np.quantile(gain[samples].mean(axis=1), [0.025, 0.975])
        comparisons.append(
            {
                "model": model,
                "reference": reference,
                "patients": len(gain),
                "mae_reduction": gain.mean(),
                "paired_bootstrap_low": lower,
                "paired_bootstrap_high": upper,
                "patients_with_lower_error": (gain > 1e-10).sum(),
            }
        )
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def fit(args):
    hybrid = args.architecture == "cnn-transformer-hybrid"
    tuned = args.architecture == "cnn-transformer-tuned"
    nested = hybrid or tuned
    use_cnn = nested or args.architecture == "cnn-transformer"
    neural = neural_backend() if use_cnn else None
    network_seed = getattr(args, "network_seed", None)
    if network_seed is None:
        network_seed = args.seed
    if use_cnn and args.epochs < 1:
        raise ValueError("--epochs 至少为 1")
    clinical = read_clinical(args.scales).set_index("subject_id")
    windows, audit = load_windows(
        args.manifest, args.max_session, args.seed, include_waveforms=use_cnn
    )
    unknown = set(audit.subject_id) - set(clinical.index)
    if unknown:
        raise ValueError(f"记录清单中有量表未收录的患者：{sorted(unknown)}")
    if windows.empty:
        raise ValueError(
            f"没有可用的早期配对记录。排除原因：{audit.reason.value_counts().to_dict()}"
        )
    cohort = signal_coverage(windows, clinical.index)
    for column in [*SCALES, "fma_ue_after"]:
        cohort[f"has_{column}"] = clinical[column].notna()
    cohort["eligible"] = cohort.all(axis=1)
    clinical = clinical.loc[cohort.eligible]
    if len(clinical) < 3:
        raise ValueError(f"同时具有入组双量表、末次 FMA 和配对信号的患者仅 {len(clinical)} 名")
    windows = windows[windows.subject_id.isin(clinical.index)]
    attention_frames = []
    selections = [] if nested else None
    predictions = cross_validate(
        windows,
        clinical,
        cnn_epochs=args.epochs if use_cnn else None,
        seed=network_seed,
        attention_frames=attention_frames,
        hybrid_selections=selections,
        primary=args.architecture,
    )
    metrics, comparisons = summarize(predictions, args.seed)

    rankers = fit_rankers(windows)
    response = score_windows(windows, rankers)
    bundle = {
        "version": 3 if nested else (2 if use_cnn else 1),
        "architecture": args.architecture,
        "rankers": rankers,
        "max_session": args.max_session,
        "seed": args.seed,
    }
    epochs = args.epochs if use_cnn else None
    if nested:
        from precision_validation import CNN_WEIGHTS, INNER_SPLIT_SEED, epoch_grid, select_setting

        setting = select_setting(windows, clinical, epochs, network_seed)
        epochs = setting["cnn_only_epochs"] if tuned else setting["epochs"]
        bundle["setting"] = setting
        if hybrid:
            bundle["precision"] = PrecisionFusion().fit(
                make_design(response, clinical, "local"), clinical.fma_ue_after
            )
        else:
            bundle["scales"] = EndpointRegressor().fit(
                PrecisionFusion.clinical_features(clinical), clinical.fma_ue_after
            )
    else:
        bundle["scales"] = EndpointRegressor().fit(clinical[SCALES], clinical.fma_ue_after)
    if use_cnn:
        bundle["network_seed"] = network_seed
        batch = neural.patient_batch(response, clinical[SCALES])
        bundle["cnn_state"] = None
        if not nested or batch.available.any():
            network = neural.fit_transformer(
                batch, clinical.fma_ue_after - clinical.fma_ue_before, epochs=epochs,
                seed=network_seed,
            )
            bundle["cnn_state"] = {
                name: tensor.cpu().numpy() for name, tensor in network.state_dict().items()
            }
    else:
        design = make_design(response, clinical, "local")
        bundle["joint"] = EndpointRegressor().fit(design[JOINT], clinical.fma_ue_after)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(output / "cohort.csv")
    audit.to_csv(output / "run_audit.csv", index=False)
    predictions.to_csv(output / "heldout_predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    comparisons.to_csv(output / "paired_comparisons.csv", index=False)
    protocol = {
        "endpoint": "fma_ue_after",
        "primary_model": args.architecture.replace("-", "_") if use_cnn else "joint_local",
        "primary_reference": "cnn_transformer" if nested else "scales_only",
        "metric": "mae",
        "max_session": args.max_session,
        "seed": args.seed,
        "validation": "leave_one_patient_out",
        "ridge_alpha": 10,
        "clinical_inputs": SCALES,
        "signal_inputs": ["eeg_waveforms", "hbo_waveforms"] if use_cnn else EEG + FNIRS,
        "quality_routed": "Use joint_local if each modality has a finite locally weighted "
        "feature; otherwise use scales_only. Evaluated in the paired-signal primary cohort.",
    }
    if use_cnn:
        from stroke_qafusion.models.recovery_transformer import DEPTH, HEADS, WIDTH
        from stroke_qafusion.window_quality import WINDOWS, WAVEFORM_SAMPLES

        protocol["cnn_transformer"] = {
            "epochs": epochs,
            "network_seed": network_seed,
            "optimizer": "AdamW",
            "learning_rate": neural.LEARNING_RATE,
            "weight_decay": neural.WEIGHT_DECAY,
            "width": WIDTH,
            "heads": HEADS,
            "layers": DEPTH,
            "loss": "patient-level MSE on FMA-UE change",
            "device": "cpu",
            "baseline_seconds": [-2, 0],
            "response_seconds": WINDOWS,
            "samples_per_window": WAVEFORM_SAMPLES,
            "attention": "key bias = bounded CNN evidence + log(min(baseline_quality,response_quality)); mask zero and missing waveforms",
            "fallback": "scales_only if either modality lacks a usable waveform",
        }
        attention = (
            pd.concat(attention_frames, ignore_index=True)
            if attention_frames
            else pd.DataFrame(columns=neural.ATTENTION_COLUMNS)
        )
        attention.to_csv(output / "heldout_attention.csv", index=False)
    if nested:
        pd.DataFrame(selections).to_csv(output / "hybrid_selection.csv", index=False)
        if hybrid:
            protocol["signal_inputs"] += ["eeg_alpha_mean", "eeg_beta_mean", "hbo_mean_um"]
        protocol["cnn_transformer"]["fallback"] = "scales_curve if paired waveforms are unavailable"
        protocol["hybrid"] = {
            "inner_selection": setting,
            "deployed_epochs": epochs,
            "deployed_cnn_weight": setting["cnn_weight"] if hybrid else 1.0,
            "epoch_grid": epoch_grid(args.epochs),
            "cnn_weight_grid": CNN_WEIGHTS,
            "inner_split_seed": INNER_SPLIT_SEED,
            "selection": "minimum patient MAE in up to 3 inner patient folds",
            "tabular_inputs": "baseline FMA, ARAT, f*(1-f) with f=FMA/66, "
            "mean of two quality-weighted response phases for alpha, beta and HbO",
            "prediction": "cnn_weight * CNN + (1 - cnn_weight) * physiology ridge" if hybrid
            else "CNN at the epoch count with minimum inner patient MAE at CNN weight 1",
            "routing": "use the CNN when paired summaries are unavailable, use the nonlinear "
            "clinical ridge when paired waveforms are unavailable" if hybrid
            else "use the nonlinear clinical ridge when paired waveforms are unavailable",
        }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    joblib.dump(bundle, output / "recovery_model.joblib")
    print(metrics.to_string(index=False, float_format=lambda n: f"{n:.3f}"))
    print(comparisons.to_string(index=False, float_format=lambda n: f"{n:.3f}"))
    print(f"输出目录 {output.resolve()}")


def read_baselines(path):
    frame = pd.read_csv(path, usecols=["subject_id", *SCALES], dtype={"subject_id": "string"})
    ids = frame.subject_id.str.strip().str.upper()
    if (
        frame.empty
        or not ids.str.fullmatch(r"[LR]_\d{2,}", na=False).all()
        or ids.duplicated().any()
    ):
        raise ValueError("基线 CSV 需要唯一、有效的患者 ID")
    frame["subject_id"] = ids
    for name, maximum in zip(SCALES, (66, 57)):
        score = pd.to_numeric(frame[name], errors="coerce")
        if not (score.between(0, maximum) & score.mod(1).eq(0)).all():
            raise ValueError(f"{name} 需要 0–{maximum} 的整数")
        frame[name] = score.astype(float)
    return frame.set_index("subject_id")


def predict(args):
    bundle = joblib.load(args.model)
    if bundle["version"] not in (1, 2, 3):
        raise ValueError("不支持该模型文件的版本")
    nested = bundle["version"] == 3
    hybrid = nested and bundle["architecture"] == "cnn-transformer-hybrid"
    tuned = nested and bundle["architecture"] == "cnn-transformer-tuned"
    if nested and not (hybrid or tuned):
        raise ValueError("不支持该版本的 CNN 架构")
    use_cnn = nested or bundle["version"] == 2
    neural = neural_backend() if use_cnn else None
    if use_cnn:
        attention = pd.DataFrame(columns=neural.ATTENTION_COLUMNS)
    scales = read_baselines(args.baselines)
    windows, audit = pd.DataFrame(), pd.DataFrame(columns=["subject_id", "status", "reason"])
    if args.manifest is not None:
        windows, audit = load_windows(
            args.manifest,
            bundle["max_session"],
            bundle["seed"],
            scales.index,
            include_waveforms=use_cnn,
        )
    result = scales.copy()
    if hybrid:
        fusion = bundle["precision"]
        weight = bundle["setting"]["cnn_weight"]
        result["predicted_fma_scales"] = fusion.predict_clinical(scales)
        result["predicted_fma_cnn"] = np.nan
        result["predicted_fma_physiology"] = np.nan
    elif tuned:
        result["predicted_fma_scales"] = bundle["scales"].predict(
            PrecisionFusion.clinical_features(scales)
        )
    else:
        result["predicted_fma_scales"] = bundle["scales"].predict(scales)
    result["predicted_fma_joint"] = np.nan
    result["prediction_source"] = "scales_curve" if nested else "scales_only"
    signal_source = "cnn_transformer" if use_cnn else "joint_local"
    if nested:
        signal_source = bundle["architecture"].replace("-", "_")
    result["joint_status"] = "missing_early_paired_signal"
    if not windows.empty:
        coverage = signal_coverage(windows, scales.index).all(axis=1)
        if coverage.any():
            response = score_windows(
                windows[windows.subject_id.isin(scales.index[coverage])], bundle["rankers"]
            )
            result.loc[coverage, "joint_status"] = "unusable_after_quality_weighting"
            if use_cnn:
                batch = neural.patient_batch(response, scales.loc[coverage])
                predicted = pd.Series(np.nan, index=batch.baseline.index)
                if bundle["cnn_state"] is not None:
                    predicted, attention = neural.predict_transformer(
                        neural.restore_transformer(bundle["cnn_state"]), batch
                    )
                if hybrid:
                    design = make_design(response, scales.loc[coverage], "local")
                    phys = fusion.predict_physiology(design)
                    result.loc[predicted.index, "predicted_fma_cnn"] = predicted
                    result.loc[phys.index, "predicted_fma_physiology"] = phys
                    result.loc[predicted.dropna().index, "prediction_source"] = (
                        "cnn_transformer_selected_epochs"
                    )
                    if weight < 1:
                        mixed = phys.notna() & predicted.notna()
                        result.loc[mixed.index[mixed], "prediction_source"] = signal_source
                    predicted = fusion.blend(predicted, phys, weight)
                predicted = predicted.dropna()
            else:
                design = make_design(response, scales.loc[coverage], "local")
                usable = design.loc[joint_available(design)]
                predicted = (
                    pd.Series(bundle["joint"].predict(usable), index=usable.index)
                    if not usable.empty
                    else pd.Series(dtype=float)
                )
            result.loc[predicted.index, "predicted_fma_joint"] = predicted
            result.loc[predicted.index, "joint_status"] = "predicted"
            if not hybrid:
                result.loc[predicted.index, "prediction_source"] = signal_source
    result["predicted_fma"] = result.predicted_fma_joint.fillna(result.predicted_fma_scales)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "predictions.csv")
    audit.to_csv(args.output_dir / "inference_run_audit.csv", index=False)
    if use_cnn:
        attention.to_csv(args.output_dir / "inference_attention.csv", index=False)
    print(f"量表预测 {len(result)} 人，联合预测 {result.predicted_fma_joint.notna().sum()} 人")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="运行留一患者评估并拟合固定的最终模型")
    train.add_argument("--scales", type=Path, required=True)
    train.add_argument("--max-session", type=int, choices=[1, 2], default=2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--network-seed", type=int, help="单独指定网络初始化种子，省略时采用 --seed"
    )
    train.add_argument(
        "--architecture",
        choices=["cnn-transformer", "cnn-transformer-tuned", "cnn-transformer-hybrid", "ridge"],
        default="cnn-transformer",
        help="tuned 按内层患者 MAE 选轮数，hybrid 同时选择生理分支权重",
    )
    train.add_argument(
        "--epochs", type=int, default=20, help="原 CNN 的固定训练轮数，也是两种选参模式的候选基准"
    )
    infer = commands.add_parser("predict", help="仅用早期记录和入组量表预测")
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--baselines", type=Path, required=True)
    for command in (train, infer):
        command.add_argument("--manifest", type=Path, required=command is train)
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    if args.command == "fit":
        fit(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()

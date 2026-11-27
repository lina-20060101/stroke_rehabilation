"""在外层训练患者内选择 CNN 训练轮数和低维生理分支的权重。"""

from functools import partial

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from evaluate_window_quality import fit_rankers, make_design, score_windows
from stroke_qafusion import neural_recovery as neural
from stroke_qafusion.recovery_prediction import SCALES, EndpointRegressor, PrecisionFusion


CNN_WEIGHTS = (1.0, 0.75, 0.5)
INNER_SPLIT_SEED = 42


def epoch_grid(base_epochs):
    return tuple(
        dict.fromkeys((base_epochs, max(1, base_epochs // 2), 2 * base_epochs, 4 * base_epochs))
    )


def select_setting(windows, clinical, base_epochs, seed):
    """只接收外层训练数据。各折用原始训练窗重拟合排序器、插补、缩放和模型。"""
    clinical = clinical.sort_index()
    n_splits = min(3, len(clinical))
    default = {
        "epochs": base_epochs,
        "cnn_weight": 1.0,
        "inner_folds": 0,
        "inner_mae": None,
        "cnn_only_epochs": base_epochs,
        "cnn_only_inner_mae": None,
    }
    if n_splits < 2:
        return default
    epochs = epoch_grid(base_epochs)
    # 插入顺序给精确平局定序：优先原轮数，随后优先较大的 CNN 权重。
    errors = {(epoch, weight): 0.0 for epoch in epochs for weight in CNN_WEIGHTS}
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=INNER_SPLIT_SEED)
    for tr_pos, val_pos in splitter.split(clinical):
        train, val = clinical.iloc[tr_pos], clinical.iloc[val_pos]
        train_windows = windows[windows.subject_id.isin(train.index)]
        usable_mods = train_windows.loc[train_windows.unusable_fraction.lt(1), "modality"]
        if not {"eeg", "fnirs"}.issubset(usable_mods):
            scale_model = EndpointRegressor().fit(
                PrecisionFusion.clinical_features(train), train.fma_ue_after
            )
            estimate = scale_model.predict(PrecisionFusion.clinical_features(val))
            fallback_error = np.abs(estimate - val.fma_ue_after).sum()
            for key in errors:
                errors[key] += fallback_error
            continue
        scored = score_windows(windows, fit_rankers(train_windows))
        design = make_design(scored, clinical, "local")
        fusion = PrecisionFusion().fit(design.loc[train.index], train.fma_ue_after)
        phys = fusion.predict_physiology(design.loc[val.index])
        fallback = fusion.predict_clinical(val)
        train_batch = neural.patient_batch(scored, train[SCALES])
        val_batch = neural.patient_batch(scored, val[SCALES])
        if not train_batch.available.any() or not val_batch.available.any():
            fallback_error = (fallback - val.fma_ue_after).abs().sum()
            for key in errors:
                errors[key] += fallback_error
            continue

        def record(epoch, model):
            cnn, _ = neural.predict_transformer(model, val_batch, collect_attention=False)
            for weight in CNN_WEIGHTS:
                prediction = fusion.blend(cnn, phys, weight).fillna(fallback)
                errors[epoch, weight] += (prediction - val.fma_ue_after).abs().sum()

        neural.fit_transformer(
            train_batch,
            train.fma_ue_after - train.fma_ue_before,
            epochs=max(epochs),
            seed=seed,
            checkpoints={epoch: partial(record, epoch) for epoch in epochs},
        )
    selected = min(errors, key=errors.get)
    cnn_only = min(epochs, key=lambda epoch: errors[epoch, 1.0])
    return {
        "epochs": selected[0],
        "cnn_weight": selected[1],
        "inner_folds": n_splits,
        "inner_mae": float(errors[selected] / len(clinical)),
        "cnn_only_epochs": cnn_only,
        "cnn_only_inner_mae": float(errors[cnn_only, 1.0] / len(clinical)),
    }


def precision_fold(
    train_windows,
    train_clinical,
    design,
    train_batch,
    test_batch,
    base_cnn,
    base_attention,
    base_epochs,
    seed,
    primary,
):
    setting = select_setting(train_windows, train_clinical, base_epochs, seed)
    epochs, weight = setting["epochs"], setting["cnn_weight"]
    held = test_batch.baseline.index
    test_design = design.loc[held]
    fusion = PrecisionFusion().fit(design.loc[train_clinical.index], train_clinical.fma_ue_after)
    phys = fusion.predict_physiology(test_design)
    curve = fusion.predict_clinical(test_design)
    missing = pd.Series(np.nan, index=held)
    forecasts = {base_epochs: (base_cnn, base_attention)}
    controls = {}
    if train_batch.available.any() and test_batch.available.any():
        changes = train_clinical.fma_ue_after - train_clinical.fma_ue_before
        for steps in sorted({epochs, setting["cnn_only_epochs"]}):
            if steps not in forecasts:
                model = neural.fit_transformer(train_batch, changes, epochs=steps, seed=seed)
                forecasts[steps] = neural.predict_transformer(model, test_batch)
            control = neural.fit_transformer(
                train_batch.clinical_control(), changes, epochs=steps, seed=seed
            )
            controls[steps], _ = neural.predict_transformer(
                control, test_batch.clinical_control(), collect_attention=False
            )
    cnn, hybrid_attention = forecasts.get(epochs, (missing, None))
    pure, pure_attention = forecasts.get(setting["cnn_only_epochs"], (missing, None))
    scores = {
        "scales_curve": curve,
        "physiology_ridge": phys,
        "cnn_transformer_selected_epochs": cnn,
        "cnn_transformer_fixed_blend": fusion.blend(base_cnn, phys, 0.5),
        "hybrid_scales_only": fusion.blend(controls.get(epochs, missing), curve, weight),
        "cnn_transformer_tuned": pure,
        "tuned_scales_only": controls.get(setting["cnn_only_epochs"], missing),
        "cnn_transformer_hybrid": fusion.blend(cnn, phys, weight),
    }
    estimates = {name: float(values.fillna(curve).iloc[0]) for name, values in scores.items()}
    sources = {name: "scales_curve" for name, values in scores.items() if values.isna().iloc[0]}
    if cnn.notna().iloc[0] and (weight == 1 or phys.isna().iloc[0]):
        sources["cnn_transformer_hybrid"] = "cnn_transformer_selected_epochs"
    if base_cnn.notna().iloc[0] and phys.isna().iloc[0]:
        sources["cnn_transformer_fixed_blend"] = "cnn_transformer"
    attention = pure_attention if primary == "cnn-transformer-tuned" else hybrid_attention
    return estimates, sources, setting, attention

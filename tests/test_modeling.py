import pandas as pd

from src.modeling import (
    _build_feature_encoder,
    _group_hit_rates,
    _record_tuning_trials,
    _tune_lightgbm_classifier,
    _tune_lightgbm_regressor,
    calculate_revenue_scenarios,
    fit_hit_thresholds,
    label_relative_hits,
)


def test_hit_thresholds_are_fit_only_from_reference_partition() -> None:
    reference = pd.DataFrame(
        {
            "release_year": [2018] * 20,
            "reviews_per_day": list(range(1, 21)),
        }
    )
    thresholds, global_threshold = fit_hit_thresholds(reference)
    held_out = pd.DataFrame(
        {
            "release_year": [2018, 2018, 2025, 2025],
            "reviews_per_day": [18.0, 19.0, 18.0, 20.0],
        }
    )

    labels = label_relative_hits(held_out, thresholds, global_threshold)

    assert labels.tolist() == [False, True, False, True]
    assert thresholds == {2016: 18.1}


def test_revenue_scenarios_use_steamspy_owner_bounds() -> None:
    data = pd.DataFrame(
        {
            "owners_min": [10, 0],
            "owners_midpoint": [20, 100],
            "owners_max": [30, 200],
            "price_initial_usd": [10.0, 0.0],
            "game_age_days": [10, 20],
        }
    )

    estimates = calculate_revenue_scenarios(data)

    assert estimates.loc[0, "revenue_low_list_price_usd"] == 70.0
    assert estimates.loc[0, "revenue_mid_list_price_usd"] == 140.0
    assert estimates.loc[0, "revenue_high_list_price_usd"] == 210.0
    assert estimates.loc[0, "avg_daily_revenue_mid_list_price_usd"] == 14.0
    assert estimates.loc[1, "revenue_mid_list_price_usd"] == 0.0


def test_feature_encoder_learns_top_labels_from_train_only() -> None:
    encoder_type = _build_feature_encoder()
    train = pd.DataFrame(
        {
            "genres_list": [["Action"], ["Action"], ["RPG"]],
            "categories_list": [["Single-player"], ["Single-player"], ["Co-op"]],
            "is_indie": [True, False, True],
        }
    )
    test = pd.DataFrame(
        {
            "genres_list": [["Simulation"]],
            "categories_list": [["Workshop"]],
            "is_indie": [False],
        }
    )
    encoder = encoder_type(top_n=1, include_price=False, include_numerical=False)
    encoder.fit(train)

    encoded = encoder.transform(test)
    names = encoder.get_feature_names_out().tolist()

    assert encoded[0, names.index("genres_Other")] == 1
    assert encoded[0, names.index("categories_Other")] == 1
    assert "genres_Simulation" not in names


def test_hit_rate_profiles_include_joint_indie_mechanics_groups() -> None:
    data = pd.DataFrame(
        {
            "is_indie": [True, True, True, False],
            "is_coop": [True, False, False, False],
            "has_steam_workshop": [False, True, False, False],
            "is_pure_singleplayer": [False, False, True, True],
        }
    )
    labels = pd.Series([True, True, False, False])

    profile = _group_hit_rates(data, labels)
    rates = {row["group"]: row for row in profile}

    assert rates["indie_and_coop_or_workshop"]["games"] == 2
    assert rates["indie_and_coop_or_workshop"]["hit_games"] == 2
    assert rates["indie_and_coop_or_workshop"]["relative_hit_rate"] == 1.0
    assert rates["indie_pure_singleplayer"]["relative_hit_rate"] == 0.0
    assert rates["standard_pure_singleplayer"]["relative_hit_rate"] == 0.0


def test_lightgbm_tuning_records_trials_and_best_cv_scores(monkeypatch) -> None:
    from src import modeling

    def fake_classifier_cv(
        X,
        rates,
        years,
        *,
        top_n,
        random_state,
        model_params,
    ):
        score = model_params["num_leaves"] / 100
        return [
            {"fold": float(fold), "auc_roc": score, "f1": score / 2}
            for fold in range(1, 6)
        ]

    def fake_regressor_cv(
        X,
        target_log,
        *,
        top_n,
        random_state,
        model_params,
    ):
        error = 2 - model_params["num_leaves"] / 100
        return [
            {
                "fold": float(fold),
                "rmse_log_owner_rate": error,
                "mae_log_owner_rate": error / 2,
            }
            for fold in range(1, 6)
        ]

    monkeypatch.setattr(modeling, "_cross_validate_classifier", fake_classifier_cv)
    monkeypatch.setattr(modeling, "_cross_validate_regressor", fake_regressor_cv)
    features = pd.DataFrame(index=range(10))
    rates = pd.Series([float(value) for value in range(10)])
    years = pd.Series([2020] * 10)

    classifier_params, classifier_trials, classifier_best = _tune_lightgbm_classifier(
        features,
        rates,
        years,
        top_n=10,
        random_state=42,
        n_trials=2,
    )
    regressor_params, regressor_trials, regressor_best = _tune_lightgbm_regressor(
        features,
        rates.to_numpy(),
        top_n=10,
        random_state=42,
        n_trials=2,
    )

    assert len(classifier_trials) == 2
    assert len(regressor_trials) == 2
    assert classifier_params == classifier_trials[classifier_best]["params"]
    assert regressor_params == regressor_trials[regressor_best]["params"]
    for result in (*classifier_trials.values(), *regressor_trials.values()):
        params = result["params"]
        assert params["num_leaves"] <= min(63, 2 ** params["max_depth"])
    assert "auc_roc_mean" in classifier_trials[classifier_best]["metrics"]
    assert "rmse_log_owner_rate_mean" in regressor_trials[regressor_best]["metrics"]

    records = []
    _record_tuning_trials(
        records,
        model="lightgbm_classifier",
        trial_results=classifier_trials,
    )
    assert {row["trial"] for row in records} == {1, 2}
    assert all(row["fold"] is None for row in records)
    assert {row["evaluation"] for row in records} == {"trial"}
    assert any(row["metric"] == "param_n_estimators" for row in records)

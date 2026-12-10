from types import SimpleNamespace

from src.evaluation import live_shap


def test_tree_shap_builder_does_not_require_a_linear_masker(monkeypatch):
    marker = object()

    class FakeTreeClassifier:
        feature_importances_ = [1.0, 0.5]

    monkeypatch.setattr(
        live_shap.shap,
        "TreeExplainer",
        lambda classifier, data, model_output: marker,
    )

    explainer, masker, output_scale = live_shap.build_member_explainer(
        FakeTreeClassifier(), [[0.0, 1.0]]
    )

    assert explainer is marker
    assert masker is None
    assert output_scale == "pre-calibration positive-class probability"

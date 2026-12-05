"""Tests for src.registry: improves, worsens, first model."""
import pytest
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from src import registry, training
from src.config import Config


def _train_register(cfg: Config, metric: float | None = None) -> registry.Promotion:
    """Train once; optionally overwrite the logged metric to force a scenario."""
    result = training.train(cfg)
    if metric is not None:
        MlflowClient().log_metric(result.run_id, "f1", metric)
    return registry.register_and_promote(cfg, result.model_uri)


def test_first_model_becomes_champion(cfg: Config) -> None:
    """No champion yet: the first version is promoted."""
    assert registry.get_champion(cfg) is None
    promotion = _train_register(cfg)
    assert promotion.promoted and promotion.champion_metric is None
    champion = registry.get_champion(cfg)
    assert champion is not None and int(champion.version) == promotion.version


def test_better_challenger_is_promoted(cfg: Config) -> None:
    """A better metric moves the alias and tags the run accepted."""
    _train_register(cfg, 0.5)
    second = _train_register(cfg, 0.9)
    assert second.promoted and second.champion_metric == pytest.approx(0.5)
    champion = registry.get_champion(cfg)
    assert champion is not None and int(champion.version) == second.version
    assert champion.run_id is not None
    assert MlflowClient().get_run(champion.run_id).data.tags["promotion"] == "accepted"


def test_worse_challenger_is_rejected(cfg: Config) -> None:
    """A worse metric leaves the old champion in place and tags the run rejected."""
    first = _train_register(cfg, 0.9)
    second = _train_register(cfg, 0.1)
    assert not second.promoted
    champion = registry.get_champion(cfg)
    assert champion is not None and int(champion.version) == first.version
    rejected = MlflowClient().get_model_version(cfg.model.name, str(second.version))
    assert rejected.run_id is not None
    assert MlflowClient().get_run(rejected.run_id).data.tags["promotion"] == "rejected"


def test_equal_metric_is_promoted() -> None:
    """'At least as good' includes ties; lower-is-better flips the comparison."""
    assert registry.is_at_least_as_good(0.8, 0.8, True)
    assert not registry.is_at_least_as_good(0.7, 0.8, True)
    assert registry.is_at_least_as_good(0.2, 0.3, False)
    assert not registry.is_at_least_as_good(0.4, 0.3, False)


def test_get_champion_reraises_unexpected_errors(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only 'does not exist' means no champion; other registry errors surface."""
    def boom(*_: object) -> None:
        raise MlflowException("registry down")
    monkeypatch.setattr(MlflowClient, "get_model_version_by_alias", boom)
    with pytest.raises(MlflowException, match="registry down"):
        registry.get_champion(cfg)


def test_version_metric_needs_source_run(cfg: Config) -> None:
    """A version without a source run cannot be compared."""
    orphan = ModelVersion(name="m", version="1", creation_timestamp=0)
    with pytest.raises(ValueError, match="no source run"):
        registry.version_metric(cfg, orphan)

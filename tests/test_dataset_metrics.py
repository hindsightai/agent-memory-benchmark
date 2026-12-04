"""Every benchmark says what success means there: the viewer has no default metric to fall back on."""
from memory_bench.dataset import REGISTRY
from memory_bench.modes import REGISTRY as MODES


def test_every_dataset_declares_its_metrics_and_mode():
    for name, cls in REGISTRY.items():
        assert cls.metrics, f"{name} declares no metrics"
        assert cls.mode in MODES, f"{name} answers in unknown mode {cls.mode!r}"


def test_every_dataset_has_a_display_name():
    for name, cls in REGISTRY.items():
        assert getattr(cls, "display_name", "").strip(), f"{name} has no display name"

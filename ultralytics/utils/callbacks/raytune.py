# Ultralytics YOLO 🚀, AGPL-3.0 license

from ultralytics.utils import SETTINGS

try:
    assert SETTINGS["raytune"] is True  # verify integration is enabled
    from ray import tune
    from ray.air import session
    from ray.train._internal import session as train_session

    get_ray_session = getattr(train_session, "get_session", None) or getattr(train_session, "_get_session", None)

except (ImportError, AssertionError):
    tune = None
    get_ray_session = None


def on_fit_epoch_end(trainer):
    """Sends training metrics to Ray Tune at end of each epoch."""
    if get_ray_session and get_ray_session():
        metrics = trainer.metrics
        metrics["epoch"] = trainer.epoch
        session.report(metrics)


callbacks = (
    {
        "on_fit_epoch_end": on_fit_epoch_end,
    }
    if tune and get_ray_session
    else {}
)

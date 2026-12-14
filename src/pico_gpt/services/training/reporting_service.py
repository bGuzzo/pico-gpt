import logging

from pico_gpt.providers.training.loss_plot import save_loss_plot
from pico_gpt.services.training.run_metrics import RunMetrics
from pico_gpt.utils.paths import CheckpointPaths

LOGGER: logging.Logger = logging.getLogger(__name__)


def publish_run_files(metrics: RunMetrics, paths: CheckpointPaths) -> None:
    try:
        paths.root.mkdir(parents=True, exist_ok=True)
        metrics.write_json(paths.metrics)
    except OSError:
        LOGGER.error("Could not write the %s metrics file %s; the next update writes it again", metrics.setup.phase,
                     paths.metrics, exc_info=True)
        return

    try:
        save_loss_plot(paths.metrics, paths.loss_plot)
    except Exception:
        LOGGER.error("Could not draw the %s loss plot %s; run 'pico-gpt plot %s' to draw it again",
                     metrics.setup.phase, paths.loss_plot, paths.metrics, exc_info=True)


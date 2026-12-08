"""Three-zone local-day diagnostics."""
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from .data import align_predictions, load_data
from .references import weekly_naive


def plot_day(predictions, *, day, target, fold, zones=None, seed=0, data=None):
    """Plot a local day per zone, with count RMSE over available pairs."""
    data = load_data(data)
    rows = align_predictions(predictions, data)
    rows = rows[(rows.target == target) & (rows.fold == fold)].copy()
    date = pd.Timestamp(day).date()
    local = rows.hour_utc.dt.tz_convert("America/New_York")
    rows = rows[local.dt.date == date].copy()
    available = sorted(rows.zone_id.unique())
    if zones is None:
        if len(available) < 3:
            raise ValueError("At least three eligible zones are required for this day")
        zones = np.random.default_rng(seed).choice(available, 3, replace=False).tolist()
    if len(zones) != 3 or len(set(zones)) != 3 or not set(zones).issubset(available):
        raise ValueError("Select three distinct eligible zones for the day")
    rows["weekly"] = weekly_naive(rows, data)
    rows["model"] = np.maximum(np.expm1(rows.y_pred_log), 0)
    start = pd.Timestamp(date).tz_localize("America/New_York")
    end = (pd.Timestamp(date) + pd.Timedelta(days=1)).tz_localize("America/New_York")
    hours = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="h", inclusive="left")
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(15, 4), constrained_layout=True)
    for ax, zone in zip(axes, zones):
        zone_rows = rows[rows.zone_id == zone].set_index("hour_utc").reindex(hours)
        ax.plot(hours, zone_rows.actual, label="Actual", color="red", linewidth=3)
        for column, label, color, linestyle in [
            ("model", "Model", "blue", "-"),
            ("weekly", "Previous week", "grey", "--"),
        ]:
            valid = np.isfinite(zone_rows.actual) & np.isfinite(zone_rows[column])
            if valid.any():
                rmse = np.sqrt(np.mean((zone_rows.loc[valid, column] - zone_rows.loc[valid, "actual"]) ** 2))
                error = f"{rmse:.2f}"
            else:
                error = "unavailable"
            ax.plot(hours, zone_rows[column], label=f"{label} (RMSE: {error})",
                    color=color, linestyle=linestyle, linewidth=2)
        ax.set_title(f"Zone {zone}")
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3), tz=start.tz))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M %Z", tz=start.tz))
        ax.set_xlim(hours[0], hours[-1])
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
    axes[0].set_ylabel("Pickups")
    fig.suptitle(f"{target} — {date} (New York)")
    return fig, axes

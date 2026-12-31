"""Use the latest already confirmed coordinate sample at each WGC callback."""
from .game_window import FPS, NS
from .recording import identity
from .state_features import valid_position


MAX_ARRIVAL_NS = NS // 10
# The compositor's frame time can lead callback entry (about 2 ms locally).
# Bound it to one nominal refresh and never label past callback entry.
MAX_SOURCE_LEAD_NS = NS // FPS
TOLERANCE_NS = 8_330_000


def _nonnegative_int(record, name):
    value = record.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} 必须是非负整数")
    return value


def source_time_ns(stamp):
    """WGC supplies the composition timestamp. Legacy captures use their midpoint."""
    start, end = stamp["capture_start_ns"], stamp["capture_end_ns"]
    if stamp.get("backend") != "wgc":
        return (start + end) // 2
    source = _nonnegative_int(stamp, "source_ns")
    if source == 0 or source > start + MAX_SOURCE_LEAD_NS:
        raise ValueError("WGC 的 source_ns 与回调时间不符，请核对单调时钟和单位")
    return source


def past_sample(frame, recent, used_tick):
    # _Writer can see trailing samples for continuity checks. Inspect only their
    # timestamps until a causal sample is found, skipping unconfirmed first reads.
    start = frame["capture_start_ns"]
    cutoff = min(frame["source_ns"], start)
    if start - frame["source_ns"] > MAX_ARRIVAL_NS:
        return "stale_frame", None
    if frame.get("duplicate_image"):
        return "duplicate_image", None
    if frame["capture_end_ns"] - start > NS // FPS:
        return "slow_capture", None
    if cutoff < frame["track_start_ns"]:
        return "before_track", None
    row = next((s for s in reversed(recent)
                if s["sample_ns"] <= cutoff and s["coordinate_status"] != "pending"), None)
    if row is None:
        return "no_past_sample", None
    if identity(row) != identity(frame):
        return "different_track", None
    if row["sample_start_ns"] < frame["track_start_ns"]:
        return "before_track", None
    if row["coordinate_status"] == "slow":
        return "slow_sample", None
    if cutoff - row["sample_ns"] > TOLERANCE_NS:
        return "stale", None
    if (row["sample_end_ns"] != row["sample_ns"] or row["coordinate_status"] != "valid"
            or not valid_position(row)):
        return "invalid_state", None
    if used_tick == (row["run_id"], row["episode"], row["state_tick"]):
        return "repeated_tick", None
    return "ok", row

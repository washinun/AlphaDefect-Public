"""Resolve the one observation format shared by an evaluation reset."""
from collections.abc import Mapping, Sequence

from sts2env.protocol import FORMAT_ALL, FORMAT_VERSION, format_for


def resolve_obs_format(
    character: str,
    checkpoints: Sequence[tuple[str, Mapping]],
    explicit: int | None = None,
) -> int | None:
    """Return None for legacy default behavior; never ignore conflicting metadata."""
    def checked(value, source: str) -> int:
        if type(value) is not int or not FORMAT_VERSION <= value <= FORMAT_ALL:
            raise ValueError(f"{source}: obs_format must be an integer from {FORMAT_VERSION} to {FORMAT_ALL}, got {value!r}")
        return value

    requested = checked(explicit, "--obs-format / --req-extra") if explicit is not None else None
    known, missing = [], []
    for path, blob in checkpoints:
        value = blob.get("obs_format")
        if value is None:
            missing.append(path)
        else:
            known.append((path, checked(value, path)))
    if len({value for _, value in known}) > 1:
        details = ", ".join(f"{path}={value}" for path, value in known)
        raise ValueError(f"Ensemble checkpoints disagree on obs_format: {details}. One reset cannot serve different formats.")
    if not known:
        return requested
    path, value = known[0]
    if requested is not None and requested != value:
        raise ValueError(f"Requested obs_format {requested} conflicts with checkpoint {path} (obs_format {value}).")
    if requested is None and missing and value != format_for(character):
        paths = ", ".join(missing)
        raise ValueError(f"Checkpoint(s) {paths} lack obs_format; {path} requires {value}, not the character default. "
                         f"Pass --obs-format {value} only if the legacy checkpoints use that format.")
    return value


def checkpoint_reset_options(character, checkpoints, explicit, request_extra):
    """Preserve unrelated reset fields and support the legacy JSON override."""
    if not isinstance(request_extra, dict):
        raise ValueError("--req-extra must contain a JSON object.")
    options = dict(request_extra)
    legacy = options.pop("obs_format", None)
    if explicit is not None and legacy is not None and (type(legacy) is not int or explicit != legacy):
        raise ValueError("--obs-format conflicts with obs_format in --req-extra.")
    fmt = resolve_obs_format(options.get("character", character), checkpoints, legacy if explicit is None else explicit)
    if fmt is not None:
        options["obs_format"] = fmt
    return options

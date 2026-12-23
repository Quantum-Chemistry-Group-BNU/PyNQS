from loguru import logger

from pynqs.distributed import get_rank


def resolve_checkpoint(checkpoint: str | None, deprecated_kwargs: dict) -> str | None:
    """Normalize the legacy checkpoint keyword."""
    legacy_checkpoint = deprecated_kwargs.pop("check_point", None)
    if legacy_checkpoint is None:
        return checkpoint
    if checkpoint is not None and checkpoint != legacy_checkpoint:
        raise ValueError("'checkpoint' and deprecated 'check_point' must refer to the same path")
    if get_rank() == 0:
        logger.warning(
            "'check_point' is deprecated and will be removed in a future version; "
            "use 'checkpoint' instead.",
            master=True,
        )
    return legacy_checkpoint

"""Single/Dual analysis mode helpers."""

SINGLE = "Single"
DUAL = "Dual"
MODE_CHOICES = [SINGLE, DUAL]
DEFAULT_MODE = DUAL


def is_single(mode) -> bool:
    """True only for "Single"; None/unknown values are treated as Dual."""
    return mode == SINGLE


def effective_reference(mode, ref_img):
    """Reference image to use: None in Single mode, else ref_img."""
    return None if is_single(mode) else ref_img

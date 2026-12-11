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


NEED_REFERENCE_MSG = "Please upload a reference image (or switch to Single mode)."


def require_reference(mode, ref_img):
    """Dual must not silently run Single-style when no Reference is uploaded."""
    if not is_single(mode) and ref_img is None:
        raise ValueError(NEED_REFERENCE_MSG)


def reference_bg_visible(bg_mode, mode) -> bool:
    """Reference background value box: shown for manual/dark_subtract BG, never in Single."""
    m = (bg_mode or "rolling").lower()
    return m in ("manual", "dark_subtract") and not is_single(mode)

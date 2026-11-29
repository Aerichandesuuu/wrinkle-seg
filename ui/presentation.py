"""Display-only formatting and previews;never used as model/scoring input."""
from __future__ import annotations
import math
from numbers import Integral,Real
from pathlib import Path
from PIL import Image

MISSING_VALUE = "Không có số đo"
_SEPARATORS = str.maketrans({",":".",".":","})

def _finite_nonnegative(value: object) -> float | None:
    """Reject invalid display values without inventing a zero measurement."""
    if isinstance(value,bool) or not isinstance(value,Real):return None
    try:number=float(value)
    except (OverflowError,ValueError):return None
    return (0.0 if number==0 else number) if math.isfinite(number) and number>=0 else None

def format_number(value: object,decimals: int = 2) -> str:
    """Return Vietnamese separators for a raw nonnegative number;no mutation."""
    if isinstance(decimals,bool) or not isinstance(decimals,int) or not 0<=decimals<=6:
        raise ValueError("Display precision must be an integer from0 to6")
    number=_finite_nonnegative(value)
    return MISSING_VALUE if number is None else f"{number:,.{decimals}f}".translate(_SEPARATORS)

def format_density(value: object) -> str:
    """Convert an existing0–1 density to percent text only;never recompute it."""
    number=_finite_nonnegative(value)
    return MISSING_VALUE if number is None or number>1 else format_number(number*100)+"%"

def format_area(value: object) -> str:
    """Show the original integer pixel count without deriving physical area."""
    if isinstance(value,bool) or not isinstance(value,Real):return MISSING_VALUE
    if isinstance(value,Integral):return f"{int(value):,}".replace(",",".") if value>=0 else MISSING_VALUE
    number=_finite_nonnegative(value)
    return MISSING_VALUE if number is None or not number.is_integer() else f"{int(number):,}".replace(",",".")

def percentile_progress(value: object) -> float | None:
    """Map a valid recorded percentile to a progress widget position,not a score."""
    number=_finite_nonnegative(value)
    return None if number is None or number>100 else number/100

def preview_image(source: Image.Image | str | Path,*,max_edge: int = 400,label_map: bool = False) -> Image.Image:
    """Return a bounded aspect-preserving copy;never save/resize scientific files."""
    if isinstance(max_edge,bool) or not isinstance(max_edge,int) or max_edge<=0:
        raise ValueError("Preview bound must be a positive integer")
    if isinstance(source,Image.Image):preview=source.copy()
    else:
        with Image.open(source) as original:preview=original.copy()
    # Categorical maps retain original colors;photographic previews use antialiasing.
    method=Image.Resampling.NEAREST if label_map else Image.Resampling.LANCZOS
    preview.thumbnail((max_edge,max_edge),method)
    return preview

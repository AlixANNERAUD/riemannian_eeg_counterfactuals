"""French number format for the text that the notebooks print."""

import re

_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")


def french_text(text) -> str:
    """Replace the decimal point between two digits by a decimal comma.

    Example: "0.713" becomes "0,713". A full stop that ends a sentence, and a
    full stop in a word such as "e.g.", stay as they are.
    """
    return _DECIMAL_POINT.sub(",", str(text))


def print_french(text) -> None:
    """Print a text with the French decimal comma."""
    print(french_text(text))

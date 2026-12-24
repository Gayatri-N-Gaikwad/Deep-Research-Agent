"""Dependency-free text folding so Hindi and Marathi spellings and digits compare equal."""

import unicodedata

_FOLD = str.maketrans({
    **{chr(0x0966 + digit): str(digit) for digit in range(10)},  # Devanagari digits
    "\u093c": None,  # nukta: spelled with or without
    "\u0901": "\u0902",  # chandrabindu and anusvara are used interchangeably
    "\u200c": None,
    "\u200d": None,
})

# Python's \w leaves out vowel signs, so a "whole word" needs the full Devanagari block.
DEVANAGARI = "\u0900-\u097f"


def fold(text: str) -> str:
    """Return NFC text with ASCII digits and without Devanagari spelling variants."""
    return unicodedata.normalize("NFC", str(text or "")).translate(_FOLD)


def is_devanagari(text: str) -> bool:
    return any("\u0900" <= char <= "\u097f" for char in text)

"""Helpers behind the Streamlit form: labels, automatic body type, price range."""
import json
import re
from pathlib import Path

FORM_DATA = json.loads(Path(__file__).with_name("form_data.json").read_text(encoding="utf-8"))

STATE_NAMES = {
    "al": "Alabama", "ak": "Alaska", "az": "Arizona", "ar": "Arkansas", "ca": "California",
    "co": "Colorado", "ct": "Connecticut", "de": "Delaware", "dc": "District of Columbia",
    "fl": "Florida", "ga": "Georgia", "hi": "Hawaii", "id": "Idaho", "il": "Illinois",
    "in": "Indiana", "ia": "Iowa", "ks": "Kansas", "ky": "Kentucky", "la": "Louisiana",
    "me": "Maine", "md": "Maryland", "ma": "Massachusetts", "mi": "Michigan",
    "mn": "Minnesota", "ms": "Mississippi", "mo": "Missouri", "mt": "Montana",
    "ne": "Nebraska", "nv": "Nevada", "nh": "New Hampshire", "nj": "New Jersey",
    "nm": "New Mexico", "ny": "New York", "nc": "North Carolina", "nd": "North Dakota",
    "oh": "Ohio", "ok": "Oklahoma", "or": "Oregon", "pa": "Pennsylvania",
    "ri": "Rhode Island", "sc": "South Carolina", "sd": "South Dakota", "tn": "Tennessee",
    "tx": "Texas", "ut": "Utah", "vt": "Vermont", "va": "Virginia", "wa": "Washington",
    "wv": "West Virginia", "wi": "Wisconsin", "wy": "Wyoming",
}
STATES_WITHOUT_DATA = sorted(set(STATE_NAMES) - set(FORM_DATA["states"]))
# States with data first, then the ones we have to be honest about.
STATES = sorted(STATE_NAMES, key=lambda s: (s in STATES_WITHOUT_DATA, STATE_NAMES[s]))

CONDITION_LABELS = {1: "1 · Poor", 2: "2 · Fair", 3: "3 · Average", 4: "4 · Good",
                    5: "5 · Excellent"}

# Short words that are names, not acronyms (everything else short is upper-cased).
_WORDS = {"kia", "ion", "sky", "fit", "rio", "vue", "eos", "new", "one", "pop", "lux",
          "car", "van", "and", "am", "fe", "big"}


def _label_token(tok: str) -> str:
    if tok in _WORDS:
        return tok.capitalize()
    if re.fullmatch(r"\d[\d.]*(i|d|xi|xd|li|h|t|x)?", tok):  # 328i, 2.0t, 1500
        return tok
    letters = re.sub(r"[^a-z]", "", tok)
    if len(letters) <= 3 or not re.search(r"[aeiouy]", letters):  # cl, f-150, bmw, glk
        return tok.upper()
    return tok.capitalize()


def display_name(raw: str) -> str:
    """Readable label for a lower-cased make / model / trim ("altima" -> "Altima")."""
    return re.sub(r"[^\s\-/()]+", lambda m: _label_token(m.group()), str(raw))


def state_label(code: str) -> str:
    return STATE_NAMES[code] + (" (no data)" if code in STATES_WITHOUT_DATA else "")


def default_trim(make: str, model: str) -> str | None:
    return FORM_DATA["cars"].get(make, {}).get(model, {}).get("trim")


def body_for(make: str, model: str, trim: str) -> str:
    """Most common body type for the car in the training data."""
    car = FORM_DATA["cars"].get(make, {}).get(model, {})
    return car.get("body_by_trim", {}).get(trim) or car.get("body", "Unknown")


def price_range(price: float) -> tuple[float, float]:
    """Range that held the real price for ~8 in 10 unseen cars at this price level."""
    band = [b for b in FORM_DATA["price_bands"] if price >= b["from"]][-1]
    return price * band["low"], price * band["high"]


def usd(value: float) -> str:
    """Dollar amount safe for Streamlit markdown, where $...$ means LaTeX."""
    return f"\\${value:,.0f}"

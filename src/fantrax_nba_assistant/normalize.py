"""Name, position, and NBA team abbreviation normalization helpers."""

from __future__ import annotations

import re
import unicodedata

# Canonical 3-letter NBA team abbreviations (NBA.com standard)
TEAM_ABBREV_MAP: dict[str, str] = {
    "ATL": "ATL",
    "BOS": "BOS",
    "BKN": "BKN",
    "BRK": "BKN",
    "NJN": "BKN",
    "CHA": "CHA",
    "CHO": "CHA",
    "CHH": "CHA",
    "CHI": "CHI",
    "CLE": "CLE",
    "DAL": "DAL",
    "DEN": "DEN",
    "DET": "DET",
    "GS": "GSW",
    "GSW": "GSW",
    "HOU": "HOU",
    "IND": "IND",
    "LAC": "LAC",
    "LAL": "LAL",
    "MEM": "MEM",
    "MIA": "MIA",
    "MIL": "MIL",
    "MIN": "MIN",
    "NO": "NOP",
    "NOP": "NOP",
    "NOH": "NOP",
    "NY": "NYK",
    "NYK": "NYK",
    "OKC": "OKC",
    "ORL": "ORL",
    "PHI": "PHI",
    "PHO": "PHX",
    "PHX": "PHX",
    "POR": "POR",
    "SAC": "SAC",
    "SA": "SAS",
    "SAS": "SAS",
    "TOR": "TOR",
    "UTA": "UTA",
    "UTAH": "UTA",
    "WAS": "WAS",
    "WSH": "WAS",
}

_SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?$", re.IGNORECASE)
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")


def normalize_team_abbrev(abbrev: str | None) -> str:
    """Normalize an NBA team abbreviation across Fantrax, ESPN, and NBA.com."""
    if not abbrev:
        return ""
    cleaned = abbrev.strip().upper()
    if cleaned in {"(N/A)", "N/A", "FA", "NONE", "-"}:
        return ""
    return TEAM_ABBREV_MAP.get(cleaned, cleaned)


def format_display_name(raw_name: str) -> str:
    """Convert Fantrax 'Last, First' format to 'First Last' when present."""
    name = raw_name.strip()
    if "," in name:
        parts = [p.strip() for p in name.split(",", 1)]
        if parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return name


def normalize_player_name(raw_name: str) -> str:
    """Produce a canonical lowercase ASCII key for matching players across APIs."""
    display = format_display_name(raw_name)
    # Strip diacritics (e.g. Jokić -> Jokic, Dončić -> Doncic, Şengün -> Sengun)
    decomposed = unicodedata.normalize("NFKD", display)
    ascii_name = decomposed.encode("ascii", "ignore").decode("ascii")
    # Collapse initials like "P.J." -> "PJ" and strip apostrophes ("Day'Ron" -> "DayRon")
    ascii_name = re.sub(r"\b([A-Za-z])\.\s*([A-Za-z])\.", r"\1\2", ascii_name)
    ascii_name = ascii_name.replace("'", "").replace("`", "")
    lowered = ascii_name.lower()
    lowered = _NON_ALNUM_SPACE_RE.sub(" ", lowered)
    lowered = " ".join(lowered.split())
    lowered = _SUFFIX_RE.sub("", lowered).strip()
    return lowered


def parse_positions(raw_positions: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """Parse Fantrax position strings like 'PG,SG' or ['PG', 'SG'] into uppercase tuples."""
    if not raw_positions:
        return ()
    if isinstance(raw_positions, (list, tuple)):
        tokens = [str(p).strip().upper() for p in raw_positions if str(p).strip()]
    else:
        tokens = [p.strip().upper() for p in re.split(r"[,/|\s]+", raw_positions) if p.strip()]
    # Deduplicate preserving order
    seen: set[str] = set()
    result: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            result.append(token)
    return tuple(result)

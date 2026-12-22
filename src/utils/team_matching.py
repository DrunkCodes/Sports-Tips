from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# Common multi-provider team aliases (Football-Data.co.uk vs ESPN vs Kambi vs OpenLigaDB)
KNOWN_ALIASES: dict[str, str] = {
    "sheff wed": "sheffield wednesday",
    "sheff utd": "sheffield united",
    "nott'm forest": "nottingham forest",
    "nottm forest": "nottingham forest",
    "west brom": "west bromwich albion",
    "wba": "west bromwich albion",
    "qpr": "queens park rangers",
    "middlesbrough": "middlesbrough",
    "preston": "preston north end",
    "blackburn": "blackburn rovers",
    "coventry": "coventry city",
    "oxford": "oxford united",
    "plymouth": "plymouth argyle",
    "luton": "luton town",
    "derby": "derby county",
    "wolves": "wolverhampton wanderers",
    "brighton": "brighton hove albion",
    "man united": "manchester united",
    "man city": "manchester city",
    "newcastle": "newcastle united",
    "leeds": "leeds united",
    "leicester": "leicester city",
    "ipswich": "ipswich town",
    "norwich": "norwich city",
    "swansea": "swansea city",
    "cardiff": "cardiff city",
    "stoke": "stoke city",
    "hull": "hull city",
    "bristol city": "bristol city",
    "bristol rovers": "bristol rovers",
    "mk dons": "milton keynes dons",
    "notts county": "notts county",
    "afc wimbledon": "wimbledon",
    "m'gladbach": "borussia monchengladbach",
    "ein frankfurt": "eintracht frankfurt",
    "greuther furth": "spvgg greuther furth",
    "spvgg greuther furth": "greuther furth",
    "fck": "kaiserslautern",
    "1. fc kaiserslautern": "kaiserslautern",
    "1. fc nurnberg": "nurnberg",
    "1. fc koln": "koln",
    "1. fc magdeburg": "magdeburg",
    "fortuna dusseldorf": "dusseldorf",
    "hertha": "hertha berlin",
    "hertha bsc": "hertha berlin",
    "karlsruher": "karlsruhe",
    "karlsruher sc": "karlsruhe",
    "hamburger sv": "hamburg",
    "hannover 96": "hannover",
    "paderborn": "sc paderborn",
    "sc paderborn 07": "sc paderborn",
    "schalke 04": "schalke",
    "fc schalke 04": "schalke",
    "sv elversberg": "elversberg",
    "spvgg unterhaching": "unterhaching",
    "dynamo dresden": "dresden",
    "sg dynamo dresden": "dresden",
    "arminia bielefeld": "bielefeld",
    "dsc arminia bielefeld": "bielefeld",
    "energie cottbus": "cottbus",
    "hansa rostock": "rostock",
    "fc hansa rostock": "rostock",
    "alemannia aachen": "aachen",
    "rot-weiss essen": "essen",
    "wehen wiesbaden": "wiesbaden",
    "sv wehen wiesbaden": "wiesbaden",
    "st. etienne": "saint etienne",
    "paris fc": "paris fc",
    "psg": "paris saint germain",
    "paris sg": "paris saint germain",
    "ath bilbao": "athletic bilbao",
    "ath madrid": "atletico madrid",
    "espanol": "espanyol",
    "sp gijon": "sporting gijon",
    "oviedo": "real oviedo",
    "zaragoza": "real zaragoza",
    "valladolid": "real valladolid",
    "sociedad": "real sociedad",
    "betis": "real betis",
    "celta": "celta vigo",
    "deportivo": "deportivo la coruna",
    "la coruna": "deportivo la coruna",
    "racing santander": "santander",
    "inter": "inter milan",
    "internazionale": "inter milan",
    "verona": "hellas verona",
    "spazia": "spezia",
    "salernitana": "us salernitana",
}

NOISE_TOKENS = {
    "fc", "sc", "ac", "cf", "afc", "bc", "hc", "sk", "fk", "if", "bk",
    "sv", "tsv", "vfl", "vfb", "ud", "cd", "rcd", "us", "as", "ss", "ssc",
    "club", "deportivo", "sporting", "basket", "basketball", "hockey", "ice",
    "eishockey", "ev", "ec", "erc", "ehc", "fischtown", "1", "04", "05", "07", "96", "1860",
}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


_TENNIS_INIT_RE = re.compile(r"^[a-z]{1,2}\.?(-[a-z]{1,2}\.?)*$")


def canonical_tennis_player(name: str) -> str:
    """
    Normalizes ATP/WTA player names across `tennis-data.co.uk` ('Tiafoe F.', 'De Minaur A.', 'Struff J.-L.')
    and Kambi ('Tiafoe, Frances', 'De Minaur, Alex', 'Frances Tiafoe') into '<surname> <first_initial>'.
    """
    if not name:
        return ""
    s = strip_accents(name).lower().strip()
    if "," in s:
        # Format: "De Minaur, Alex" or "Sinner, Jannik"
        parts = [p.strip() for p in s.split(",", 1)]
        surname = re.sub(r"[^a-z\s]", " ", parts[0])
        surname = re.sub(r"\s+", " ", surname).strip()
        first_clean = re.sub(r"[^a-z\s]", " ", parts[1]).strip()
        first_init = first_clean[0] if first_clean else ""
        return f"{surname} {first_init}".strip()

    raw_tokens = [t for t in s.split() if t]
    if len(raw_tokens) == 1:
        return re.sub(r"[^a-z]", "", raw_tokens[0])

    # Format: "Tiafoe F.", "De Minaur A.", "Struff J.-L.", "Zhang Zh."
    last_tok = raw_tokens[-1]
    if (len(last_tok) == 1 or "." in last_tok) and _TENNIS_INIT_RE.match(last_tok):
        # Collect surname tokens (everything before trailing initials)
        surname_toks = raw_tokens[:-1]
        while len(surname_toks) > 1 and (len(surname_toks[-1]) == 1 or "." in surname_toks[-1]) and _TENNIS_INIT_RE.match(surname_toks[-1]):
            last_tok = surname_toks.pop()
        surname = re.sub(r"[^a-z\s]", " ", " ".join(surname_toks))
        surname = re.sub(r"\s+", " ", surname).strip()
        first_init = re.sub(r"[^a-z]", "", last_tok)[:1]
        return f"{surname} {first_init}".strip()

    # Format: "Frances Tiafoe", "Alex de Minaur", "Felix Auger-Aliassime"
    first_clean = re.sub(r"[^a-z]", "", raw_tokens[0])
    first_init = first_clean[:1]
    surname = re.sub(r"[^a-z\s]", " ", " ".join(raw_tokens[1:]))
    surname = re.sub(r"\s+", " ", surname).strip()
    return f"{surname} {first_init}".strip()


def canonical_team_name(name: str, sport: str | None = None) -> str:
    if not name:
        return ""
    if sport == "tennis":
        return canonical_tennis_player(name)
    s = strip_accents(name).lower().strip()
    s = s.replace("&", " and ")
    # Direct alias lookup before stripping punctuation
    if s in KNOWN_ALIASES:
        s = KNOWN_ALIASES[s]
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in KNOWN_ALIASES:
        s = KNOWN_ALIASES[s]

    tokens = [
        t for t in s.split()
        if t not in NOISE_TOKENS and not (t.isdigit() and len(t) in (2, 4))
    ]
    if not tokens:
        tokens = s.split()
    cleaned = " ".join(tokens)
    return KNOWN_ALIASES.get(cleaned, cleaned)


def team_similarity(name_a: str, name_b: str, sport: str | None = None) -> float:
    ca = canonical_team_name(name_a, sport=sport)
    cb = canonical_team_name(name_b, sport=sport)
    if not ca or not cb:
        return 0.0
    if ca == cb:
        return 1.0
    # Substring containment for multi-word school/mascot names (e.g. "Akron" vs "Akron Zips", "Hershey" vs "Hershey Bears")
    ta = set(ca.split())
    tb = set(cb.split())
    if ta and tb:
        if ta.issubset(tb) or tb.issubset(ta):
            # Guard against generic single-word overlaps like "united" or "city"
            overlap = ta & tb
            if any(len(tok) >= 4 and tok not in {"city", "united", "state", "tech", "real"} for tok in overlap):
                return 0.93
        jaccard = len(ta & tb) / len(ta | tb)
    else:
        jaccard = 0.0

    seq = SequenceMatcher(None, ca, cb).ratio()
    return max(seq, jaccard * 0.95)


def match_fixture_pair(
    home_a: str,
    away_a: str,
    home_b: str,
    away_b: str,
    threshold: float = 0.74,
    sport: str | None = None,
) -> tuple[bool, float]:
    sim_h = team_similarity(home_a, home_b, sport=sport)
    sim_a = team_similarity(away_a, away_b, sport=sport)
    joint = (sim_h + sim_a) / 2.0
    is_match = (sim_h >= 0.62 and sim_a >= 0.62 and joint >= threshold)
    return is_match, joint

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.db.models import MatchRecord

# Reference city coordinates (lat, lon) for Haversine travel distance calculation across key bus/pro leagues
CITY_COORDS: dict[str, tuple[float, float]] = {
    "london": (51.5074, -0.1278),
    "birmingham": (52.4862, -1.8904),
    "leeds": (53.8008, -1.5491),
    "sheffield": (53.3811, -1.4701),
    "manchester": (53.4808, -2.2426),
    "liverpool": (53.4084, -2.9916),
    "newcastle": (54.9783, -1.6178),
    "sunderland": (54.9069, -1.3838),
    "middlesbrough": (54.5742, -1.2350),
    "plymouth": (50.3755, -4.1427),
    "cardiff": (51.4816, -3.1791),
    "swansea": (51.6214, -3.9436),
    "norwich": (52.6309, 1.2974),
    "bristol": (51.4545, -2.5879),
    "portsmouth": (50.8198, -1.0880),
    "berlin": (52.5200, 13.4050),
    "hamburg": (53.5511, 9.9937),
    "munich": (48.1351, 11.5820),
    "cologne": (50.9375, 6.9603),
    "dusseldorf": (51.2277, 6.7735),
    "kaiserslautern": (49.4401, 7.7491),
    "nuremberg": (49.4521, 11.0767),
    "hannover": (52.3759, 9.7320),
    "dresden": (51.0504, 13.7373),
    "rostock": (54.0924, 12.0991),
    "karlsruhe": (49.0069, 8.4037),
    "rosenheim": (47.8571, 12.1281),
    "ravensburg": (47.7819, 9.6117),
    "kassel": (51.3127, 9.4797),
    "krefeld": (51.3388, 6.5853),
    "landshut": (48.5442, 12.1469),
    "paris": (48.8566, 2.3522),
    "metz": (49.1193, 6.1757),
    "bordeaux": (44.8378, -0.5792),
    "bastia": (42.6973, 9.4509),
    "madrid": (40.4168, -3.7038),
    "barcelona": (41.3874, 2.1686),
    "zaragoza": (41.6488, -0.8891),
    "malaga": (36.7213, -4.4214),
    "santander": (43.4623, -3.8099),
    "rome": (41.9028, 12.4964),
    "milan": (45.4642, 9.1900),
    "palermo": (38.1157, 13.3615),
    "bari": (41.1171, 16.8719),
    "venice": (45.4408, 12.3155),
    "hershey": (40.2859, -76.6502),
    "cleveland": (41.4993, -81.6944),
    "grand rapids": (42.9634, -85.6681),
    "rochester": (43.1566, -77.6088),
    "syracuse": (43.0481, -76.1474),
    "toronto": (43.6532, -79.3832),
    "laval": (45.6066, -73.7124),
    "belleville": (44.1628, -77.3832),
    "chicago": (41.8781, -87.6298),
    "milwaukee": (43.0389, -87.9065),
    "san diego": (32.7157, -117.1611),
    "abbotsford": (49.0504, -122.3045),
    "calgary": (51.0447, -114.0719),
    "charlotte": (35.2271, -80.8431),
    "providence": (41.8240, -71.4128),
    "hartford": (41.7658, -72.6734),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def lookup_city_coords(city_str: str | None) -> tuple[float, float] | None:
    if not city_str:
        return None
    clean = city_str.split(",")[0].strip().lower()
    return CITY_COORDS.get(clean)


@dataclass
class TeamLogistics:
    rest_hours: float
    games_in_3d: int        # Including today's game (3 => 3-in-3 bus cliff!)
    games_in_4d: int        # Including today's game (3 => 3-in-4 nights!)
    games_in_7d: int        # Including today's game (3+ => thin-squad mid-week congestion)
    consecutive_away: int   # Road trip length entering today
    travel_km_7d: float
    is_back_to_back: bool
    is_3_in_3_bus: bool
    fatigue_index: float    # 0.0 (fresh) to 1.0 (extreme biological fatigue)


def compute_team_logistics(
    team_canonical: str,
    sport: str,
    target_kickoff: datetime,
    target_venue_city: str | None,
    is_away_today: bool,
    completed_matches: list[MatchRecord],
) -> TeamLogistics:
    team_games = [
        m for m in completed_matches
        if (m.home_canonical == team_canonical or m.away_canonical == team_canonical)
        and m.kickoff_utc < target_kickoff
    ]
    team_games.sort(key=lambda m: m.kickoff_utc)

    if not team_games:
        return TeamLogistics(
            rest_hours=168.0,
            games_in_3d=1,
            games_in_4d=1,
            games_in_7d=1,
            consecutive_away=1 if is_away_today else 0,
            travel_km_7d=0.0,
            is_back_to_back=False,
            is_3_in_3_bus=False,
            fatigue_index=0.0,
        )

    last_game = team_games[-1]
    rest_hours = max(12.0, (target_kickoff - last_game.kickoff_utc).total_seconds() / 3600.0)

    c_3d = 1 + sum(1 for m in team_games if (target_kickoff - m.kickoff_utc) <= timedelta(hours=56))
    c_4d = 1 + sum(1 for m in team_games if (target_kickoff - m.kickoff_utc) <= timedelta(hours=86))
    c_7d = 1 + sum(1 for m in team_games if (target_kickoff - m.kickoff_utc) <= timedelta(hours=162))

    # Consecutive away games
    consec_away = 1 if is_away_today else 0
    for m in reversed(team_games):
        if m.away_canonical == team_canonical:
            consec_away += 1
        else:
            break

    # 7-day travel km (exact Haversine when cities known, conservative 280km road-leg estimate otherwise)
    recent_week = [m for m in team_games if (target_kickoff - m.kickoff_utc) <= timedelta(days=7)]
    travel_km = 0.0
    prev_coords: tuple[float, float] | None = None
    for m in recent_week:
        c = lookup_city_coords(m.venue_city)
        if prev_coords and c:
            travel_km += haversine_km(prev_coords[0], prev_coords[1], c[0], c[1])
        elif m.away_canonical == team_canonical:
            travel_km += 260.0
        if c:
            prev_coords = c

    today_coords = lookup_city_coords(target_venue_city)
    if prev_coords and today_coords:
        travel_km += haversine_km(prev_coords[0], prev_coords[1], today_coords[0], today_coords[1])
    elif is_away_today:
        travel_km += 280.0

    is_b2b = rest_hours <= 30.0
    is_3in3 = (sport == "hockey" and c_3d >= 3)

    # Biological Fatigue Index (0.0 -> 1.0)
    fatigue = 0.0
    if sport in ("hockey", "basketball"):
        if is_3in3:
            fatigue += 0.55
        elif is_b2b:
            fatigue += 0.36
        elif rest_hours < 46:
            fatigue += 0.16
        if c_4d >= 3:
            fatigue += 0.20
        if c_7d >= 4:
            fatigue += 0.12
    else:  # Soccer
        if rest_hours < 66:
            fatigue += 0.38
        elif rest_hours < 84:
            fatigue += 0.24
        if c_7d >= 3:
            fatigue += 0.25

    if is_away_today and consec_away >= 2:
        fatigue += min(0.20, 0.07 * consec_away)
    if travel_km >= 650:
        fatigue += 0.12

    return TeamLogistics(
        rest_hours=round(rest_hours, 1),
        games_in_3d=c_3d,
        games_in_4d=c_4d,
        games_in_7d=c_7d,
        consecutive_away=consec_away,
        travel_km_7d=round(travel_km, 0),
        is_back_to_back=is_b2b,
        is_3_in_3_bus=is_3in3,
        fatigue_index=min(1.0, round(fatigue, 3)),
    )

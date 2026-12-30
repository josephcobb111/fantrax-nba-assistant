"""6-team NBA fantasy playoff bracket simulator (Top-2 Byes, Periods 19-21)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from fantrax_nba_assistant.models import InjuryReport, PlayerStats, TeamRoster
from fantrax_nba_assistant.normalize import normalize_player_name
from fantrax_nba_assistant.season_sim import (
    _DEFAULT_ACTIVE_LIMITS,
    ManagerStreamingProfile,
    MatchupPeriod,
    ProjectedStanding,
    TeamStanding,
    TeamWeekProjection,
    _build_team_sim_roster,
    _expand_slots,
    _normal_win_prob,
    _simulate_team_period,
    build_streaming_profiles,
    simulate_remaining_season,
)


@dataclass(frozen=True)
class PlayoffSeed:
    """One seeded team entering the 6-team playoff bracket."""

    seed: int
    team_id: str
    team_name: str
    is_my_team: bool
    has_bye: bool
    current_record: str
    projected_record: str
    projected_points_for: float = 0.0
    stream_tier: str = ""
    claims_per_week: float | None = None


@dataclass(frozen=True)
class PlayoffMatchupForecast:
    """Projected head-to-head outcome for one playoff matchup in a specific period."""

    round_num: int  # 1 (Quarterfinals) | 2 (Semifinals) | 3 (Championship)
    round_name: str
    slot_label: str  # e.g. "QF1 (4v5)", "SF1 (1 vs 4/5)", "CHAMPIONSHIP"
    period: int
    period_label: str
    days_in_period: int
    higher_seed: PlayoffSeed
    lower_seed: PlayoffSeed
    higher_points: float
    higher_median_points: float
    lower_points: float
    lower_median_points: float
    margin: float  # higher - lower
    median_margin: float
    higher_win_prob: float
    lower_win_prob: float
    higher_games: int
    lower_games: int
    projected_winner: PlayoffSeed
    projected_winner_prob: float
    joint_likelihood: float = 1.0  # probability this exact pairing occurs in this round


@dataclass(frozen=True)
class TeamPlayoffOdds:
    """Exact bracket advancement and title odds plus period-by-period projections for one playoff seed."""

    seed: PlayoffSeed
    make_semis_prob: float
    make_finals_prob: float
    win_champ_prob: float
    period_projections: dict[int, TeamWeekProjection] = field(default_factory=dict)
    total_playoff_points: float = 0.0
    total_playoff_games: int = 0
    avg_round_points: float = 0.0


@dataclass(frozen=True)
class PlayoffSimulationResult:
    """Complete 3-round, 6-team playoff bracket forecast with exact analytical odds."""

    my_team_id: str
    my_team_name: str
    seed_source: str  # "projected" | "current" | "custom"
    fppg_source: str
    modeled_streaming: bool
    playoff_periods: list[MatchupPeriod]
    seeds: list[PlayoffSeed]  # ordered 1..6
    projected_champion: PlayoffSeed
    projected_champion_prob: float
    odds_favorite: PlayoffSeed
    odds_favorite_prob: float
    round1_matchups: list[PlayoffMatchupForecast]  # [QF1 (4v5), QF2 (3v6)]
    round2_projected: list[PlayoffMatchupForecast]  # [SF1 (1 vs QF1w), SF2 (2 vs QF2w)]
    round2_alternates: list[PlayoffMatchupForecast]  # conditional alt pairings for SF1/SF2
    finals_projected: PlayoffMatchupForecast
    finals_top_pairings: list[PlayoffMatchupForecast]  # all 9 possible Finals ranked by likelihood
    team_odds: list[TeamPlayoffOdds]  # sorted by championship odds desc
    my_team_seed: PlayoffSeed | None = None
    my_team_odds: TeamPlayoffOdds | None = None
    my_matchup_paths: list[PlayoffMatchupForecast] = field(default_factory=list)
    playoff_injury_notes: list[str] = field(default_factory=list)


def _matchup_forecast(
    *,
    round_num: int,
    round_name: str,
    slot_label: str,
    period: MatchupPeriod,
    team_a: PlayoffSeed,
    team_b: PlayoffSeed,
    proj_a: TeamWeekProjection,
    proj_b: TeamWeekProjection,
    joint_likelihood: float = 1.0,
) -> PlayoffMatchupForecast:
    """Compute exact normal-approximation matchup forecast between two seeds in one playoff period."""
    # Order higher_seed first (smaller seed number)
    if team_a.seed <= team_b.seed:
        hi, lo, p_hi, p_lo = team_a, team_b, proj_a, proj_b
    else:
        hi, lo, p_hi, p_lo = team_b, team_a, proj_b, proj_a

    margin = round(p_hi.projected_points - p_lo.projected_points, 1)
    med_margin = round(p_hi.projected_median_points - p_lo.projected_median_points, 1)
    sigma = math.sqrt(p_hi.std_dev**2 + p_lo.std_dev**2)
    hi_prob = _normal_win_prob(margin, sigma)
    lo_prob = 1.0 - hi_prob

    if p_hi.projected_points >= p_lo.projected_points:
        winner = hi
        winner_prob = hi_prob
    else:
        winner = lo
        winner_prob = lo_prob

    return PlayoffMatchupForecast(
        round_num=round_num,
        round_name=round_name,
        slot_label=slot_label,
        period=period.period,
        period_label=period.label,
        days_in_period=len(period.game_dates),
        higher_seed=hi,
        lower_seed=lo,
        higher_points=p_hi.projected_points,
        higher_median_points=p_hi.projected_median_points,
        lower_points=p_lo.projected_points,
        lower_median_points=p_lo.projected_median_points,
        margin=margin,
        median_margin=med_margin,
        higher_win_prob=round(hi_prob, 4),
        lower_win_prob=round(lo_prob, 4),
        higher_games=p_hi.games_started,
        lower_games=p_lo.games_started,
        projected_winner=winner,
        projected_winner_prob=round(winner_prob, 4),
        joint_likelihood=round(joint_likelihood, 4),
    )


def _format_record(w: int, losses: int, t: int) -> str:
    return f"{w}-{losses}-{t}" if t > 0 else f"{w}-{losses}"


def _resolve_custom_seeds(
    custom_seed_queries: list[str],
    rosters: dict[str, TeamRoster],
    standings_by_id: dict[str, TeamStanding],
    proj_by_id: dict[str, ProjectedStanding],
    my_team_id: str,
    stream_profiles: dict[str, ManagerStreamingProfile],
) -> list[PlayoffSeed]:
    """Match 6 user-supplied team name queries (in seed order 1..6) to PlayoffSeed objects."""
    if len(custom_seed_queries) != 6:
        raise ValueError(f"--seeds must specify exactly 6 teams in seed order 1..6 (got {len(custom_seed_queries)}).")

    seeds: list[PlayoffSeed] = []
    used_ids: set[str] = set()
    for idx, query in enumerate(custom_seed_queries, start=1):
        needle = query.strip().lower()
        matches = [tid for tid, r in rosters.items() if len(r.entries) >= 3 and (needle == tid.lower() or needle in r.team_name.lower())]
        if len(matches) != 1:
            exact = [tid for tid in matches if rosters[tid].team_name.strip().lower() == needle]
            if len(exact) == 1:
                matches = exact
            else:
                raise ValueError(f"Could not uniquely match playoff seed #{idx} '{query}' (matches: {len(matches)}).")
        tid = matches[0]
        if tid in used_ids:
            raise ValueError(f"Duplicate team '{rosters[tid].team_name}' in --seeds.")
        used_ids.add(tid)

        st = standings_by_id.get(tid)
        pr = proj_by_id.get(tid)
        sp = stream_profiles.get(tid)
        cur_rec = _format_record(st.wins, st.losses, st.ties) if st else "0-0"
        proj_rec = _format_record(pr.projected_wins, pr.projected_losses, pr.projected_ties) if pr else cur_rec
        seeds.append(
            PlayoffSeed(
                seed=idx,
                team_id=tid,
                team_name=rosters[tid].team_name,
                is_my_team=(tid == my_team_id),
                has_bye=(idx <= 2),
                current_record=cur_rec,
                projected_record=proj_rec,
                projected_points_for=pr.projected_points_for if pr else (st.total_points_for if st else 0.0),
                stream_tier=sp.activity_tier if sp else "",
                claims_per_week=sp.claims_per_week if sp else None,
            )
        )
    return seeds


def simulate_playoffs(
    *,
    my_team_id: str,
    rosters: dict[str, TeamRoster],
    standings: list[TeamStanding],
    regular_season_periods: list[MatchupPeriod],
    playoff_periods: list[MatchupPeriod],
    has_league_median: bool,
    stats_by_name: dict[str, PlayerStats],
    injuries_by_name: dict[str, InjuryReport],
    schedule_by_date: dict[date, set[str]],
    active_limits: dict[str, int] | None = None,
    max_roster_size: int | None = 15,
    fppg_source: str = "blended",
    seed_source: str = "projected",
    custom_seeds: list[str] | None = None,
    drop_queries: list[str] | None = None,
    today: date | None = None,
    claim_history: list[dict[str, Any]] | None = None,
    model_streaming: bool = False,
) -> PlayoffSimulationResult:
    """Simulate a 3-round, 6-team playoff bracket (Top-2 Byes, Periods 19-21).

    Bracket structure:
      - Round 1 (playoff_periods[0], e.g. P19): #1 BYE, #2 BYE, #4 vs #5 (QF1), #3 vs #6 (QF2)
      - Round 2 (playoff_periods[1], e.g. P20): #1 vs Winner(4v5) (SF1), #2 vs Winner(3v6) (SF2)
      - Round 3 (playoff_periods[2], e.g. P21): Winner(SF1) vs Winner(SF2) (Championship)
    """
    if len(playoff_periods) != 3:
        raise ValueError(f"Expected exactly 3 playoff periods (Rounds 1-3), got {len(playoff_periods)}.")
    if my_team_id not in rosters:
        raise ValueError(f"Team ID '{my_team_id}' not found in league rosters.")

    ordered_po_periods = sorted(playoff_periods, key=lambda p: p.period)
    p_r1, p_r2, p_r3 = ordered_po_periods

    limits = dict(active_limits or _DEFAULT_ACTIVE_LIMITS)
    slots = _expand_slots(limits)
    standings_by_id = {s.team_id: s for s in standings}
    explicit_drops = {normalize_player_name(q) for q in (drop_queries or []) if q.strip()}

    # Active teams (exclude empty dummy draft teams)
    active_team_ids = {tid for tid, r in rosters.items() if len(r.entries) >= 3}
    active_team_ids.add(my_team_id)

    decisions_per_period = 2 if has_league_median else 1
    completed_periods = max((s.games_played for s in standings), default=0) // decisions_per_period
    team_names_map = {
        tid: (rosters[tid].team_name if tid in rosters else (standings_by_id[tid].team_name if tid in standings_by_id else tid))
        for tid in active_team_ids
    }
    stream_profiles: dict[str, ManagerStreamingProfile] = {}
    if claim_history:
        stream_profiles = build_streaming_profiles(
            claim_history,
            active_team_ids=active_team_ids,
            team_names=team_names_map,
            completed_periods=completed_periods,
        )

    # Compute projected regular-season standings whenever remaining regular-season periods exist
    proj_standings_list: list[ProjectedStanding] = []
    if regular_season_periods:
        reg_sim = simulate_remaining_season(
            my_team_id=my_team_id,
            rosters=rosters,
            standings=standings,
            periods=regular_season_periods,
            has_league_median=has_league_median,
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            schedule_by_date=schedule_by_date,
            active_limits=limits,
            max_roster_size=max_roster_size,
            fppg_source=fppg_source,
            playoff_spots=6,
            drop_queries=drop_queries,
            today=today,
            claim_history=claim_history,
            model_streaming=model_streaming,
        )
        proj_standings_list = reg_sim.standings
    proj_by_id = {ps.team_id: ps for ps in proj_standings_list}

    # Resolve Top 6 playoff seeds
    effective_seed_source = seed_source
    seeds: list[PlayoffSeed] = []
    if custom_seeds:
        effective_seed_source = "custom"
        seeds = _resolve_custom_seeds(custom_seeds, rosters, standings_by_id, proj_by_id, my_team_id, stream_profiles)
    elif seed_source == "current" or not proj_standings_list:
        effective_seed_source = "current"
        ranked_current = sorted(
            [s for s in standings if s.team_id in active_team_ids],
            key=lambda s: (s.rank if s.rank > 0 else 999, -s.wins, s.losses, -s.total_points_for),
        )
        if len(ranked_current) < 6:
            raise ValueError(f"Need at least 6 active teams for a 6-team playoff bracket (found {len(ranked_current)}).")
        for idx, st in enumerate(ranked_current[:6], start=1):
            pr = proj_by_id.get(st.team_id)
            sp = stream_profiles.get(st.team_id)
            cur_rec = _format_record(st.wins, st.losses, st.ties)
            proj_rec = _format_record(pr.projected_wins, pr.projected_losses, pr.projected_ties) if pr else cur_rec
            seeds.append(
                PlayoffSeed(
                    seed=idx,
                    team_id=st.team_id,
                    team_name=rosters[st.team_id].team_name if st.team_id in rosters else st.team_name,
                    is_my_team=(st.team_id == my_team_id),
                    has_bye=(idx <= 2),
                    current_record=cur_rec,
                    projected_record=proj_rec,
                    projected_points_for=pr.projected_points_for if pr else st.total_points_for,
                    stream_tier=sp.activity_tier if sp else "",
                    claims_per_week=sp.claims_per_week if sp else None,
                )
            )
    else:
        if len(proj_standings_list) < 6:
            raise ValueError(f"Need at least 6 active teams for a 6-team playoff bracket (found {len(proj_standings_list)}).")
        for idx, pr in enumerate(proj_standings_list[:6], start=1):
            sp = stream_profiles.get(pr.team_id)
            seeds.append(
                PlayoffSeed(
                    seed=idx,
                    team_id=pr.team_id,
                    team_name=pr.team_name,
                    is_my_team=(pr.team_id == my_team_id),
                    has_bye=(idx <= 2),
                    current_record=_format_record(pr.current_wins, pr.current_losses, pr.current_ties),
                    projected_record=_format_record(pr.projected_wins, pr.projected_losses, pr.projected_ties),
                    projected_points_for=pr.projected_points_for,
                    stream_tier=sp.activity_tier if sp else "",
                    claims_per_week=sp.claims_per_week if sp else None,
                )
            )

    seed_by_num = {s.seed: s for s in seeds}
    s1, s2, s3, s4, s5, s6 = (seed_by_num[i] for i in range(1, 7))

    # Build playoff-window rosters (from today/start through end of P21 so return dates & IR caps resolve accurately)
    sim_start = today or p_r1.start_date
    sim_end = p_r3.game_dates[-1]
    po_rosters: dict[str, list] = {}
    injury_notes: list[str] = []
    for seed_obj in seeds:
        tid = seed_obj.team_id
        r_players, notes = _build_team_sim_roster(
            rosters[tid],
            stats_by_name=stats_by_name,
            injuries_by_name=injuries_by_name,
            sim_start=sim_start,
            sim_end=sim_end,
            fppg_source=fppg_source,
            max_roster_size=max_roster_size,
            explicit_drops=explicit_drops if tid == my_team_id else None,
        )
        po_rosters[tid] = r_players
        # Keep notes relevant to playoff availability (Out with no return date, or returning near/during playoffs)
        for note in notes:
            if "assumed out" in note or "2027-02-" in note or "2027-03-" in note or "2027-04-" in note:
                injury_notes.append(note)

    # Project every playoff seed across all 3 playoff periods (P19, P20, P21)
    proj_by_period: dict[int, dict[int, TeamWeekProjection]] = {p.period: {} for p in ordered_po_periods}
    for period in ordered_po_periods:
        period_weeks = len(period.game_dates) / 7.0
        for seed_obj in seeds:
            proj = _simulate_team_period(
                team_id=seed_obj.team_id,
                team_name=seed_obj.team_name,
                period=period,
                roster_players=po_rosters[seed_obj.team_id],
                schedule_by_date=schedule_by_date,
                slots=slots,
            )
            if model_streaming and seed_obj.team_id in stream_profiles:
                boost = round(stream_profiles[seed_obj.team_id].est_stream_boost_fp_week * period_weeks, 1)
                if boost > 0:
                    proj = replace(
                        proj,
                        projected_points=round(proj.projected_points + boost, 1),
                        projected_median_points=round(proj.projected_median_points + boost, 1),
                    )
            proj_by_period[period.period][seed_obj.seed] = proj

    # --- ROUND 1 (P19 — Quarterfinals): #4 vs #5 (QF1), #3 vs #6 (QF2); #1 & #2 BYE ---
    qf1 = _matchup_forecast(
        round_num=1,
        round_name="Quarterfinals",
        slot_label="QF1 (4v5)",
        period=p_r1,
        team_a=s4,
        team_b=s5,
        proj_a=proj_by_period[p_r1.period][4],
        proj_b=proj_by_period[p_r1.period][5],
        joint_likelihood=1.0,
    )
    qf2 = _matchup_forecast(
        round_num=1,
        round_name="Quarterfinals",
        slot_label="QF2 (3v6)",
        period=p_r1,
        team_a=s3,
        team_b=s6,
        proj_a=proj_by_period[p_r1.period][3],
        proj_b=proj_by_period[p_r1.period][6],
        joint_likelihood=1.0,
    )

    p_semis: dict[int, float] = {
        1: 1.0,
        2: 1.0,
        4: qf1.higher_win_prob,
        5: qf1.lower_win_prob,
        3: qf2.higher_win_prob,
        6: qf2.lower_win_prob,
    }

    # --- ROUND 2 (P20 — Semifinals): #1 vs Winner(4v5) (SF1), #2 vs Winner(3v6) (SF2) ---
    sf1_vs4 = _matchup_forecast(
        round_num=2,
        round_name="Semifinals",
        slot_label="SF1 (1v4)",
        period=p_r2,
        team_a=s1,
        team_b=s4,
        proj_a=proj_by_period[p_r2.period][1],
        proj_b=proj_by_period[p_r2.period][4],
        joint_likelihood=p_semis[4],
    )
    sf1_vs5 = _matchup_forecast(
        round_num=2,
        round_name="Semifinals",
        slot_label="SF1 (1v5)",
        period=p_r2,
        team_a=s1,
        team_b=s5,
        proj_a=proj_by_period[p_r2.period][1],
        proj_b=proj_by_period[p_r2.period][5],
        joint_likelihood=p_semis[5],
    )
    sf2_vs3 = _matchup_forecast(
        round_num=2,
        round_name="Semifinals",
        slot_label="SF2 (2v3)",
        period=p_r2,
        team_a=s2,
        team_b=s3,
        proj_a=proj_by_period[p_r2.period][2],
        proj_b=proj_by_period[p_r2.period][3],
        joint_likelihood=p_semis[3],
    )
    sf2_vs6 = _matchup_forecast(
        round_num=2,
        round_name="Semifinals",
        slot_label="SF2 (2v6)",
        period=p_r2,
        team_a=s2,
        team_b=s6,
        proj_a=proj_by_period[p_r2.period][2],
        proj_b=proj_by_period[p_r2.period][6],
        joint_likelihood=p_semis[6],
    )

    sf1_proj = sf1_vs4 if qf1.projected_winner.seed == 4 else sf1_vs5
    sf1_alt = sf1_vs5 if qf1.projected_winner.seed == 4 else sf1_vs4
    sf2_proj = sf2_vs3 if qf2.projected_winner.seed == 3 else sf2_vs6
    sf2_alt = sf2_vs6 if qf2.projected_winner.seed == 3 else sf2_vs3

    # Exact Finals probabilities (Top half: {1, 4, 5}, Bottom half: {2, 3, 6})
    p_finals: dict[int, float] = {
        1: p_semis[4] * sf1_vs4.higher_win_prob + p_semis[5] * sf1_vs5.higher_win_prob,
        4: p_semis[4] * sf1_vs4.lower_win_prob,
        5: p_semis[5] * sf1_vs5.lower_win_prob,
        2: p_semis[3] * sf2_vs3.higher_win_prob + p_semis[6] * sf2_vs6.higher_win_prob,
        3: p_semis[3] * sf2_vs3.lower_win_prob,
        6: p_semis[6] * sf2_vs6.lower_win_prob,
    }

    # --- ROUND 3 (P21 — Championship): Top-half finalist {1, 4, 5} vs Bottom-half finalist {2, 3, 6} ---
    p_champ: dict[int, float] = {i: 0.0 for i in range(1, 7)}
    all_finals: list[PlayoffMatchupForecast] = []
    finals_map: dict[tuple[int, int], PlayoffMatchupForecast] = {}

    for top_s in (1, 4, 5):
        for bot_s in (2, 3, 6):
            joint = p_finals[top_s] * p_finals[bot_s]
            fm = _matchup_forecast(
                round_num=3,
                round_name="Championship",
                slot_label=f"FINALS ({min(top_s, bot_s)}v{max(top_s, bot_s)})",
                period=p_r3,
                team_a=seed_by_num[top_s],
                team_b=seed_by_num[bot_s],
                proj_a=proj_by_period[p_r3.period][top_s],
                proj_b=proj_by_period[p_r3.period][bot_s],
                joint_likelihood=joint,
            )
            all_finals.append(fm)
            finals_map[(top_s, bot_s)] = fm
            # Exact championship probability contribution
            p_top_wins = fm.higher_win_prob if fm.higher_seed.seed == top_s else fm.lower_win_prob
            p_bot_wins = 1.0 - p_top_wins
            p_champ[top_s] += joint * p_top_wins
            p_champ[bot_s] += joint * p_bot_wins

    all_finals.sort(key=lambda m: m.joint_likelihood, reverse=True)
    finals_proj = finals_map[(sf1_proj.projected_winner.seed, sf2_proj.projected_winner.seed)]

    # Build TeamPlayoffOdds sorted by championship probability desc
    team_odds: list[TeamPlayoffOdds] = []
    for seed_obj in seeds:
        s_num = seed_obj.seed
        per_map = {p.period: proj_by_period[p.period][s_num] for p in ordered_po_periods}
        tot_pts = round(sum(tp.projected_points for tp in per_map.values()), 1)
        tot_gms = sum(tp.games_started for tp in per_map.values())
        team_odds.append(
            TeamPlayoffOdds(
                seed=seed_obj,
                make_semis_prob=round(p_semis[s_num], 4),
                make_finals_prob=round(p_finals[s_num], 4),
                win_champ_prob=round(p_champ[s_num], 4),
                period_projections=per_map,
                total_playoff_points=tot_pts,
                total_playoff_games=tot_gms,
                avg_round_points=round(tot_pts / 3.0, 1),
            )
        )
    team_odds.sort(key=lambda o: (-o.win_champ_prob, -o.make_finals_prob, o.seed.seed))

    odds_fav = team_odds[0]
    proj_champ_seed = finals_proj.projected_winner
    proj_champ_prob = round(p_champ[proj_champ_seed.seed], 4)

    # Identify user's team seed, odds, and specific possible matchup paths
    my_seed = next((s for s in seeds if s.is_my_team), None)
    my_odds = next((o for o in team_odds if o.seed.is_my_team), None)
    my_paths: list[PlayoffMatchupForecast] = []
    if my_seed is not None:
        ms = my_seed.seed
        if ms in (4, 5):
            my_paths.append(qf1)
            my_paths.append(sf1_vs4 if ms == 4 else sf1_vs5)
            for opp_s in (2, 3, 6):
                my_paths.append(finals_map[(ms, opp_s)])
        elif ms in (3, 6):
            my_paths.append(qf2)
            my_paths.append(sf2_vs3 if ms == 3 else sf2_vs6)
            for opp_s in (1, 4, 5):
                my_paths.append(finals_map[(opp_s, ms)])
        elif ms == 1:
            my_paths.extend([sf1_vs4, sf1_vs5])
            for opp_s in (2, 3, 6):
                my_paths.append(finals_map[(1, opp_s)])
        elif ms == 2:
            my_paths.extend([sf2_vs3, sf2_vs6])
            for opp_s in (1, 4, 5):
                my_paths.append(finals_map[(opp_s, 2)])

    return PlayoffSimulationResult(
        my_team_id=my_team_id,
        my_team_name=rosters[my_team_id].team_name,
        seed_source=effective_seed_source,
        fppg_source=fppg_source,
        modeled_streaming=model_streaming,
        playoff_periods=ordered_po_periods,
        seeds=seeds,
        projected_champion=proj_champ_seed,
        projected_champion_prob=proj_champ_prob,
        odds_favorite=odds_fav.seed,
        odds_favorite_prob=odds_fav.win_champ_prob,
        round1_matchups=[qf1, qf2],
        round2_projected=[sf1_proj, sf2_proj],
        round2_alternates=[sf1_alt, sf2_alt],
        finals_projected=finals_proj,
        finals_top_pairings=all_finals,
        team_odds=team_odds,
        my_team_seed=my_seed,
        my_team_odds=my_odds,
        my_matchup_paths=my_paths,
        playoff_injury_notes=injury_notes,
    )


def _format_matchup_line(m: PlayoffMatchupForecast, *, show_likelihood: bool = False) -> str:
    hi_mark = "*" if m.higher_seed.is_my_team else ""
    lo_mark = "*" if m.lower_seed.is_my_team else ""
    hi_lbl = f"#{m.higher_seed.seed} {m.higher_seed.team_name[:18]}{hi_mark}"
    lo_lbl = f"#{m.lower_seed.seed} {m.lower_seed.team_name[:18]}{lo_mark}"
    win_lbl = f"#{m.projected_winner.seed} {m.projected_winner.team_name[:18]}"
    lk_str = f" [occurs {m.joint_likelihood * 100:>4.1f}%]" if show_likelihood else ""
    return (
        f"  {m.slot_label:<13} {hi_lbl:<23} {m.higher_points:>6.1f} ({m.higher_games:>2}g)  vs  "
        f"{lo_lbl:<23} {m.lower_points:>6.1f} ({m.lower_games:>2}g)  | "
        f"Mgn {m.margin:>+6.1f} (Med {m.median_margin:>+6.1f}) | "
        f"Win: {win_lbl} ({m.projected_winner_prob * 100:>4.1f}%){lk_str}"
    )


def format_playoff_sim_report(result: PlayoffSimulationResult) -> str:
    """Format a readable 3-round playoff bracket forecast, title odds, and schedule table."""
    p1, p2, p3 = result.playoff_periods
    stream_note = " + modeled streaming" if result.modeled_streaming else ""
    lines = [
        f"Playoff Bracket Simulation (Periods {p1.period}-{p3.period}): {result.my_team_name}",
        f"Seeding: {result.seed_source} top 6 (Top-2 Byes) | Scoring: {result.fppg_source} FP/G + ESPN return dates{stream_note}",
        (
            f"Projected Champion (Bracket Path): #{result.projected_champion.seed} {result.projected_champion.team_name} "
            f"({result.projected_champion_prob * 100:.1f}% title odds)"
        ),
    ]
    if result.odds_favorite.team_id != result.projected_champion.team_id:
        lines.append(
            f"Title Odds Favorite (All Paths):   #{result.odds_favorite.seed} {result.odds_favorite.team_name} "
            f"({result.odds_favorite_prob * 100:.1f}% title odds)"
        )
    if result.my_team_seed is not None and result.my_team_odds is not None:
        bye_str = "Round 1 BYE" if result.my_team_seed.has_bye else "Plays Round 1"
        lines.append(
            f"Your Outlook ({result.my_team_name}): Seed #{result.my_team_seed.seed} ({bye_str}) | "
            f"Semis: {result.my_team_odds.make_semis_prob * 100:.1f}% | "
            f"Finals: {result.my_team_odds.make_finals_prob * 100:.1f}% | "
            f"Champ: {result.my_team_odds.win_champ_prob * 100:.1f}%"
        )
    else:
        lines.append(f"Your Outlook ({result.my_team_name}): Projected outside Top 6 playoff bracket.")

    # Section 1: Round-by-Round Bracket Forecast
    s1, s2 = result.seeds[0], result.seeds[1]
    lines.extend(
        [
            "",
            f"ROUND 1 — QUARTERFINALS (P{p1.period}: {p1.label}, {len(p1.game_dates)}d):",
            f"  BYE           #{s1.seed} {s1.team_name} ({s1.projected_record}) -> advances automatically to Semifinals",
            f"  BYE           #{s2.seed} {s2.team_name} ({s2.projected_record}) -> advances automatically to Semifinals",
        ]
    )
    for m in result.round1_matchups:
        lines.append(_format_matchup_line(m))

    lines.extend(
        [
            "",
            f"ROUND 2 — SEMIFINALS (P{p2.period}: {p2.label}, {len(p2.game_dates)}d):",
        ]
    )
    for m in result.round2_projected:
        lines.append(_format_matchup_line(m, show_likelihood=True))
    lines.append("  If Round 1 upset occurs:")
    for m in result.round2_alternates:
        lines.append(_format_matchup_line(m, show_likelihood=True))

    lines.extend(
        [
            "",
            f"ROUND 3 — CHAMPIONSHIP (P{p3.period}: {p3.label}, {len(p3.game_dates)}d):",
            _format_matchup_line(result.finals_projected, show_likelihood=True),
            "  Most likely Championship pairings:",
        ]
    )
    for m in result.finals_top_pairings[:5]:
        if m.joint_likelihood < 0.02:
            continue
        lines.append(_format_matchup_line(m, show_likelihood=True))

    # Section 2: Championship Odds Table
    lines.extend(
        [
            "",
            "CHAMPIONSHIP ODDS (EXACT 6-TEAM BRACKET PROBABILITIES):",
            f"{'Seed':<5} {'Team':<25} {'ProjRec':<9} {'Bye':<4} {'Semis%':>7} {'Finals%':>8} {'Champ%':>8} {'AvgPts/Rd':>10}",
            "-" * 83,
        ]
    )
    for o in result.team_odds:
        me = " *" if o.seed.is_my_team else ""
        bye = "YES" if o.seed.has_bye else "no"
        lines.append(
            f"#{o.seed.seed:<4} {(o.seed.team_name[:22] + me):<25} {o.seed.projected_record:<9} {bye:<4} "
            f"{o.make_semis_prob * 100:>6.1f}% {o.make_finals_prob * 100:>7.1f}% "
            f"{o.win_champ_prob * 100:>7.1f}% {o.avg_round_points:>10.1f}"
        )

    # Section 3: Playoff Schedule Strength (P19 / P20 / P21)
    lines.extend(
        [
            "",
            f"PLAYOFF SCHEDULE STRENGTH (P{p1.period} / P{p2.period} / P{p3.period} OPTIMAL ACTIVE STARTS & POINTS):",
            (
                f"{'Seed':<5} {'Team':<24} "
                f"{f'P{p1.period} ({p1.label})':>18} {f'P{p2.period} ({p2.label})':>18} "
                f"{f'P{p3.period} ({p3.label})':>18} {'Total Pts (Gms)':>16}"
            ),
            "-" * 104,
        ]
    )
    odds_by_seed = {o.seed.seed: o for o in result.team_odds}
    for s_num in range(1, 7):
        o = odds_by_seed[s_num]
        me = " *" if o.seed.is_my_team else ""
        tp1 = o.period_projections[p1.period]
        tp2 = o.period_projections[p2.period]
        tp3 = o.period_projections[p3.period]
        c1 = f"{tp1.projected_points:.0f} ({tp1.games_started}g)"
        c2 = f"{tp2.projected_points:.0f} ({tp2.games_started}g)"
        c3 = f"{tp3.projected_points:.0f} ({tp3.games_started}g)"
        ctot = f"{o.total_playoff_points:.0f} ({o.total_playoff_games}g)"
        lines.append(f"#{s_num:<4} {(o.seed.team_name[:21] + me):<24} {c1:>18} {c2:>18} {c3:>18} {ctot:>16}")

    # Section 4: Your Team's Specific Path Matchups
    if result.my_team_seed is not None and result.my_matchup_paths:
        lines.extend(
            [
                "",
                f"YOUR PATH TO THE CHAMPIONSHIP (#{result.my_team_seed.seed} {result.my_team_name}):",
            ]
        )
        for m in result.my_matchup_paths:
            if m.higher_seed.is_my_team:
                my_pts, opp_pts = m.higher_points, m.lower_points
                my_gms, opp_gms = m.higher_games, m.lower_games
                opp_seed = m.lower_seed
                my_mgn, my_med_mgn = m.margin, m.median_margin
                my_prob = m.higher_win_prob
            else:
                my_pts, opp_pts = m.lower_points, m.higher_points
                my_gms, opp_gms = m.lower_games, m.higher_games
                opp_seed = m.higher_seed
                my_mgn, my_med_mgn = -m.margin, -m.median_margin
                my_prob = m.lower_win_prob
            lines.append(
                f"  R{m.round_num} P{m.period} ({m.round_name:<13}) vs #{opp_seed.seed} {opp_seed.team_name[:20]:<20} | "
                f"You {my_pts:>6.1f} ({my_gms:>2}g) vs {opp_pts:>6.1f} ({opp_gms:>2}g) | "
                f"Mgn {my_mgn:>+6.1f} (Med {my_med_mgn:>+6.1f}) | Win% {my_prob * 100:>5.1f}%"
            )

    if result.playoff_injury_notes:
        lines.append("")
        lines.append("NOTABLE PLAYOFF-WINDOW INJURY / RETURN NOTES:")
        for note in result.playoff_injury_notes[:10]:
            lines.append(f"  - {note}")

    return "\n".join(lines)

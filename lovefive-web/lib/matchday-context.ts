import { normalizeName, scoreParts, type Player } from "./demo-data";
import { matchDay, type BalanceOption } from "./balance-model";
import type { MatchdayBalance } from "./matchday-balance";

export const MATCHDAY_CONTEXT_VERSION = "recorded-role-v1";
const PROFILE_SHRINKAGE_GAMES = 8;
// A display threshold, not a fitted significance test or a ranking feature.
export const MIN_PAIR_DISPLAY_GAMES = 5;

export type MatchdayContextMode = "statistical" | "profiles";
export type HistoricalRoleProfile = {
  playerId: number;
  name: string;
  games: number;
  goals: number;
  assists: number;
  goalShare: number | null;
  adjustedGoalShare: number | null;
  reliability: number;
  firstDate: string | null;
  lastDate: string | null;
};
export type PairDiagnostic = {
  playerIds: [number, number];
  games: number;
  meanActualMargin: number;
  meanExpectedMargin: number;
  meanResidual: number;
  medianResidual: number;
  withoutLargestResidualMean: number;
  firstDate: string;
  lastDate: string;
};
export type MatchdayContext = {
  version: string;
  asOfDate: string;
  profiles: HistoricalRoleProfile[];
  rankingEligible: boolean;
  knownPlayers: number;
  totalPlayers: number;
  reason: string;
  firstDate: string | null;
  lastDate: string | null;
  pairDiagnostics: PairDiagnostic[];
};
export type TeamContextDescription = {
  profiles: HistoricalRoleProfile[];
  knownPlayers: number;
  totalPlayers: number;
  /** Mean adjusted player role mix; not a pooled goal rate or a strength estimate. */
  goalShare: number | null;
  pairs: PairDiagnostic[];
};
export type OptionContextDescription = {
  shapeGap: number | null;
  teamA: TeamContextDescription;
  teamB: TeamContextDescription;
};

/** Historical context is separate from the strength model and its probabilities. */
export function buildMatchdayContext(model: MatchdayBalance, selected: Player[], date: string): MatchdayContext {
  matchDay(date);
  const history = new Map(model.history
    .filter(match => match.processed === 1 && match.date && match.date <= date)
    .map(match => [match.id, match]));
  const records = model.records.filter(record => history.has(record.matchId) && record.date <= date);
  const participants = new Map(records.map(record => [record.matchId, new Set([...record.teamA, ...record.teamB])]));
  const names = new Map<string, number>();
  for (const player of selected) names.set(normalizeName(player.name), player.id);
  const aliases = new Map<string, number | null>();
  for (const player of selected) {
    const alias = normalizeName(player.display_name);
    if (alias && !names.has(alias)) aliases.set(alias, aliases.has(alias) && aliases.get(alias) !== player.id ? null : player.id);
  }
  for (const [alias, id] of aliases) if (id !== null) names.set(alias, id);

  const profiles: HistoricalRoleProfile[] = [...selected].sort((a, b) => a.id - b.id).map(player => {
    const rows = new Map<number, { goals: number; assists: number; valid: boolean }>();
    for (const row of player.style_source?.stats || []) {
      const matchId = row.match_id;
      if (matchId === null || !history.has(matchId) || !participants.get(matchId)?.has(player.id)) continue;
      if (names.get(normalizeName(row.player_name)) !== player.id) continue;
      const valid = isCount(row.goals) && isCount(row.assists);
      const next = { goals: valid ? row.goals! : 0, assists: valid ? row.assists! : 0, valid };
      const previous = rows.get(matchId);
      // Identical copies count once. Conflicting or incomplete duplicates do not
      // provide reliable evidence about this player's contributions in that game.
      if (previous) {
        previous.valid = previous.valid && next.valid && previous.goals === next.goals && previous.assists === next.assists;
      } else {
        rows.set(matchId, next);
      }
    }
    const validRows = [...rows].filter(([, row]) => row.valid);
    const goals = validRows.reduce((sum, [, row]) => sum + row.goals, 0);
    const assists = validRows.reduce((sum, [, row]) => sum + row.assists, 0);
    const dates = validRows.map(([id]) => history.get(id)!.date!).sort();
    return {
      playerId: player.id,
      name: player.display_name?.trim() || player.name,
      games: validRows.length,
      goals,
      assists,
      goalShare: goals + assists > 0 ? goals / (goals + assists) : null,
      adjustedGoalShare: null,
      reliability: validRows.length / (validRows.length + PROFILE_SHRINKAGE_GAMES),
      firstDate: dates[0] || null,
      lastDate: dates.at(-1) || null
    };
  });
  const known = profiles.filter(profile => profile.goalShare !== null);
  const knownGames = known.reduce((sum, profile) => sum + profile.games, 0);
  const cohortShare = knownGames > 0
    ? known.reduce((sum, profile) => sum + profile.games * profile.goalShare!, 0) / knownGames
    : null;
  for (const profile of profiles) {
    if (profile.goalShare !== null && cohortShare !== null) {
      profile.adjustedGoalShare = cohortShare + profile.reliability * (profile.goalShare - cohortShare);
    }
  }
  const identifiable = new Set(selected.map(player => player.id)).size === selected.length
    && new Set(selected.map(player => normalizeName(player.name))).size === selected.length
    && selected.every(player => normalizeName(player.name) && model.state.playerIds.includes(player.id));
  const rankingEligible = selected.length === 10 && identifiable && known.length === selected.length;
  const reason = selected.length !== 10
    ? "Choose ten players to compare recorded profiles."
    : !identifiable
      ? "The selected players could not be matched uniquely to the recorded data."
      : known.length !== selected.length
        ? `${known.length} of ${selected.length} players have usable goal and assist records. Statistical ordering is kept until all ten are covered.`
        : "Recorded goal and assist mix can help order similar forecasts. These historical profiles do not measure movement or pressing.";
  const dates = profiles.flatMap(profile => [profile.firstDate, profile.lastDate]).filter((value): value is string => value !== null).sort();

  const selectedIds = new Set(selected.map(player => player.id));
  const pairRows = new Map<string, { ids: [number, number]; rows: Array<{ actual: number; expected: number; residual: number; date: string }> }>();
  const seenMatches = new Set<number>();
  for (const record of records) {
    const match = history.get(record.matchId)!;
    const goals = scoreParts(match.score);
    if (seenMatches.has(record.matchId) || !goals || !Number.isFinite(record.prediction.meanMargin)) continue;
    seenMatches.add(record.matchId);
    for (const [team, sign] of [[record.teamA, 1], [record.teamB, -1]] as const) {
      const ids = team.filter(id => selectedIds.has(id)).sort((a, b) => a - b);
      const actual = sign * (goals[0] - goals[1]);
      const expected = sign * record.prediction.meanMargin;
      for (let i = 0; i < ids.length; i += 1) {
        for (let j = i + 1; j < ids.length; j += 1) {
          const key = `${ids[i]}:${ids[j]}`;
          const entry = pairRows.get(key) || { ids: [ids[i], ids[j]] as [number, number], rows: [] };
          entry.rows.push({ actual, expected, residual: actual - expected, date: record.date });
          pairRows.set(key, entry);
        }
      }
    }
  }
  const pairDiagnostics: PairDiagnostic[] = [];
  for (const { ids, rows } of pairRows.values()) {
    if (rows.length < MIN_PAIR_DISPLAY_GAMES) continue;
    const residuals = rows.map(row => row.residual).sort((a, b) => a - b);
    const meanResidual = average(residuals);
    if (meanResidual <= 0) continue;
    const pairDates = rows.map(row => row.date).sort();
    const middle = Math.floor(residuals.length / 2);
    pairDiagnostics.push({
      playerIds: ids,
      games: rows.length,
      meanActualMargin: average(rows.map(row => row.actual)),
      meanExpectedMargin: average(rows.map(row => row.expected)),
      meanResidual,
      medianResidual: residuals.length % 2 ? residuals[middle] : (residuals[middle - 1] + residuals[middle]) / 2,
      withoutLargestResidualMean: average(residuals.slice(0, -1)),
      firstDate: pairDates[0],
      lastDate: pairDates.at(-1)!
    });
  }
  pairDiagnostics.sort((a, b) => b.meanResidual - a.meanResidual || b.games - a.games || a.playerIds[0] - b.playerIds[0] || a.playerIds[1] - b.playerIds[1]);
  return {
    version: MATCHDAY_CONTEXT_VERSION,
    asOfDate: date,
    profiles,
    rankingEligible,
    knownPlayers: known.length,
    totalPlayers: selected.length,
    reason,
    firstDate: dates[0] || null,
    lastDate: dates.at(-1) || null,
    pairDiagnostics
  };
}

/** Reorder near ties only. Existing options, predictions and locks are preserved. */
export function rankContextOptions(options: BalanceOption[], context: MatchdayContext, mode: MatchdayContextMode): BalanceOption[] {
  if (mode !== "profiles" || !context.rankingEligible || options.length < 2) return options;
  const selectedIds = new Set(context.profiles.map(profile => profile.playerId));
  const rows = options.map((option, index) => ({ option, index, gap: describeOptionContext(option, context).shapeGap }));
  if (rows.some(({ option, gap }) => gap === null || !Number.isFinite(gap) || !Number.isFinite(option.prediction.close)
    || option.teamA.length !== 5 || option.teamB.length !== 5
    || new Set([...option.teamA, ...option.teamB].map(player => player.id)).size !== selectedIds.size
    || [...option.teamA, ...option.teamB].some(player => !selectedIds.has(player.id)))) return options;
  const best = Math.max(...options.map(option => option.prediction.close));
  // Use precisely the same fixed bands as selectBalanceTeams, with positions
  // still taking priority. Preserve the original order after the profile check.
  return rows.sort((a, b) => Math.floor((best - a.option.prediction.close) / 0.01) - Math.floor((best - b.option.prediction.close) / 0.01)
    || a.option.roleGap - b.option.roleGap || a.gap! - b.gap! || a.index - b.index).map(row => row.option);
}

/** Read the displayed sides, so colour draws cannot attach context to the wrong team. */
export function describeOptionContext(option: BalanceOption, context: MatchdayContext): OptionContextDescription {
  const profilesById = new Map(context.profiles.map(profile => [profile.playerId, profile]));
  function describeTeam(players: Player[]): TeamContextDescription {
    const ids = new Set(players.map(player => player.id));
    const profiles = players.map(player => profilesById.get(player.id)).filter((profile): profile is HistoricalRoleProfile => Boolean(profile));
    const known = profiles.filter(profile => profile.adjustedGoalShare !== null);
    return {
      profiles,
      knownPlayers: known.length,
      totalPlayers: players.length,
      goalShare: known.length === players.length && players.length > 0
        ? average(known.map(profile => profile.adjustedGoalShare!).sort((a, b) => a - b)) : null,
      pairs: context.pairDiagnostics.filter(pair => pair.playerIds.every(id => ids.has(id)))
    };
  }
  const teamA = describeTeam(option.teamA), teamB = describeTeam(option.teamB);
  return {
    shapeGap: teamA.goalShare !== null && teamB.goalShare !== null ? Math.abs(teamA.goalShare - teamB.goalShare) : null,
    teamA,
    teamB
  };
}

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function average(values: number[]) {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
}

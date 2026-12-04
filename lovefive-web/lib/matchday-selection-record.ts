import type { Player } from "./demo-data";
import { BALANCE_CONFIG, BALANCE_VERSION, matchDay, predictBalance, type BalanceOption } from "./balance-model";
import { buildMatchdayBalance, type MatchdayBalance } from "./matchday-balance";
import { describeOptionContext, rankContextOptions, type MatchdayContext, type MatchdayContextMode } from "./matchday-context";
import type { BalancePreviewWorkspace } from "./balance-preview";
import { matchCompetition, type Competition } from "./competition";

export type MatchdaySelectionInput = {
  players: Player[];
  selected: Player[];
  date: string;
  competition: Competition;
  model: MatchdayBalance;
  context: MatchdayContext;
  policy: MatchdayContextMode;
  baselineOptions: BalanceOption[];
  rankedOptions: BalanceOption[];
  chosen: BalanceOption;
  locksA: number[];
  locksB: number[];
};

const sortedIds = (ids: number[]) => [...ids].sort((a, b) => a - b);
const splitKey = (a: number[], b: number[]) => [sortedIds(a).join(","), sortedIds(b).join(",")].sort().join("|");
const compactOption = (option: BalanceOption) => ({
  key: option.key,
  teamA: option.teamA.map(player => player.id),
  teamB: option.teamB.map(player => player.id),
  prediction: { ...option.prediction },
  roleGap: option.roleGap,
  repeatCost: option.repeatCost
});
const playerIdentities = (players: Player[]) => [...players].sort((a, b) => a.id - b.id).map(player => ({
  id: player.id, name: player.name, displayName: player.display_name || "",
  position: String(player.position || "").toLowerCase(), active: player.is_active ?? 1
}));
const historyIdentity = (model: MatchdayBalance) => [...model.history].sort((a, b) => a.id - b.id).map(match => ({
  id: match.id, date: match.date, teamA: match.team_a, teamB: match.team_b, score: match.score,
  competition: matchCompetition(match)
}));

/** A new date, policy, colour draw or source model needs its own save status. */
export function selectionRecordKey(input: MatchdaySelectionInput) {
  return JSON.stringify({ date: input.date, competition: input.competition, policy: input.policy,
    chosen: compactOption(input.chosen), locksA: sortedIds(input.locksA), locksB: sortedIds(input.locksB),
    state: input.model.state, context: input.context, history: historyIdentity(input.model), players: playerIdentities(input.players),
    order: input.rankedOptions.map(option => option.key) });
}

/** The RPC token covers rating data; compare it with the exact forecast on screen. */
export function assertSelectionWorkspaceFresh(input: MatchdaySelectionInput, workspace: BalancePreviewWorkspace) {
  if (!workspace.token) throw new Error("Forecast recording is not enabled for this league yet.");
  const fresh = buildMatchdayBalance(workspace.players, workspace.matches, input.date);
  if (JSON.stringify(fresh.state) !== JSON.stringify(input.model.state)
    || JSON.stringify(historyIdentity(fresh)) !== JSON.stringify(historyIdentity(input.model))
    || JSON.stringify(playerIdentities(workspace.players)) !== JSON.stringify(playerIdentities(input.players))) {
    throw new Error("League results or player details have changed. Refresh the page and check the teams before recording.");
  }
}

/** Reject retrospective or inconsistent selections before making a database call. */
export function assertPreMatchSelection(input: MatchdaySelectionInput, today: string) {
  matchDay(input.date);
  matchDay(today);
  if (input.date < today) throw new Error("Choose today or a future fixture date to record a pre-match forecast.");
  if (input.context.asOfDate !== input.date) throw new Error("Refresh the player profiles for this fixture date.");
  const { chosen } = input;
  const a = chosen.teamA.map(player => player.id), b = chosen.teamB.map(player => player.id);
  const selected = input.selected.map(player => player.id);
  if (a.length !== 5 || b.length !== 5 || new Set([...a, ...b]).size !== 10
    || selected.length !== 10 || new Set(selected).size !== 10
    || JSON.stringify(sortedIds([...a, ...b])) !== JSON.stringify(sortedIds(selected))
    || chosen.key !== splitKey(a, b)
    || !input.baselineOptions.some(option => option.key === chosen.key)
    || !input.rankedOptions.some(option => option.key === chosen.key)
    || input.locksA.some(id => !a.includes(id)) || input.locksB.some(id => !b.includes(id))) {
    throw new Error("Choose a valid team option that respects the current player selection and locks.");
  }
  const prediction = predictBalance(input.model.state, a, b);
  // A mirrored colour draw may differ at floating-point rounding precision only.
  if (Object.entries(prediction).some(([key, value]) => {
    const displayed = chosen.prediction[key as keyof typeof prediction];
    return !Number.isFinite(displayed) || Math.abs(displayed - value) > 1e-12;
  })) throw new Error("The displayed forecast no longer matches these teams. Refresh before recording.");
  const completed = new Map(input.model.history.map(match => [match.id, match]));
  const alreadyPlayed = input.model.records.some(record => record.date === input.date
    && splitKey(record.teamA, record.teamB) === chosen.key
    && matchCompetition(completed.get(record.matchId)!) === input.competition);
  if (alreadyPlayed) throw new Error("A result for these teams is already recorded on this date. Choose an unplayed fixture to record a pre-match forecast.");
}

/** Store the displayed teams and both policies, without repeating full player data 126 times. */
export function createMatchdaySelectionSnapshot(input: MatchdaySelectionInput, today: string) {
  assertPreMatchSelection(input, today);
  const profileOptions = rankContextOptions(input.baselineOptions, input.context, "profiles");
  const ranks = (options: BalanceOption[]) => new Map(options.map((option, index) => [option.key, index + 1]));
  const statisticalRank = ranks(input.baselineOptions), profileRank = ranks(profileOptions), activeRank = ranks(input.rankedOptions);
  const describe = (option: BalanceOption) => ({ ...compactOption(option),
    statisticalRank: statisticalRank.get(option.key), profileRank: profileRank.get(option.key), activeRank: activeRank.get(option.key),
    roleMixGap: describeOptionContext(option, input.context).shapeGap });
  return {
    version: BALANCE_VERSION,
    schemaVersion: "matchday-selection-v1",
    source: "balanced-matchday",
    config: { ...BALANCE_CONFIG },
    matchDate: input.date,
    competition: input.competition,
    policy: { requested: input.policy, applied: input.policy === "profiles" && input.context.rankingEligible ? "profiles" : "statistical",
      profileVersion: input.context.version },
    colours: { teamA: "blue", teamB: "red" },
    selected: input.selected.map(player => ({ id: player.id, name: player.name, displayName: player.display_name || null,
      position: player.position || null })),
    locksA: [...input.locksA], locksB: [...input.locksB],
    chosen: describe(input.chosen),
    // Candidate teamA/teamB refer to the IDs stored in each candidate, not display colours.
    candidates: input.baselineOptions.map(describe),
    recommendations: { statistical: input.baselineOptions[0]?.key, profiles: profileOptions[0]?.key, active: input.rankedOptions[0]?.key },
    state: structuredClone(input.model.state),
    trainingMatches: input.model.history.map(match => ({ id: match.id, date: match.date })).sort((a, b) => a.id - b.id),
    // Preserve exactly the dated profile evidence used on screen. The rating RPC
    // token does not cover match_stats; this is not a claim of an atomic stats read.
    context: structuredClone(input.context),
    contextSource: "displayed dated match statistics; pairing history from pre-result forecasts"
  };
}

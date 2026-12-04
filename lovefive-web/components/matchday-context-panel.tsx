import { displayName, formatUkDate } from "@/lib/demo-data";
import type { BalanceOption } from "@/lib/balance-model";
import { describeOptionContext, type MatchdayContext, type MatchdayContextMode } from "@/lib/matchday-context";

const percent = (value: number) => `${Math.round(value * 100)}%`;
const signed = (value: number) => `${value > 0 ? "+" : ""}${value.toFixed(1)}`;

export function MatchdayContextPanel({ option, context, policy, statisticalRank, selectedRank }: {
  option: BalanceOption;
  context: MatchdayContext;
  policy: MatchdayContextMode;
  statisticalRank: number;
  selectedRank: number;
}) {
  // Describe the displayed sides, after colour shuffling, rather than the original split.
  const description = describeOptionContext(option, context);
  const names = new Map([...option.teamA, ...option.teamB].map(player => [player.id, displayName(player)]));
  const teams = [
    { label: "Blue team", side: "a", ...description.teamA },
    { label: "Red team", side: "b", ...description.teamB }
  ];
  const hasPairHistory = teams.some(team => team.pairs.length > 0);

  return <details className="panel">
    <summary>Compare player profiles · trial</summary>
    <p>{policy === "profiles" && context.rankingEligible
      ? "Profile order is active. Within the same close-game band and position balance, a more even scoring/creation mix takes priority over recent team variety."
      : policy === "profiles"
        ? `Statistical order is kept. ${context.reason}`
        : "Statistical order is active. Choose ‘Use profiles for close choices’ to try the historical scoring/creation mix when both teams are similarly balanced."}</p>
    {policy === "profiles" && context.rankingEligible && statisticalRank > 0 ? <p className="muted">Your selected teams are choice {selectedRank} in profile order and choice {statisticalRank} in statistical order. The result forecast for this split is unchanged.</p> : null}

    <p className="muted"><strong>{context.knownPlayers} of {context.totalPlayers} players</strong> have recorded goal or assist contributions available.
      {context.firstDate && context.lastDate ? <> These records run from {formatUkDate(context.firstDate)} to {formatUkDate(context.lastDate)}.</> : null}
      {" "}Only records on or before {formatUkDate(context.asOfDate)} are used. Unrecorded games are not treated as zero contributions.</p>
    <p className="muted">These historical records describe goals and assists. They do not measure pressing, movement or ground covered, and may not reflect how someone plays now. Profiles with fewer recorded games are moved closer to this group&apos;s overall mix.</p>

    <div className="lineups">{teams.map(team => <div className={`team-panel ${team.side}`} key={team.side}>
      <h3>{team.label}</h3>
      <p className="stat-label">Historical scoring/creation mix</p>
      <p><strong>{team.goalShare === null ? "Incomplete record" : `${percent(team.goalShare)} scoring · ${percent(1 - team.goalShare)} creating`}</strong></p>
      <p className="muted">{team.knownPlayers} of {team.totalPlayers} players with recorded contributions.</p>
    </div>)}</div>
    <p className="muted">The mix averages each player&apos;s profile after allowing for their sample size. It describes goals relative to assists, rather than the amount of attacking ability in a team. All ten players need recorded contributions before profiles can change the order.</p>

    <details>
      <summary>Recorded player data</summary>
      <div className="balance-table-scroll"><table>
        <caption>Historical goals and assists for the selected players</caption>
        <thead><tr><th scope="col">Player</th><th scope="col">Recorded games</th><th scope="col">Goals</th><th scope="col">Assists</th><th scope="col">Latest record</th></tr></thead>
        <tbody>{context.profiles.map(profile => <tr key={profile.playerId}>
          <th scope="row">{names.get(profile.playerId) || profile.name}</th>
          <td>{profile.games}</td>
          <td>{profile.games ? profile.goals : "—"}</td>
          <td>{profile.games ? profile.assists : "—"}</td>
          <td>{profile.lastDate ? formatUkDate(profile.lastDate) : "No recorded data"}</td>
        </tr>)}</tbody>
      </table></div>
    </details>

    <details>
      <summary>Historical team results</summary>
      <p className="muted">These observations compare past team margins with the model&apos;s expectation before each game. Other teammates, opponents and conditions also affect the result. They do not establish a partnership effect and do not change the ranking or forecast.</p>
      {hasPairHistory ? <>
        <p className="muted">Showing up to two pairs per side with at least five games together and an average margin above expectation.</p>
        {teams.map(team => team.pairs.length ? <div key={team.side}>
          <h3>{team.label}</h3>
          <div className="balance-table-scroll"><table>
            <caption>Past team results for pairs on the {team.label.toLowerCase()}</caption>
            <thead><tr><th scope="col">Players</th><th scope="col">Games together</th><th scope="col">Average margin vs forecast</th><th scope="col">Without biggest overperformance</th><th scope="col">Latest game</th></tr></thead>
            <tbody>{team.pairs.slice(0, 2).map(pair => <tr key={pair.playerIds.join(":")}>
              <th scope="row">{pair.playerIds.map(id => names.get(id) || `Player ${id}`).join(" + ")}</th>
              <td>{pair.games}</td>
              <td>{signed(pair.meanResidual)} goals</td>
              <td>{signed(pair.withoutLargestResidualMean)} goals</td>
              <td>{formatUkDate(pair.lastDate)}</td>
            </tr>)}</tbody>
          </table></div>
        </div> : null)}
        <p className="muted">The last average leaves out the game with the largest margin above the forecast. A large change is a reminder that a few results can drive the average.</p>
      </> : <p className="muted">No pair in these teams meets the display threshold. This does not mean their players have no effect on one another.</p>}
    </details>
  </details>;
}

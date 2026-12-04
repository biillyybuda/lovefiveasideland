# Historical profile trial for matchday selection

## Decision

Keep `margin-v1` as the default forecast and keep its statistical recommendation order as the default. Add an explicit **Use profiles for close choices (trial)** option, visible evidence about the selected players, and pre-match recording in the default Matchday screen.

This is a first phase for evaluating a richer selector. It is not a restoration of the old composite strength model or a validated pressing model. It does not modify public MMR, awards, saved results, the latent strength estimates or the existing probability formulas. Deployment requires the usual review and merge of this branch; no database migration is added.

## What changes for an organiser

1. Select the ten players, date, competition and any side locks as usual.
2. Leave **Statistical balance** selected, or explicitly try the historical profiles.
3. Compare the recommendations. Changing the policy keeps the current chosen split and colours; select a different recommendation to change teams.
4. Open **Compare player profiles** to see the recording dates, games, goals, assists and historical scoring/creation mix. The latest source date and coverage also appear next to the trial selector.
5. League admins can open **Record this forecast** and save the displayed teams before kick-off.
6. When saving the result, enter the teams actually played and the correct competition. If teams changed, the recorded proposal is not an outcome observation for those original teams.

The trial is off on each new Matchday session. Returning to Statistical balance immediately restores its recommendation order. Missing profiles retain statistical ordering automatically.

## Selection rule

Use raw `style_source.stats` rather than composite style scores. A qualifying row must identify the selected player, refer to a completed match in the date-bounded model history, and belong to a player who appeared in that match. Both goals and assists must be finite, nonnegative integers. Identical duplicates count once; conflicting or incomplete duplicates are excluded. Highlights are not counted again as independent observations.

A player's historical role share is `goals / (goals + assists)`. A missing sample or zero total contributions leaves that share unknown. A recorded zero in one statistic remains a real zero.

Shrink each known share towards the selected group's game-weighted mean using `games / (games + 8)`. The eight-game constant is a conservative heuristic inherited from the profile code, not a fitted confidence interval. Compare the absolute difference between the two teams' mean adjusted shares.

All ten selected players must have identifiable, known shares before the trial can reorder anything. The sort order is:

1. The existing fixed one-percentage-point bands of close-game probability.
2. The existing known-position balance.
3. The historical scoring/creation mix gap.
4. The original statistical ranking index.

The close-game bands are anchored to the best available forecast, exactly as in the existing selector. No option crosses a band, no lock changes, and each option retains its original prediction object. This is a role-mix preference among similar forecasts, not an adjustment to team strength.

## Pair observations

For each historical match, use the model prediction recorded before the result update. For a pair who played together, orient the actual and predicted goal differences to their side, then calculate actual minus predicted margin.

Show up to two pairs per displayed side with at least five shared games and a positive mean residual. The five-game threshold controls display; it is not a significance test. The UI also shows the mean with the largest positive residual removed. The stored context includes the median, actual mean, expected mean and date range.

These observations use completed league and cup history available by the selected date. They are affected by other teammates, opponents and conditions. They never change ranking, strength or probabilities and must not be interpreted as a fitted partnership effect.

## Forecast records

The default Matchday screen now uses the existing admin-only `save_team_selection` RPC. New records keep `version: margin-v1` for compatibility and add `schemaVersion: matchday-selection-v1`.

Each snapshot contains:

- The actual displayed Blue and Red player IDs and their colour-oriented forecast.
- The requested policy and the policy actually applied, including fallback.
- Every candidate's compact player IDs, forecast, statistical rank, profile rank and active rank.
- The top recommendation under both policies and the selected split's ranks.
- The model version, frozen settings, state and training match IDs/dates.
- The exact displayed historical context, recording coverage and profile version.
- The competition, date and locks.

Before saving, load the fresh admin rating workspace and compare its dated model, history and player identities with the screen's inputs. Reject stale source data, invalid teams, mismatched forecasts, past dates and a completed fixture with the same teams/date/competition. The existing RPC checks permissions and rejects a rating token changed during the save.

The rating token does not cover `match_stats`. The snapshot preserves the historical context actually used on screen; it does not claim an atomic read of the latest raw statistics. A later statistics edit cannot rewrite that stored evidence. Candidate rows contain IDs rather than repeated full player objects or raw event data.

A same-day replay with exactly the same teams and competition is conservatively blocked by the pre-match logger. Supporting that situation requires a distinct fixture identifier. Other future fixtures are unaffected.

The current schema has a match date rather than a scheduled kick-off timestamp. The organiser must therefore record before kick-off; the date/result guards alone cannot prove that timing. The server-created snapshot timestamp is retained, but retrospective entries made before result entry must not be treated as validated pre-match observations.

## Evaluation before promoting the trial

Use future logged forecasts and the final played lineups. A snapshot of an unplayed alternative is useful for comparing recommendations, but cannot establish the result that alternative would have produced.

For forecasting, use chronological, pre-result predictions and monitor goal-margin error, win/draw/loss calibration and whether the game finished within two goals. For selecting teams, record which policy was used and review actual margins, close-game frequency, lineup changes, attendance mix and match-review feedback. Do not count repeated snapshots of one fixture as independent games; use the last eligible pre-kick-off snapshot matching the played teams.

After an initial run of roughly 10–20 newly recorded games, review data quality and practical usefulness. That is an operational review point, not a statistical claim that the trial is proven. Selection effects and changing player pools make a simple before/after win-margin comparison weak evidence. A larger prospective comparison or agreed policy rotation would be needed before claiming one selector consistently makes better games.

Do not select weights based on one recent defeat. Keep statistical ordering as the default until there is sufficient future evidence to justify changing it. The saved policy and profile versions allow a later change to be assessed separately.

## What this does not measure yet

- Goal/assist mix does not measure pressing, off-ball movement, stamina or space denied.
- Old records may not reflect current play. The available source dates and each player's sample are shown; no fitted age decay is claimed.
- Recorded games do not capture minutes played or goalkeeper/outfield time.
- Games-only shrinkage can give too much weight to a role ratio based on very few goal contributions. Totals are visible so the evidence can be assessed.
- Two players with the same goal/assist ratio can have very different attacking output.

The next data improvement for the pressure/space problem is consistent observation, not a new guessed numeric bonus. Use match-review notes to record who controlled space and whether the game felt balanced. If video or comparable watch sessions become available, define repeatable coverage/pressure measures and validate them before they affect selection. Distance alone is not effective pressing. Continue recording goals and assists through the existing data process when practical, without filling unrecorded games with zeroes.

## Verification

The new context and forecast-record tests cover date leakage, participants, incomplete and duplicate statistics, missing-data fallback, public-MMR independence, role/band priority, unchanged probabilities, colour symmetry, pairing residuals, stale rating data, invalid or retrospective snapshots and snapshot immutability.

Full project test suite: 126 passing. Production build and TypeScript check passed. An independent code/statistical review found one save-status identity issue, which was corrected and covered by a regression assertion.

The dependency lockfile also restores omitted optional Sharp platform packages required by a clean npm install. No previously locked dependency version changes.

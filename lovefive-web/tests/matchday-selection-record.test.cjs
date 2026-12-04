require('./register-typescript.cjs');
const test = require('node:test');
const assert = require('node:assert/strict');
const { awardFixture } = require('./award-fixture.cjs');
const { buildMatchdayBalance, matchdayOptions, drawMatchdayOptions } = require('../lib/matchday-balance.ts');
const { buildMatchdayContext, rankContextOptions } = require('../lib/matchday-context.ts');
const { assertPreMatchSelection, assertSelectionWorkspaceFresh, createMatchdaySelectionSnapshot, selectionRecordKey } = require('../lib/matchday-selection-record.ts');

function setup(date = '2027-01-01') {
  const data = awardFixture();
  const model = buildMatchdayBalance(data.players, data.matches, date);
  const players = data.players.map(player => ({ ...player, style_source: { highlights: [], stats: model.records
    .filter(record => [...record.teamA, ...record.teamB].includes(player.id))
    .map(record => ({ match_id: record.matchId, player_name: player.name, goals: player.id % 4, assists: player.id % 3 + 1 })) } }));
  const selected = players.filter(player => player.is_active === 1).slice(0, 10);
  const baselineOptions = matchdayOptions(model, selected, [], []);
  const context = buildMatchdayContext(model, selected, date);
  const rankedOptions = rankContextOptions(baselineOptions, context, 'profiles');
  const input = { players, selected, date, competition: 'league', model, context, policy: 'profiles', baselineOptions,
    rankedOptions, chosen: drawMatchdayOptions(rankedOptions, [], [], 42)[0], locksA: [], locksB: [] };
  return { data, input, workspace: { players: data.players, matches: data.matches, token: 'fixture' } };
}

test('a snapshot stores the displayed colours and probabilities, both recommendation ranks and compact source evidence', () => {
  const { input } = setup();
  const original = structuredClone(input);
  const snapshot = createMatchdaySelectionSnapshot(input, input.date);
  assert.equal(snapshot.version, 'margin-v1');
  assert.equal(snapshot.policy.applied, 'profiles');
  assert.deepEqual(snapshot.colours, { teamA: 'blue', teamB: 'red' });
  assert.deepEqual(snapshot.chosen.teamA, input.chosen.teamA.map(player => player.id));
  assert.deepEqual(snapshot.chosen.teamB, input.chosen.teamB.map(player => player.id));
  assert.deepEqual(snapshot.chosen.prediction, input.chosen.prediction);
  assert.equal(snapshot.chosen.activeRank, 1);
  assert.equal(snapshot.chosen.statisticalRank, input.baselineOptions.findIndex(option => option.key === input.chosen.key) + 1);
  assert.equal(snapshot.candidates.length, 126);
  assert.ok(snapshot.candidates.every(option => typeof option.teamA[0] === 'number' && option.statisticalRank && option.profileRank));
  assert.equal(JSON.stringify(snapshot).includes('style_source'), false);
  assert.equal(JSON.stringify(snapshot).includes('"mmr"'), false);
  assert.deepEqual(snapshot.context, input.context);
  assert.deepEqual(input, original);
  snapshot.state.mu[0] += 10;
  snapshot.context.profiles[0].goals += 10;
  snapshot.chosen.prediction.close = 0;
  assert.deepEqual(input, original);
});

test('recording requires the displayed result history and player identities to match the fresh workspace', () => {
  const { input, workspace } = setup();
  assert.doesNotThrow(() => assertSelectionWorkspaceFresh(input, workspace));
  // Public ratings, fitness and unrelated review text do not affect this selector.
  const irrelevant = structuredClone(workspace);
  irrelevant.players.forEach(player => { player.mmr += 900; player.fitness = 'High'; });
  irrelevant.matches[0].review_note = 'Admin note';
  assert.doesNotThrow(() => assertSelectionWorkspaceFresh(input, irrelevant));
  const changedScore = structuredClone(workspace);
  changedScore.matches[0].score = '17-0';
  assert.throws(() => assertSelectionWorkspaceFresh(input, changedScore), /changed.*Refresh/);
  const changedPosition = structuredClone(workspace);
  changedPosition.players[0].position = 'defender';
  assert.throws(() => assertSelectionWorkspaceFresh(input, changedPosition), /changed.*Refresh/);
  const renamed = structuredClone(workspace);
  renamed.players[0].display_name = 'New display name';
  assert.throws(() => assertSelectionWorkspaceFresh(input, renamed), /changed.*Refresh/);
  assert.throws(() => assertSelectionWorkspaceFresh(input, { ...workspace, token: null }), /not enabled/);
});

test('recording rejects a past date, wrong forecast, invalid locks and already completed teams', () => {
  const { input } = setup();
  assert.throws(() => assertPreMatchSelection(input, '2027-01-02'), /today or a future/);
  const wrongPrediction = structuredClone(input);
  wrongPrediction.chosen.prediction.win = 0.999;
  assert.throws(() => assertPreMatchSelection(wrongPrediction, input.date), /forecast no longer matches/);
  const wrongLocks = { ...input, locksA: [input.chosen.teamB[0].id] };
  assert.throws(() => assertPreMatchSelection(wrongLocks, input.date), /locks/);
  const played = setup('2025-01-07');
  const record = played.input.model.records[0];
  played.input.selected = played.input.players.filter(player => [...record.teamA, ...record.teamB].includes(player.id));
  played.input.baselineOptions = matchdayOptions(played.input.model, played.input.selected, record.teamA, record.teamB);
  played.input.rankedOptions = played.input.baselineOptions;
  played.input.chosen = played.input.baselineOptions[0];
  played.input.context = buildMatchdayContext(played.input.model, played.input.selected, played.input.date);
  assert.throws(() => assertPreMatchSelection(played.input, played.input.date), /result for these teams is already recorded/);
});

test('incomplete profiles record the requested trial and the actual statistical fallback separately', () => {
  const { input } = setup();
  input.selected = input.selected.map(player => ({ ...player, style_source: undefined }));
  input.context = buildMatchdayContext(input.model, input.selected, input.date);
  input.rankedOptions = rankContextOptions(input.baselineOptions, input.context, 'profiles');
  input.chosen = drawMatchdayOptions(input.rankedOptions, [], [], 42)[0];
  const snapshot = createMatchdaySelectionSnapshot(input, input.date);
  assert.equal(snapshot.policy.requested, 'profiles');
  assert.equal(snapshot.policy.applied, 'statistical');
  assert.equal(snapshot.recommendations.statistical, snapshot.recommendations.profiles);
});

test('save status distinguishes dates, policies, colour draws and source evidence', () => {
  const { input } = setup();
  const key = selectionRecordKey(input);
  assert.equal(selectionRecordKey(structuredClone(input)), key);
  assert.notEqual(selectionRecordKey({ ...input, date: '2027-01-02' }), key);
  assert.notEqual(selectionRecordKey({ ...input, policy: 'statistical' }), key);
  assert.notEqual(selectionRecordKey({ ...input, chosen: { ...input.chosen, teamA: input.chosen.teamB, teamB: input.chosen.teamA } }), key);
  const changedEvidence = structuredClone(input);
  changedEvidence.context.profiles[0].goals += 1;
  assert.notEqual(selectionRecordKey(changedEvidence), key);
  const reimportedHistory = structuredClone(input);
  reimportedHistory.model.history[0].id += 1000;
  assert.notEqual(selectionRecordKey(reimportedHistory), key);
});

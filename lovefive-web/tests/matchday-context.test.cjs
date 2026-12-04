require('./register-typescript.cjs');
const test = require('node:test');
const assert = require('node:assert/strict');
const { buildMatchdayBalance, drawMatchdayOptions, matchdayOptions } = require('../lib/matchday-balance.ts');
const { predictBalance } = require('../lib/balance-model.ts');
const { buildMatchdayContext, rankContextOptions, describeOptionContext } = require('../lib/matchday-context.ts');

function fixture() {
  const players = Array.from({ length: 11 }, (_, index) => ({
    id: index + 1, name: `Player ${index + 1}`, display_name: null, mmr: 800 + index * 40,
    fitness: 'Medium', is_active: 1, matches_played: 0, wins: 0, draws: 0, losses: 0,
    win_streak: 0, lose_streak: 0, style_source: { stats: [], highlights: [] }
  }));
  const a = players.slice(0, 5).map(player => player.name).join(',');
  const b = players.slice(5, 10).map(player => player.name).join(',');
  const matches = Array.from({ length: 6 }, (_, index) => ({
    id: index + 1, date: `2025-01-${String(index + 1).padStart(2, '0')}`, processed: 1,
    team_a: index % 2 ? b : a, team_b: index % 2 ? a : b,
    score: index % 2 ? '7-10' : '10-7'
  }));
  for (const player of players.slice(0, 10)) {
    const goals = player.id === 5 || player.id === 10 ? 2 : player.id < 5 ? 4 : 0;
    player.style_source.stats = matches.map(match => ({
      match_id: match.id, player_name: player.name, goals, assists: 4 - goals
    }));
  }
  const selected = players.slice(0, 10);
  const date = '2026-01-01';
  const model = buildMatchdayBalance(players, matches, date);
  return { players, selected, matches, model, date };
}

function option(data, ids, close, roleGap = 0) {
  const teamA = data.selected.filter(player => ids.includes(player.id));
  const teamB = data.selected.filter(player => !ids.includes(player.id));
  const key = [teamA, teamB].map(team => team.map(player => player.id).sort((a, b) => a - b).join(',')).sort().join('|');
  return { teamA, teamB, key, roleGap, repeatCost: 0,
    prediction: { ...predictBalance(data.model.state, teamA.map(p => p.id), teamB.map(p => p.id)), close } };
}

test('context uses dated raw records, not future games, pending results, highlights or precomputed profiles', () => {
  const data = fixture();
  const expected = buildMatchdayContext(data.model, data.selected, data.date);
  const changed = structuredClone(data.players);
  const future = { ...data.matches[0], id: 90, date: '2027-01-01', score: '999-0' };
  const pending = { ...data.matches[0], id: 91, date: '2025-12-01', processed: 0 };
  changed.forEach(player => {
    player.style_profile = { finishing: 1, creation: 0, historicGoals: 99999 };
    player.style_source.stats.push(...[future, pending].map(match => ({
      match_id: match.id, player_name: player.name, goals: 99999, assists: 0
    })));
    player.style_source.highlights.push({ match_id: 1, player_name: player.name, type: 'goal' });
  });
  const model = buildMatchdayBalance(changed, [...data.matches, future, pending], data.date);
  const before = structuredClone(changed);
  assert.deepEqual(buildMatchdayContext(model, changed.slice(0, 10), data.date), expected);
  assert.deepEqual(changed, before);
  assert.equal(expected.firstDate, '2025-01-01');
  assert.equal(expected.lastDate, '2025-01-06');
  assert.ok(expected.profiles.every(profile => profile.games === 6));
});

test('stats require a participant and valid counts; identical duplicates count once and conflicts are excluded', () => {
  const data = fixture();
  const selected = structuredClone(data.selected);
  selected[0].style_source.stats.push({ ...selected[0].style_source.stats[0] });
  selected[1].style_source.stats.push({ ...selected[1].style_source.stats[0], goals: 99 });
  selected[2].style_source.stats[0].goals = null;
  selected[3].style_source.stats[0].assists = '';
  selected[4].style_source.stats[0].goals = -1;
  const extra = { id: 50, date: '2025-02-01', processed: 1, score: '6-4',
    team_a: data.players.slice(1, 6).map(p => p.name).join(','),
    team_b: data.players.slice(6, 11).map(p => p.name).join(',') };
  selected[0].style_source.stats.push({ match_id: 50, player_name: selected[0].name, goals: 99, assists: 0 });
  const model = buildMatchdayBalance(data.players, [...data.matches, extra], data.date);
  const context = buildMatchdayContext(model, selected, data.date);
  assert.deepEqual(context.profiles.map(profile => profile.games), [6, 5, 5, 5, 5, 6, 6, 6, 6, 6]);
  assert.equal(context.profiles[0].goals, 24);
  assert.equal(context.rankingEligible, true);
});

test('unknown and all-zero contributions stay unknown and preserve the complete statistical ordering', () => {
  const data = fixture();
  const options = matchdayOptions(data.model, data.selected, [], []);
  const selected = structuredClone(data.selected);
  selected[0].style_source.stats = [];
  selected[1].style_source.stats.forEach(row => { row.goals = 0; row.assists = 0; });
  const context = buildMatchdayContext(data.model, selected, data.date);
  assert.equal(context.knownPlayers, 8);
  assert.equal(context.rankingEligible, false);
  assert.equal(context.profiles[0].goalShare, null);
  assert.equal(context.profiles[0].adjustedGoalShare, null);
  assert.equal(context.profiles[1].games, 6);
  assert.equal(context.profiles[1].goalShare, null);
  assert.strictEqual(rankContextOptions(options, context, 'profiles'), options);
  const incomplete = buildMatchdayContext(data.model, data.selected.slice(0, 9), data.date);
  assert.equal(incomplete.rankingEligible, false);
  assert.strictEqual(rankContextOptions(options, incomplete, 'profiles'), options);
});

test('sparse role evidence is shrunk; player order and public MMR cannot change the context or assisted ranks', () => {
  const data = fixture();
  data.selected[0].style_source.stats = data.selected[0].style_source.stats.slice(0, 1);
  const context = buildMatchdayContext(data.model, data.selected, data.date);
  const sparse = context.profiles.find(profile => profile.playerId === 1);
  assert.equal(sparse.goalShare, 1);
  assert.ok(sparse.adjustedGoalShare > 0.4 && sparse.adjustedGoalShare < 0.6);
  assert.deepEqual(buildMatchdayContext(data.model, [...data.selected].reverse(), data.date), context);
  const changed = data.players.map(player => ({ ...player, mmr: 10000 - player.id * 999 }));
  const otherModel = buildMatchdayBalance(changed, data.matches, data.date);
  const otherContext = buildMatchdayContext(otherModel, changed.slice(0, 10), data.date);
  assert.deepEqual(otherContext, context);
  const baseline = matchdayOptions(data.model, data.selected, [], []);
  const altered = matchdayOptions(otherModel, changed.slice(0, 10), [], []);
  const signature = rows => rows.map(row => ({ key: row.key, prediction: row.prediction }));
  assert.deepEqual(signature(rankContextOptions(baseline, context, 'profiles')),
    signature(rankContextOptions(altered, otherContext, 'profiles')));
});

test('profile ordering cannot cross a probability band or override positions and never changes prediction objects', () => {
  const data = fixture();
  const context = buildMatchdayContext(data.model, data.selected, data.date);
  const unbalanced = option(data, [1, 2, 3, 4, 5], 0.42);
  const balanced = option(data, [1, 2, 5, 6, 7], 0.415);
  const otherBand = option(data, [1, 3, 5, 6, 8], 0.409);
  const options = [unbalanced, balanced, otherBand];
  const original = structuredClone(options);
  options.forEach(row => Object.freeze(row.prediction));
  assert.strictEqual(rankContextOptions(options, context, 'statistical'), options);
  const ranked = rankContextOptions(options, context, 'profiles');
  assert.deepEqual(ranked.map(row => row.key), [balanced.key, unbalanced.key, otherBand.key]);
  assert.deepEqual(options, original);
  ranked.forEach(row => assert.strictEqual(row.prediction, options.find(original => original.key === row.key).prediction));
  const worsePositions = { ...balanced, roleGap: 2 };
  assert.deepEqual(rankContextOptions([unbalanced, worsePositions], context, 'profiles').map(row => row.key),
    [unbalanced.key, balanced.key]);
  const changedPairs = { ...context, pairDiagnostics: [] };
  assert.deepEqual(rankContextOptions(options, changedPairs, 'profiles').map(row => row.key), ranked.map(row => row.key));
});

test('mirrored colours and roster permutations move the context with its players, without changing the gap or ordering', () => {
  const data = fixture();
  const context = buildMatchdayContext(data.model, data.selected, data.date);
  const options = [option(data, [1, 2, 3, 4, 5], 0.42), option(data, [1, 2, 5, 6, 7], 0.415)];
  const original = describeOptionContext(options[0], context);
  let swapped;
  for (let seed = 0; seed < 100; seed++) {
    const drawn = drawMatchdayOptions(options, [], [], seed);
    assert.deepEqual(rankContextOptions(drawn, context, 'profiles').map(row => row.key),
      rankContextOptions(options, context, 'profiles').map(row => row.key));
    if (drawn[0].teamB.some(player => player.id === 1)) { swapped = drawn[0]; break; }
  }
  assert.ok(swapped);
  const description = describeOptionContext(swapped, context);
  assert.equal(description.shapeGap, original.shapeGap);
  assert.equal(description.teamB.goalShare, original.teamA.goalShare);
  assert.deepEqual(description.teamB.pairs, original.teamA.pairs);
  assert.deepEqual(description.teamA.profiles.map(p => p.playerId).sort((a, b) => a - b), [6, 7, 8, 9, 10]);
});

test('pair diagnostics use the saved pre-match margin in each orientation and expose dependence on one large result', () => {
  const data = fixture();
  const margins = [10, -1, -1, -1, -1, -1];
  const matches = data.matches.map((match, index) => {
    const margin = (index % 2 ? -1 : 1) * margins[index];
    return { ...match, score: `${10 + Math.max(0, margin)}-${10 + Math.max(0, -margin)}` };
  });
  const model = buildMatchdayBalance(data.players, matches, data.date);
  // A deliberately fixed set of archived forecasts makes the expected diagnostic
  // independent of today's fitted strengths and of who wore which colour.
  model.records = model.records.map(record => ({ ...record, prediction: { ...record.prediction, meanMargin: 0 } }));
  const context = buildMatchdayContext(model, data.selected, data.date);
  const pair = context.pairDiagnostics.find(row => row.playerIds.join(',') === '1,2');
  assert.equal(pair.games, 6);
  assert.equal(pair.meanActualMargin, 5 / 6);
  assert.equal(pair.meanExpectedMargin, 0);
  assert.equal(pair.meanResidual, 5 / 6);
  assert.equal(pair.medianResidual, -1);
  assert.equal(pair.withoutLargestResidualMean, -1);
  model.state.mu.fill(9999);
  assert.deepEqual(buildMatchdayContext(model, data.selected, data.date), context);
  assert.equal(buildMatchdayContext({ ...model, records: model.records.slice(0, 4) }, data.selected, data.date).pairDiagnostics.length, 0);
});

test('canonical names take precedence over aliases and ambiguous aliases do not depend on selection order', () => {
  const data = fixture();
  const selected = structuredClone(data.selected);
  selected[0].display_name = 'Shared';
  selected[1].display_name = 'Shared';
  selected[0].style_source.stats.forEach(row => { row.player_name = 'Shared'; });
  const context = buildMatchdayContext(data.model, selected, data.date);
  assert.equal(context.profiles[0].goalShare, null);
  assert.deepEqual(buildMatchdayContext(data.model, [...selected].reverse(), data.date), context);
  selected[0].display_name = 'Player 2';
  selected[0].style_source.stats.forEach(row => { row.player_name = 'Player 2'; });
  assert.equal(buildMatchdayContext(data.model, selected, data.date).profiles[0].goalShare, null);
});

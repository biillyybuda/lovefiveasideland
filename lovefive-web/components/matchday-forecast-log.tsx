"use client";

import { useState } from "react";
import { getBrowserSupabase } from "@/lib/auth-client";
import { loadBalancePreview } from "@/lib/balance-preview";
import { assertPreMatchSelection, assertSelectionWorkspaceFresh, createMatchdaySelectionSnapshot, selectionRecordKey,
  type MatchdaySelectionInput } from "@/lib/matchday-selection-record";

function todayInLondon() {
  const parts = new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/London", year: "numeric", month: "2-digit", day: "2-digit" })
    .formatToParts(new Date());
  const part = (type: string) => parts.find(value => value.type === type)!.value;
  return `${part("year")}-${part("month")}-${part("day")}`;
}

export function MatchdayForecastLog({ leagueId, ...input }: MatchdaySelectionInput & { leagueId: number }) {
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<{ key: string; message: string; saved: boolean } | null>(null);
  const key = `${leagueId}:${selectionRecordKey(input)}`;
  const currentStatus = status?.key === key ? status : null;

  async function record() {
    if (busy || currentStatus?.saved) return;
    setBusy(true);
    setStatus(null);
    try {
      const today = todayInLondon();
      assertPreMatchSelection(input, today);
      const supabase = getBrowserSupabase();
      const workspace = await loadBalancePreview(supabase, leagueId);
      assertSelectionWorkspaceFresh(input, workspace);
      const snapshot = createMatchdaySelectionSnapshot(input, today);
      const { error } = await supabase.rpc("save_team_selection", {
        p_league_id: leagueId, p_expected_token: workspace.token, p_id: crypto.randomUUID(),
        p_match_date: input.date, p_snapshot: snapshot
      });
      if (error) throw new Error(error.code === "40001"
        ? "League data changed while recording. Refresh the page and check the teams before trying again."
        : error.message);
      setStatus({ key, saved: true, message: "Forecast recorded for the displayed teams and date. Save the teams actually played and the final score when entering the result." });
    } catch (error) {
      setStatus({ key, saved: false, message: error instanceof Error ? error.message : "Could not record this forecast. Try again." });
    } finally { setBusy(false); }
  }

  return <details className="panel">
    <summary>Record this forecast</summary>
    <p className="muted">Before kick-off, save the displayed Blue and Red teams, their forecast, the recommendation order and the historical profiles used. This lets us compare future results with what the app knew at selection time.</p>
    <button className="button primary" type="button" disabled={busy || currentStatus?.saved} onClick={record}>
      {busy ? "Recording forecast…" : currentStatus?.saved ? "Forecast recorded" : "Record pre-match forecast"}
    </button>
    {currentStatus ? <p role={currentStatus.saved ? "status" : "alert"}>{currentStatus.message}</p> : null}
  </details>;
}

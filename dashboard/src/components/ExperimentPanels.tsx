import { useState } from "react";
import useSWR from "swr";
import {
  CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import type {
  DivergencesResp, MemoryResp,
  SignificanceResp, WhipsawsResp,
} from "@/lib/api";
import { fetcher } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { armLabel } from "@/lib/armLabels";

const ARM_COLOR_BY_ID: Record<string, string> = {
  A: "#34d399", B: "#fbbf24", C: "#a78bfa",
  D: "#f87171", E: "#38bdf8", F: "#fb923c",
  G: "#22d3ee", H: "#ec4899", I: "#a3e635",
};
const armColor = (arm: string) => ARM_COLOR_BY_ID[arm] ?? "#60a5fa";

function usd(n: number | null | undefined, signed = true): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "–";
  const sign = signed && n > 0 ? "+" : "";
  return `${sign}$${n.toLocaleString(undefined, {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
  })}`;
}

/** 9-day paired significance tile. Highlights when the user's
 * B-vs-C claim crosses p<0.05. */
export function SignificanceTile() {
  const { data } = useSWR<SignificanceResp>(
    "/api/experiment/significance?since=2026-09-22",
    fetcher,
    { refreshInterval: 300_000 },  // significance only changes at EOD
  );
  if (!data || data.error) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Paired significance</CardTitle>
        </CardHeader>
        <CardContent className="text-xs text-muted-foreground">
          {data?.error ?? "loading…"}
        </CardContent>
      </Card>
    );
  }
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Paired significance
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            {data.n_days} days · {data.first_day} → {data.last_day}
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent>
        <table className="w-full text-xs">
          <thead>
            <tr className="text-muted-foreground">
              <th className="text-left font-normal">pair</th>
              <th className="text-right font-normal">n</th>
              <th className="text-right font-normal">mean Δ</th>
              <th className="text-right font-normal">95% CI</th>
              <th className="text-right font-normal">p-value</th>
            </tr>
          </thead>
          <tbody>
            {data.pairs.map((p) => (
              <tr key={`${p.lhs}-${p.rhs}`} className="border-t border-border/40">
                <td className="py-1 font-mono">{p.lhs} vs {p.rhs}</td>
                <td className="py-1 text-right tabular-nums">{p.n}</td>
                <td className={cn(
                  "py-1 text-right tabular-nums",
                  p.mean_delta_usd > 0 ? "text-success" : "text-danger",
                )}>
                  {usd(p.mean_delta_usd)}
                </td>
                <td className="py-1 text-right tabular-nums text-muted-foreground">
                  [{usd(p.ci_low_usd, false)}, {usd(p.ci_high_usd, false)}]
                </td>
                <td className="py-1 text-right tabular-nums">
                  <span className={cn(
                    p.significant && "rounded bg-success/20 px-1.5 py-0.5 text-success font-semibold ring-1 ring-success/40",
                  )}>
                    {p.p_value === null ? "N/A" : p.p_value.toFixed(4)}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

/** Today's B/C divergence stats + expandable row list with per-row
 * 15-min forward P&L (the "effect" of each divergence). */
export function DivergenceTile() {
  const [expanded, setExpanded] = useState(true);
  const { data } = useSWR<DivergencesResp>(
    "/api/experiment/divergences",
    fetcher,
    { refreshInterval: 60_000 },
  );
  if (!data) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Divergences today</CardTitle>
        </CardHeader>
        <CardContent className="text-xs text-muted-foreground">loading…</CardContent>
      </Card>
    );
  }
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm flex items-center justify-between">
          <span>
            Divergences today
            <span className="ml-2 text-xs font-normal text-muted-foreground">
              {data.date}
            </span>
          </span>
          <button
            type="button"
            onClick={() => setExpanded((e) => !e)}
            className="text-xs font-normal text-primary hover:underline"
          >
            {expanded ? "collapse" : "show rows"}
          </button>
        </CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex items-end justify-between gap-x-3 text-xs">
          <div className="shrink-0">
            <div className="text-muted-foreground">total</div>
            <div className="text-xl font-semibold tabular-nums">{data.total}</div>
          </div>
          <div className="shrink-0">
            <div className="text-muted-foreground">B&nbsp;fires</div>
            <div className="text-lg font-semibold tabular-nums" style={{ color: armColor("B") }}>
              {data.b_fires_c_abstains}
            </div>
          </div>
          <div className="shrink-0">
            <div className="text-muted-foreground">C&nbsp;fires</div>
            <div className="text-lg font-semibold tabular-nums" style={{ color: armColor("C") }}>
              {data.c_fires_b_abstains}
            </div>
          </div>
          {([
            ["T+5m", data.net_forward_pnl_5min_usd ?? 0, data.with_forward_pnl_5min ?? 0],
            ["T+15m", data.net_forward_pnl_usd, data.with_forward_pnl],
            ["T+30m", data.net_forward_pnl_30min_usd ?? 0, data.with_forward_pnl_30min ?? 0],
          ] as [string, number, number][]).map(([label, val, n]) => (
            <div key={label} className="shrink-0 text-right">
              <div className="text-muted-foreground">
                {label}&nbsp;<span className="opacity-60">({n})</span>
              </div>
              <div className={cn(
                "text-lg font-semibold tabular-nums",
                val > 0 ? "text-success" : val < 0 ? "text-danger" : "text-muted-foreground",
              )}>
                {usd(val)}
              </div>
            </div>
          ))}
        </div>
        {expanded && data.rows.length > 0 && (
          <div className="mt-3">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-card text-muted-foreground">
                <tr>
                  <th className="text-left font-normal">time</th>
                  <th className="text-right font-normal">nH</th>
                  <th className="text-left font-normal">B · laya</th>
                  <th className="text-left font-normal">C · jev</th>
                  <th className="text-left font-normal">acted</th>
                  <th className="text-left font-normal">tickers</th>
                  <th className="text-right font-normal">T+5m $</th>
                  <th className="text-right font-normal">T+15m $</th>
                  <th className="text-right font-normal">T+30m $</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((r, idx) => {
                  const pnlCell = (v: number | null | undefined) => (
                    <td className={cn(
                      "py-1 text-right tabular-nums font-mono",
                      v == null ? "text-muted-foreground"
                        : v > 0 ? "text-success" : v < 0 ? "text-danger" : "",
                    )}>
                      {v == null ? "–" : usd(v)}
                    </td>
                  );
                  return (
                    <tr key={`${r.ts}-${idx}`} className="border-t border-border/40">
                      <td className="py-1 font-mono text-muted-foreground">
                        {r.ts.slice(11, 19)}
                      </td>
                      <td className="py-1 text-right tabular-nums">{r.n_headlines}</td>
                      <td className="py-1 font-mono">
                        <span className={r.laya_material ? "text-success" : "text-muted-foreground"}>
                          {r.laya_material ? "✓" : "·"}
                        </span>
                        <span className="ml-1 tabular-nums">{r.laya_conf.toFixed(2)}</span>
                      </td>
                      <td className="py-1 font-mono">
                        <span className={r.jev_material ? "text-success" : "text-muted-foreground"}>
                          {r.jev_material ? "✓" : "·"}
                        </span>
                        <span className="ml-1 tabular-nums">{r.jev_conf.toFixed(2)}</span>
                      </td>
                      <td className="py-1 font-mono" style={{ color: armColor(r.acting_arm) }}>
                        {r.acting_arm}
                      </td>
                      <td className="py-1 font-mono text-muted-foreground">
                        {r.acting_arm_tickers && r.acting_arm_tickers.length > 0
                          ? r.acting_arm_tickers.join(", ")
                          : <span className="italic">no orders</span>}
                      </td>
                      {pnlCell(r.acting_arm_pnl_5min_usd)}
                      {pnlCell(r.acting_arm_pnl_15min_usd)}
                      {pnlCell(r.acting_arm_pnl_30min_usd)}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/** Per-arm memory strip. Each row shows the % of threshold the arm's
 * private usage is at. Yellow at >80%, red at >95% (within ~200MB
 * of recycle). */
export function MemoryStrip() {
  const { data } = useSWR<MemoryResp>(
    "/api/experiment/memory",
    fetcher,
    { refreshInterval: 30_000 },
  );
  if (!data || data.arms.length === 0) return null;
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Per-arm memory headroom</CardTitle>
      </CardHeader>
      <CardContent className="space-y-2">
        {data.arms.map((a) => {
          const pct = a.pct;
          const barColor = pct >= 95 ? "bg-danger"
            : pct >= 80 ? "bg-warning" : "bg-success";
          return (
            <div key={a.arm} className="flex items-center gap-3 text-xs">
              <span className="w-6 font-mono" style={{ color: armColor(a.arm) }}>
                {a.arm}
              </span>
              <div className="relative h-3 flex-1 overflow-hidden rounded bg-muted/40">
                <div
                  className={cn("absolute inset-y-0 left-0", barColor)}
                  style={{ width: `${Math.min(100, pct)}%` }}
                />
              </div>
              <span className="w-32 tabular-nums text-right text-muted-foreground">
                {a.private_mb}/{a.threshold_mb} MB
              </span>
              <span className="w-16 tabular-nums text-right">
                {pct.toFixed(1)}%
              </span>
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
}

/** Same-ticker buy/sell direction-change count per arm today.
 * Shows single-flip reversals (BS/SB) so mid-session churn surfaces;
 * EOD postmortem narrows to 2+ for the real whipsaw stories.
 * Columns are click-sortable: click a header once for descending,
 * again for ascending; click a different header to switch key. */
type WhipsawSortKey = "arm" | "ticker" | "flips" | "n_orders" | "realized_pnl_usd";

export function WhipsawTable() {
  const { data } = useSWR<WhipsawsResp>(
    "/api/experiment/whipsaws?min_flips=1",
    fetcher,
    { refreshInterval: 60_000 },
  );
  const [sortKey, setSortKey] = useState<WhipsawSortKey>("flips");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const toggleSort = (k: WhipsawSortKey) => {
    if (k === sortKey) setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    else { setSortKey(k); setSortDir("desc"); }
  };
  if (!data || data.rows.length === 0) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Whipsaws today</CardTitle>
        </CardHeader>
        <CardContent className="text-xs text-muted-foreground">
          none yet
        </CardContent>
      </Card>
    );
  }
  const sorted = [...data.rows].sort((a, b) => {
    const av = a[sortKey as keyof typeof a];
    const bv = b[sortKey as keyof typeof b];
    if (typeof av === "number" && typeof bv === "number") {
      return sortDir === "desc" ? bv - av : av - bv;
    }
    const as = String(av ?? ""), bs = String(bv ?? "");
    return sortDir === "desc" ? bs.localeCompare(as) : as.localeCompare(bs);
  });
  const Header = ({ k, label, align }: {
    k: WhipsawSortKey; label: string; align: "left" | "right";
  }) => {
    const active = sortKey === k;
    const arrow = !active ? "" : sortDir === "desc" ? " ▼" : " ▲";
    return (
      <th
        className={cn(
          "cursor-pointer select-none font-normal hover:text-foreground",
          align === "left" ? "text-left" : "text-right",
          active ? "text-foreground" : "text-muted-foreground",
        )}
        onClick={() => toggleSort(k)}
      >
        {label}{arrow}
      </th>
    );
  };
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Whipsaws today</CardTitle>
      </CardHeader>
      <CardContent>
        <table className="w-full text-xs">
          <thead>
            <tr>
              <Header k="arm" label="arm" align="left" />
              <Header k="ticker" label="ticker" align="left" />
              <Header k="flips" label="flips" align="right" />
              <Header k="n_orders" label="orders" align="right" />
              <th className="text-left font-normal pl-2 text-muted-foreground">
                pattern
              </th>
              <Header k="realized_pnl_usd" label="realized $" align="right" />
            </tr>
          </thead>
          <tbody>
            {sorted.map((r) => {
              const pnl = r.realized_pnl_usd;
              return (
                <tr key={`${r.arm}-${r.ticker}`} className="border-t border-border/40">
                  <td className="py-1 font-mono" style={{ color: armColor(r.arm) }}>
                    {r.arm}
                  </td>
                  <td className="py-1 font-mono">{r.ticker}</td>
                  <td className="py-1 text-right tabular-nums">{r.flips}</td>
                  <td className="py-1 text-right tabular-nums">{r.n_orders}</td>
                  <td className="py-1 pl-2 font-mono text-muted-foreground">
                    {r.pattern}
                  </td>
                  <td className={cn(
                    "py-1 pl-2 text-right tabular-nums font-mono",
                    pnl == null ? "text-muted-foreground"
                      : pnl > 0 ? "text-success" : pnl < 0 ? "text-danger" : "",
                  )}>
                    {pnl == null ? "–" : usd(pnl)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

// Inline types for the status + jev-cache endpoints we introduced
// alongside features-v1. Not yet lifted to lib/api.ts.
type ArmStatus = {
  arm_id: string;
  account: string;
  n_snapshots_today: number;
  n_orders_today: number;
};
type ExperimentStatusResp = {
  arms: ArmStatus[];
  cache_counts: {
    xai_spend_usd: number;
    ensemble_spend_usd: number;
    xai_cap_usd?: number;
    ensemble_cap_usd?: number;
  };
};
type JevCacheResp = {
  hits: number;
  stores: number;
  total: number;
  hit_rate_pct: number;
  per_arm: Record<string, { hits: number; stores: number }>;
};
type GateWaterfallResp = {
  gates: string[];
  per_arm: Record<string, Record<string, number>>;
};
// NewsFeedResp (the old /api/experiment/news-feed shape) was retired
// when NewsFeedTile moved to a client-side fan-out across
// /api/events?arm=X; see FeedRow in that component.
type EquityResp = {
  arms: { arm_id: string; points: { ts: string; equity: number }[] }[];
};
type OrdersResp = {
  orders: {
    arm_id: string; ticker: string; side: string;
    qty: number; price: number; ts: string;
  }[];
};
type PerArmPositionsResp = {
  ticker: string; qty: number; avg_entry_price: number;
  market_value: number;
  unrealized_pl: number; unrealized_pl_pct: number;
}[];
type PositionsResp = {
  arms: {
    arm_id: string;
    positions: {
      ticker: string; weight_pct: number; dollars: number;
      unrealized_pl_pct: number;
    }[];
  }[];
};
type LLMCostResp = {
  per_arm: Record<string, {
    calls: number;
    prompt_tokens: number;
    completion_tokens: number;
    cached_tokens: number;
    cost_usd: number;
  }>;
};
type RegenRateResp = {
  bucket_sec: number;
  per_arm: Record<string, [string, number][]>;
};
type OrderAttrResp = {
  orders: {
    ts: string; arm: string; ticker: string;
    news_ids: string[]; headlines: string[];
  }[];
};
type FirstTradeResp = { first_trade_ts: Record<string, string> };

// Fallbacks only - caps are served by /api/experiment/status so the
// backend flag is the single source of truth. These values are what
// the UI shows when the endpoint hasn't responded yet (first-paint)
// or when an older server build omits the new field.
const XAI_CAP_FALLBACK = 20.0;
const ENSEMBLE_CAP_FALLBACK = 20.0;

function capBar(spent: number, cap: number): { pct: number; color: string } {
  const pct = Math.max(0, Math.min(100, (spent / cap) * 100));
  const color = pct >= 95 ? "#f87171"
    : pct >= 80 ? "#fbbf24"
    : "#34d399";
  return { pct, color };
}

/** Daily USD spend vs cap for the two capped feature paths
 *  (arm I Grok, arm E ensemble). Early warning before cap trips. */
export function SpendCapsTile() {
  const { data } = useSWR<ExperimentStatusResp>(
    "/api/experiment/status", fetcher, { refreshInterval: 15_000 },
  );
  const xai = data?.cache_counts?.xai_spend_usd ?? 0;
  const ens = data?.cache_counts?.ensemble_spend_usd ?? 0;
  const xaiCap = data?.cache_counts?.xai_cap_usd ?? XAI_CAP_FALLBACK;
  const ensCap = data?.cache_counts?.ensemble_cap_usd ?? ENSEMBLE_CAP_FALLBACK;
  const xaiBar = capBar(xai, xaiCap);
  const ensBar = capBar(ens, ensCap);
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Daily spend caps</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3 text-xs">
        <div>
          <div className="flex justify-between font-mono">
            <span>xAI (arm I)</span>
            <span>${xai.toFixed(2)} / ${xaiCap.toFixed(2)}</span>
          </div>
          <div className="mt-1 h-2 w-full rounded bg-slate-800">
            <div className="h-2 rounded"
              style={{ width: `${xaiBar.pct}%`, background: xaiBar.color }}
            />
          </div>
        </div>
        <div>
          <div className="flex justify-between font-mono">
            <span>Ensemble (arm E)</span>
            <span>${ens.toFixed(2)} / ${ensCap.toFixed(2)}</span>
          </div>
          <div className="mt-1 h-2 w-full rounded bg-slate-800">
            <div className="h-2 rounded"
              style={{ width: `${ensBar.pct}%`, background: ensBar.color }}
            />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

/** Jev shared disk-cache metrics. hit_rate = hits / (hits + stores).
 *  Low rate early is fine; low rate persistently means arm portfolios
 *  are diverging and sharing stopped working. */
export function JevCacheTile() {
  const { data } = useSWR<JevCacheResp>(
    "/api/experiment/jev-cache", fetcher, { refreshInterval: 15_000 },
  );
  if (!data) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Jev cache</CardTitle>
        </CardHeader>
        <CardContent className="text-xs text-muted-foreground">
          loading…
        </CardContent>
      </Card>
    );
  }
  const perArm = Object.entries(data.per_arm).sort(([a], [b]) => a.localeCompare(b));
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Jev cache
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            cross-arm dedup
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-2 text-xs">
        <div className="flex justify-between font-mono">
          <span>hit rate</span>
          <span className="text-base font-semibold">
            {data.hit_rate_pct.toFixed(1)}%
          </span>
        </div>
        <div className="flex justify-between font-mono text-muted-foreground">
          <span>hits / stores</span>
          <span>{data.hits} / {data.stores}</span>
        </div>
        {perArm.length > 0 && (
          <table className="mt-2 w-full border-t border-slate-800 pt-2 font-mono">
            <thead className="text-muted-foreground">
              <tr><th className="text-left">arm</th>
                  <th className="text-right">hits</th>
                  <th className="text-right">stores</th></tr>
            </thead>
            <tbody>
              {perArm.map(([arm, c]) => (
                <tr key={arm}>
                  <td style={{ color: armColor(arm) }}>{arm}</td>
                  <td className="text-right">{c.hits}</td>
                  <td className="text-right">{c.stores}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </CardContent>
    </Card>
  );
}

/** "M of N arms trading today" quick-glance indicator. Pulls from
 *  the same /status endpoint so it stays consistent with the arms
 *  table. */
export function ArmsTradingTile() {
  const { data } = useSWR<ExperimentStatusResp>(
    "/api/experiment/status", fetcher, { refreshInterval: 15_000 },
  );
  const arms = data?.arms ?? [];
  const total = arms.length;
  const trading = arms.filter((a) => a.n_orders_today > 0);
  const quiet = arms.filter((a) => a.n_orders_today === 0);
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Arms trading today</CardTitle>
      </CardHeader>
      <CardContent className="space-y-2 text-xs">
        <div className="font-mono">
          <span className="text-2xl font-semibold">{trading.length}</span>
          <span className="text-muted-foreground"> / {total}</span>
        </div>
        <div className="flex flex-wrap gap-1">
          {trading.map((a) => (
            <span key={a.arm_id}
              className="rounded px-1.5 py-0.5 text-[11px] font-mono"
              style={{
                background: armColor(a.arm_id) + "33",
                color: armColor(a.arm_id),
              }}
              title={`${a.n_orders_today} orders today`}
            >
              {a.arm_id}:{a.n_orders_today}
            </span>
          ))}
        </div>
        {quiet.length > 0 && (
          <div className="pt-1 text-muted-foreground">
            <span className="mr-1">no trades yet:</span>
            {quiet.map((a) => (
              <span key={a.arm_id}
                className="mx-0.5 font-mono"
                style={{ color: armColor(a.arm_id) + "aa" }}
              >
                {a.arm_id}
              </span>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/** Signal-provider disk-cache counts for the day (pead / correlation /
 *  regime_fred / fundamentals / social). Reads already-populated
 *  cache_counts from /api/experiment/status; no new endpoint. */
export function SignalCacheTile() {
  const { data } = useSWR<any>(
    "/api/experiment/status", fetcher, { refreshInterval: 15_000 },
  );
  const cc = data?.cache_counts ?? {};
  const rows: [string, number][] = [
    ["pead", cc.pead_today ?? 0],
    ["correlation", cc.correlation_today ?? 0],
    ["regime (FRED)", cc.regime_fred_today ?? 0],
    ["fundamentals", cc.fundamentals_today ?? 0],
    ["social", cc.social_today ?? 0],
  ];
  const total = rows.reduce((s, r) => s + r[1], 0);
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Signal-cache files
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            today, on disk
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-1 text-xs font-mono">
        {rows.map(([k, v]) => (
          <div key={k} className="flex justify-between">
            <span className="text-muted-foreground">{k}</span>
            <span>{v}</span>
          </div>
        ))}
        <div className="mt-1 flex justify-between border-t border-slate-800 pt-1">
          <span>total</span>
          <span className="font-semibold">{total}</span>
        </div>
      </CardContent>
    </Card>
  );
}

/** 9 intraday equity sparklines in a 3x3 grid. Pulled from
 *  /api/experiment/compare/equity which returns `{arms: [{arm_id,
 *  points: [{ts, equity}]}]}`. */
export function ArmEquitySparklines() {
  const { data } = useSWR<EquityResp>(
    "/api/experiment/compare/equity?period=1D",
    fetcher, { refreshInterval: 30_000 },
  );
  const arms = data?.arms ?? [];
  if (arms.length === 0) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Per-arm equity</CardTitle>
        </CardHeader>
        <CardContent className="text-xs text-muted-foreground">
          loading…
        </CardContent>
      </Card>
    );
  }
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Per-arm equity today</CardTitle>
      </CardHeader>
      <CardContent>
        {/* 3x3 grid so this card can sit next to Overlap in a 2-col
            row without the sparklines getting squished. */}
        <div className="grid grid-cols-3 gap-2">
          {arms.map((a) => {
            const series = a.points.map((p) => ({ ts: p.ts, v: p.equity }));
            const first = series[0]?.v;
            const last = series[series.length - 1]?.v;
            const delta = first && last && first > 0
              ? ((last - first) / first) * 100
              : 0;
            const deltaColor = delta > 0.01 ? "#34d399"
              : delta < -0.01 ? "#f87171" : "#64748b";
            const lbl = armLabel(a.arm_id);
            return (
              <div key={a.arm_id}
                   className="rounded border border-slate-800 p-2"
                   title={lbl.label}>
                <div className="flex items-baseline justify-between">
                  <span className="font-mono text-sm font-semibold"
                        style={{ color: armColor(a.arm_id) }}>
                    {a.arm_id}
                  </span>
                  <span className="font-mono text-[11px]"
                        style={{ color: deltaColor }}>
                    {delta >= 0 ? "+" : ""}{delta.toFixed(2)}%
                  </span>
                </div>
                <div className="truncate text-[10px] text-muted-foreground">
                  {lbl.feature}
                </div>
                <div className="h-14">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={series}
                      margin={{ top: 4, right: 2, bottom: 2, left: 2 }}>
                      {/* Explicit tight YAxis - default "auto" rounds the
                          domain out so a $150 move on $100k gets drawn
                          nearly flat. dataMin/dataMax hugs the actual
                          range; hide keeps the sparkline clean. */}
                      <YAxis domain={["dataMin", "dataMax"]} hide />
                      <Line type="monotone" dataKey="v"
                        stroke={armColor(a.arm_id)} strokeWidth={1.5}
                        dot={{ r: 1.5, fill: armColor(a.arm_id),
                               stroke: "none" }}
                        isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}

/** Stacked horizontal bar per arm: counts of batches rejected at each
 *  gate (materiality / drift / pre_check), plus trade_plan + submitted.
 *  Explains why some arms are quiet. */
export function GateWaterfallTile() {
  const { data } = useSWR<GateWaterfallResp>(
    "/api/experiment/gate-waterfall", fetcher, { refreshInterval: 30_000 },
  );
  const perArm = data?.per_arm ?? {};
  const gates = data?.gates ?? [];
  const gateColor: Record<string, string> = {
    materiality: "#64748b",
    drift: "#fbbf24",
    pre_check: "#a78bfa",
    trade_plan: "#38bdf8",
    order_submitted: "#34d399",
  };
  const arms = Object.keys(perArm).sort();
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Gate waterfall per arm
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            where each arm's news dies today
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-2 text-xs">
        <div className="flex flex-wrap gap-3 pb-2 text-[11px] text-muted-foreground">
          {gates.map((g) => (
            <span key={g} className="flex items-center gap-1">
              <span className="inline-block size-2 rounded"
                    style={{ background: gateColor[g] ?? "#94a3b8" }} />
              {g}
            </span>
          ))}
        </div>
        {arms.map((arm) => {
          const row = perArm[arm];
          const total = gates.reduce((s, g) => s + (row[g] ?? 0), 0);
          if (total === 0) return null;
          return (
            <div key={arm} className="flex items-center gap-2 font-mono">
              <span className="w-4" style={{ color: armColor(arm) }}>{arm}</span>
              <div className="flex h-4 flex-1 overflow-hidden rounded">
                {gates.map((g) => {
                  const n = row[g] ?? 0;
                  const pct = (n / total) * 100;
                  if (pct === 0) return null;
                  return (
                    <div key={g}
                      className="h-full"
                      style={{
                        width: `${pct}%`,
                        background: gateColor[g] ?? "#94a3b8",
                      }}
                      title={`${g}: ${n}`}
                    />
                  );
                })}
              </div>
              <span className="w-10 text-right text-muted-foreground">
                {total}
              </span>
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
}

/** Recent news events with per-arm materiality decision. The dense
 *  cross-arm view that answers "arm X traded, arm Y skipped, why?" */
type FeedRow = {
  ts: string;
  ticker: string;            // display label (first-seen ticker)
  tickers: Set<string>;      // ALL tickers associated with this headline
                             // across the news fan-out; used for the
                             // ticker-based join of arms whose gate
                             // records decisions keyed by ticker
                             // (arm A - finBERT only).
  headline: string;
  decisions: Record<string, boolean | null>;
};

// Fan out /api/events?arm=X across all 9 arms and join on headline.
// Each arm's events stream has jev_materiality_gate records that
// carry per_headline[{headline, material}] - the authoritative
// per-arm gate decision. We also fold in news_received events to
// stamp each headline with its arrival ts + ticker.
//
// Join-key length note: the backend truncates per_headline[].headline
// to ~100 chars inside jev_materiality_gate events, while news_received
// keeps the full headline. Keying both sides at the shorter length is
// the only way to make the two streams line up without changing the
// log schema; collisions on an 80-char prefix are vanishingly rare for
// market headlines, which are already written to be unique at the first
// clause.
const HEADLINE_JOIN_LEN = 80;
const headlineKey = (h: string | null | undefined): string =>
  (h ?? "").trim().slice(0, HEADLINE_JOIN_LEN);

async function fetchCrossArmNewsFeed(): Promise<FeedRow[]> {
  const armIds = "ABCDEFGHI".split("");
  // Pull a deep per-arm buffer. The server mixes every event type into
  // one tail - news_received comes in fast enough to evict older
  // jev_materiality_gate records at smaller windows. Observed in prod:
  // arm I at limit=400 was 393 news / 1 gate because the morning news
  // flood pushed its gates out. A 2000-row window covers roughly two
  // trading hours of history across all event types, enough for the
  // 25 recent-news rows to always have gate decisions from arms that
  // actually ran the gate.
  const perArm = await Promise.all(
    armIds.map(async (arm) => {
      try {
        const r = await fetch(`/api/events?arm=${arm}&limit=2000`);
        if (!r.ok) return { arm, events: [] as any[] };
        return { arm, events: (await r.json()) as any[] };
      } catch {
        return { arm, events: [] as any[] };
      }
    }),
  );
  const byHeadline = new Map<string, FeedRow>();
  // Pass 1: seed rows from news_received across every arm's event
  // stream. One headline can be fanned out to multiple tickers; we
  // collect them ALL into the row's `tickers` set so the arm-A
  // ticker-based join (pass 2b) can match on any of them. Row's
  // display headline keeps the full text; the map key is the
  // 80-char join prefix.
  for (const { events } of perArm) {
    for (const ev of events) {
      if (ev.event !== "news_received") continue;
      const key = headlineKey(ev.headline);
      if (!key) continue;
      let row = byHeadline.get(key);
      if (!row) {
        const full = (ev.headline ?? "").trim();
        row = {
          ts: ev.ts, ticker: ev.ticker ?? "-",
          tickers: new Set<string>(),
          headline: full || key,
          decisions: Object.fromEntries(armIds.map((a) => [a, null])),
        };
        byHeadline.set(key, row);
      }
      if (ev.ticker) row.tickers.add(ev.ticker);
    }
  }
  // Pass 2a: fold per-arm jev_materiality_gate decisions. These
  // carry per_headline[{headline, material}] arrays and are the
  // authoritative source for every arm that has an LLM gate enabled
  // (arms B..I). Arm A's gate is finBERT-only - handled in pass 2b.
  for (const { arm, events } of perArm) {
    for (const ev of events) {
      if (ev.event !== "jev_materiality_gate") continue;
      const per = ev.per_headline as { headline: string; material: boolean }[];
      if (!Array.isArray(per)) continue;
      for (const ph of per) {
        const key = headlineKey(ph.headline);
        if (!key) continue;
        let row = byHeadline.get(key);
        if (!row) {
          row = {
            ts: ev.ts, ticker: "-",
            tickers: new Set<string>(),
            headline: (ph.headline ?? "").trim() || key,
            decisions: Object.fromEntries(armIds.map((a) => [a, null])),
          };
          byHeadline.set(key, row);
        }
        row.decisions[arm] = ph.material;
      }
    }
  }
  // Pass 2b: arm A (and any other arm with Jev disabled) only emits
  // batch-level materiality_bypass_promoted / materiality_skip events
  // keyed by TICKER, not headline. Join by ticker for those rows.
  const armsWithoutJev = armIds.filter((arm) => {
    const evs = perArm.find((p) => p.arm === arm)?.events ?? [];
    return !evs.some((e: any) => e.event === "jev_materiality_gate");
  });
  for (const arm of armsWithoutJev) {
    const evs = perArm.find((p) => p.arm === arm)?.events ?? [];
    const passTickers = new Set<string>();
    const skipTickers = new Set<string>();
    for (const ev of evs) {
      if (ev.event === "materiality_bypass_promoted"
          && Array.isArray(ev.tickers)) {
        for (const t of ev.tickers) passTickers.add(t);
      } else if (ev.event === "materiality_skip"
                 && Array.isArray(ev.batch_tickers)) {
        for (const t of ev.batch_tickers) skipTickers.add(t);
      }
    }
    for (const row of byHeadline.values()) {
      // Check EVERY ticker associated with this headline (one
      // headline fans out to multiple tickers); match if ANY of
      // them appears in the arm's bypass or skip set.
      let decided: boolean | null = null;
      for (const t of row.tickers) {
        if (passTickers.has(t)) { decided = true; break; }
        if (skipTickers.has(t)) { decided = false; }
      }
      if (decided !== null) row.decisions[arm] = decided;
    }
  }
  return Array.from(byHeadline.values())
    .sort((a, b) => b.ts.localeCompare(a.ts))
    .slice(0, 25);
}

export function NewsFeedTile() {
  const { data } = useSWR<FeedRow[]>(
    "news-feed-fanout", fetchCrossArmNewsFeed,
    { refreshInterval: 25_000 },
  );
  const rows = data ?? [];
  const arms = "ABCDEFGHI".split("");
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Recent news · per-arm gate
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            ✓ passed Jev · ✗ skipped · · not seen
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="text-xs">
        <table className="w-full font-mono">
          <thead className="text-[11px] text-muted-foreground">
            <tr>
              <th className="text-left">time</th>
              <th className="text-left">ticker</th>
              <th className="text-left">headline</th>
              {arms.map((a) => (
                <th key={a} className="w-5 text-center"
                    style={{ color: armColor(a) }}>{a}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => {
              // Match the rest of the dashboard (AlertBanner,
              // ExperimentCompare, PortfolioChart) by rendering in the
              // viewer's local time. The old regex extracted the HH:MM:SS
              // literal from the ISO string, which is UTC and drifted by
              // the viewer's offset.
              const hhmmss = new Date(r.ts).toLocaleTimeString([], {
                hour12: false,
              });
              return (
                <tr key={`${r.ts}-${i}`} className="border-t border-slate-800">
                  <td className="py-1 pr-2 text-[11px]">{hhmmss}</td>
                  <td className="pr-2">{r.ticker}</td>
                  <td className="max-w-xs truncate pr-2 text-muted-foreground"
                      title={r.headline}>
                    {r.headline}
                  </td>
                  {arms.map((a) => {
                    const d = r.decisions[a];
                    const sym = d === true ? "✓" : d === false ? "✗" : "·";
                    const color = d === true ? "#34d399"
                      : d === false ? "#64748b" : "#334155";
                    return (
                      <td key={a} className="text-center"
                          style={{ color }}>{sym}</td>
                    );
                  })}
                </tr>
              );
            })}
            {rows.length === 0 && (
              <tr><td colSpan={3 + arms.length}
                       className="py-2 text-center text-muted-foreground">
                no news yet
              </td></tr>
            )}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

/** Scatter: X = time of day, Y = arm. Each dot is an order submitted.
 *  Shows arm lead/lag + clustering around news catalysts. */
export function OrderFlowTimeline() {
  const { data } = useSWR<OrdersResp>(
    "/api/experiment/compare/orders", fetcher, { refreshInterval: 30_000 },
  );
  const orders = data?.orders ?? [];
  const arms = "ABCDEFGHI".split("");
  // Build per-arm (minute-of-day UTC, arm-index) points. The ts
  // field is a full ISO string "2026-10-19 13:46:12.610764+00:00" -
  // extract HH:MM in UTC. The actual endpoint returns `arm_id`, not
  // the shorter `arm` field, so key off that.
  const perArm: Record<string, { x: number; y: number; count: number }[]> = {};
  for (const a of arms) perArm[a] = [];
  for (const o of orders) {
    const m = /(?:T|\s)(\d{2}):(\d{2}):\d{2}/.exec(o.ts);
    if (!m) continue;
    const minute = parseInt(m[1]) * 60 + parseInt(m[2]);
    const row = perArm[o.arm_id];
    if (!row) continue;
    const idx = arms.indexOf(o.arm_id);
    row.push({ x: minute, y: idx + 1, count: 1 });
  }
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Order flow timeline
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            every order today · arm on Y
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent>
        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            {/* Tight margins + narrow axis widths — Y labels are
                single letters and X labels are HH:MM, so Recharts'
                defaults waste a lot of space on either side. */}
            <LineChart margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
              <CartesianGrid stroke="#22252b" strokeDasharray="3 3" />
              <XAxis type="number" dataKey="x" domain={[13 * 60, 20 * 60]}
                tick={{ fontSize: 10 }} stroke="#64748b"
                height={18}
                tickFormatter={(m) => {
                  const h = Math.floor(m / 60) - 4;  // UTC -> ET
                  return `${String(h).padStart(2, "0")}:${
                    String(m % 60).padStart(2, "0")}`;
                }}
              />
              <YAxis type="number" dataKey="y" domain={[0.5, 9.5]}
                tick={{ fontSize: 10 }} stroke="#64748b"
                width={18}
                tickFormatter={(y) => arms[y - 1] ?? ""}
                ticks={[1,2,3,4,5,6,7,8,9]}
              />
              <Tooltip
                contentStyle={{
                  background: "#0b0d10",
                  border: "1px solid #22252b",
                  fontSize: 12,
                }}
                formatter={(_v, _n, p: any) => {
                  const h = Math.floor(p.payload.x / 60) - 4;
                  const mm = p.payload.x % 60;
                  return [`${arms[p.payload.y - 1]} @ ${h}:${
                    String(mm).padStart(2, "0")} ET`, "order"];
                }}
              />
              {arms.map((a) => (
                <Line key={a} type="monotone" dataKey="y"
                  stroke="none"
                  data={perArm[a]}
                  dot={{ r: 3, fill: armColor(a), stroke: "none" }}
                  isAnimationActive={false}
                  activeDot={false}
                  legendType="none"
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </CardContent>
    </Card>
  );
}

// Fan-out fetcher: calls /api/positions?arm=X for every arm and
// returns a merged {arms: [{arm_id, positions}]} shape. The server-side
// /api/experiment/positions wrapper is currently broken on the running
// dashboard (needs restart to pick up a schema fix); until that's
// safe to restart, we route around it client-side.
async function fetchAllArmPositions(): Promise<PositionsResp> {
  const armIds = "ABCDEFGHI".split("");
  const results = await Promise.all(
    armIds.map(async (armId) => {
      try {
        const r = await fetch(`/api/positions?arm=${armId}`);
        if (!r.ok) return { arm_id: armId, positions: [] };
        const rows = (await r.json()) as PerArmPositionsResp;
        const total = rows.reduce((s, p) => s + (p.market_value ?? 0), 0);
        return {
          arm_id: armId,
          positions: rows.map((p) => ({
            ticker: p.ticker,
            dollars: p.market_value,
            weight_pct: total > 0 ? (p.market_value / total) * 100 : 0,
            unrealized_pl_pct: p.unrealized_pl_pct,
          })),
        };
      } catch {
        return { arm_id: armId, positions: [] };
      }
    }),
  );
  return { arms: results };
}

/** 9xN position grid - rows are arms, columns are tickers held by
 *  ANY arm, cells are the weight % that arm has in that ticker.
 *  Instant "are all arms chasing NVDA?" check. */
export function PositionGridTile() {
  const { data } = useSWR<PositionsResp>(
    "experiment-positions-fanout",
    fetchAllArmPositions,
    { refreshInterval: 30_000 },
  );
  const arms = data?.arms ?? [];
  if (arms.length === 0) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Position grid</CardTitle>
        </CardHeader>
        <CardContent className="text-xs text-muted-foreground">
          loading…
        </CardContent>
      </Card>
    );
  }
  const tickers = Array.from(new Set(
    arms.flatMap((a) => a.positions.map((p) => p.ticker)),
  )).sort();
  const weight = (armId: string, tkr: string): number =>
    arms.find((a) => a.arm_id === armId)?.positions
      .find((p) => p.ticker === tkr)?.weight_pct ?? 0;
  const cellColor = (w: number): string => {
    if (w === 0) return "transparent";
    const t = Math.min(1, w / 30);
    const alpha = (0.15 + 0.65 * t).toFixed(2);
    return `rgba(56, 189, 248, ${alpha})`;
  };
  // Dollar-weighted avg unrealized P/L% per ticker across arms holding it.
  // Weighting by dollars (not equal-weight) means a 1% position in a flat
  // arm doesn't drag down the color on a ticker that's 20% of another arm
  // and up 3%.
  const tickerPnl: Record<string, number> = {};
  for (const t of tickers) {
    let wSum = 0;
    let plwSum = 0;
    for (const a of arms) {
      const p = a.positions.find((x) => x.ticker === t);
      if (!p || !p.dollars) continue;
      wSum += p.dollars;
      plwSum += p.dollars * (p.unrealized_pl_pct ?? 0);
    }
    tickerPnl[t] = wSum > 0 ? plwSum / wSum : 0;
  }
  // Saturates at +/-2% P/L (realistic single-session range for a
  // paper account). Below that threshold the color is a muted tint;
  // above, full green/red. Keeps the header readable on neutral names
  // while making outliers obvious at a glance.
  const tickerColor = (pct: number): string => {
    if (!isFinite(pct) || pct === 0) return "rgb(148, 163, 184)";
    const t = Math.min(1, Math.abs(pct) / 2);
    const alpha = (0.5 + 0.5 * t).toFixed(2);
    return pct > 0
      ? `rgba(52, 211, 153, ${alpha})`
      : `rgba(248, 113, 113, ${alpha})`;
  };
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Position grid
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            weight %, cell darker = larger position; ticker tinted by
            fleet-wide unrealized P/L
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="overflow-x-auto">
        <table className="w-full text-[11px] font-mono">
          <thead>
            <tr>
              <th className="sticky left-0 bg-background pr-2 text-left">
                arm
              </th>
              {tickers.map((t) => {
                const pl = tickerPnl[t] ?? 0;
                const sign = pl >= 0 ? "+" : "";
                return (
                  <th key={t} className="px-1 text-center"
                      style={{ color: tickerColor(pl) }}
                      title={`${t}: ${sign}${pl.toFixed(2)}% (dollar-weighted across arms)`}>
                    {t}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {arms.map((a) => (
              <tr key={a.arm_id} className="border-t border-slate-800">
                <td className="sticky left-0 bg-background pr-2 font-semibold"
                    style={{ color: armColor(a.arm_id) }}>{a.arm_id}</td>
                {tickers.map((t) => {
                  const w = weight(a.arm_id, t);
                  return (
                    <td key={t} className="px-1 text-center"
                        style={{ background: cellColor(w) }}
                        title={`${a.arm_id} ${t}: ${w.toFixed(1)}%`}>
                      {w > 0 ? w.toFixed(0) : ""}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

/** Per-arm LLM cost today. Reads /api/experiment/llm-cost which
 *  parses tick_cost events from the log. */
export function LLMCostTile() {
  const { data } = useSWR<LLMCostResp>(
    "/api/experiment/llm-cost", fetcher, { refreshInterval: 30_000 },
  );
  const perArm = data?.per_arm ?? {};
  const arms = Object.keys(perArm).sort();
  const totalCost = arms.reduce((s, a) => s + (perArm[a].cost_usd ?? 0), 0);
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          LLM cost per arm
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            today · ${totalCost.toFixed(4)} total
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="text-xs">
        <table className="w-full font-mono">
          <thead className="text-[11px] text-muted-foreground">
            <tr>
              <th className="text-left">arm</th>
              <th className="text-right">calls</th>
              <th className="text-right">prompt</th>
              <th className="text-right">cached</th>
              <th className="text-right">compl</th>
              <th className="text-right">$</th>
            </tr>
          </thead>
          <tbody>
            {arms.map((a) => {
              const r = perArm[a];
              const cacheRate = r.prompt_tokens > 0
                ? (r.cached_tokens / r.prompt_tokens) * 100
                : 0;
              return (
                <tr key={a} className="border-t border-slate-800">
                  <td className="py-0.5 font-semibold"
                      style={{ color: armColor(a) }}>{a}</td>
                  <td className="text-right">{r.calls}</td>
                  <td className="text-right">
                    {r.prompt_tokens.toLocaleString()}
                  </td>
                  <td className="text-right text-muted-foreground">
                    {cacheRate.toFixed(0)}%
                  </td>
                  <td className="text-right">
                    {r.completion_tokens.toLocaleString()}
                  </td>
                  <td className="text-right">${r.cost_usd.toFixed(4)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

/** Per-arm regen rate: 10-min buckets today, rendered as a mini
 *  sparkline strip. */
export function RegenRateTile() {
  const { data } = useSWR<RegenRateResp>(
    "/api/experiment/regen-rate", fetcher, { refreshInterval: 30_000 },
  );
  const perArm = data?.per_arm ?? {};
  const arms = Object.keys(perArm).sort();
  const allBuckets = Array.from(new Set(
    arms.flatMap((a) => (perArm[a] ?? []).map(([b]) => b)),
  )).sort();
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Regen rate per arm
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            10-min buckets today
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent>
        <div className="space-y-1">
          {arms.map((a) => {
            const bucketMap = Object.fromEntries(perArm[a] ?? []);
            const series = allBuckets.map((b) => ({ b, v: bucketMap[b] ?? 0 }));
            const total = series.reduce((s, p) => s + p.v, 0);
            return (
              <div key={a} className="flex items-center gap-2">
                <span className="w-4 font-mono text-xs font-semibold"
                      style={{ color: armColor(a) }}>{a}</span>
                <div className="h-6 flex-1">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={series}>
                      <Line type="monotone" dataKey="v"
                        stroke={armColor(a)} strokeWidth={1.25}
                        dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <span className="w-10 text-right font-mono text-xs text-muted-foreground">
                  {total}
                </span>
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}

/** 9x9 Jaccard-overlap heatmap of current holdings. Cell(i, j) =
 *  |A_i intersect A_j| / |A_i union A_j| using TICKERS held. */
export function OverlapHeatmapTile() {
  const { data } = useSWR<PositionsResp>(
    "experiment-positions-fanout",
    fetchAllArmPositions,
    { refreshInterval: 30_000 },
  );
  const arms = data?.arms ?? [];
  const ticks: Record<string, Set<string>> = {};
  for (const a of arms) {
    ticks[a.arm_id] = new Set(a.positions.map((p) => p.ticker));
  }
  const ids = arms.map((a) => a.arm_id).sort();
  const jaccard = (a: string, b: string): number => {
    const A = ticks[a];
    const B = ticks[b];
    if (!A || !B || (A.size === 0 && B.size === 0)) return 0;
    let inter = 0;
    for (const t of A) if (B.has(t)) inter++;
    const uni = A.size + B.size - inter;
    return uni === 0 ? 0 : inter / uni;
  };
  const cellColor = (v: number, same: boolean): string => {
    if (same) return "#1e293b";
    if (v === 0) return "#0b0d10";
    const t = Math.min(1, v);
    return `rgba(56, 189, 248, ${0.15 + 0.75 * t})`;
  };
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Holdings overlap · Jaccard
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            1.0 = identical tickers, 0 = disjoint
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent>
        <table className="font-mono text-[11px]">
          <thead>
            <tr>
              <th />
              {ids.map((id) => (
                <th key={id} className="px-1 text-center"
                    style={{ color: armColor(id) }}>{id}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ids.map((a) => (
              <tr key={a}>
                <td className="pr-1 font-semibold"
                    style={{ color: armColor(a) }}>{a}</td>
                {ids.map((b) => {
                  const v = jaccard(a, b);
                  const same = a === b;
                  return (
                    <td key={b}
                      className="h-6 w-6 border border-slate-900 text-center"
                      style={{
                        background: cellColor(v, same),
                        color: v > 0.5 ? "#0b0d10" : "#94a3b8",
                      }}
                      title={`${a}∩${b}: J=${v.toFixed(2)}`}
                    >
                      {same ? "" : v > 0
                        ? v.toFixed(1).replace(/^0/, "")
                        : ""}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

/** First-trade-of-day leaderboard. Ranks arms by the time of their
 *  first order_submitted event; "none yet" for stuck arms. */
export function FirstTradeLeaderboard() {
  const { data } = useSWR<FirstTradeResp>(
    "/api/experiment/first-trade", fetcher, { refreshInterval: 30_000 },
  );
  const map = data?.first_trade_ts ?? {};
  const allArms = "ABCDEFGHI".split("");
  const sorted = [...allArms].sort((a, b) => {
    const ta = map[a] ?? "99:99:99";
    const tb = map[b] ?? "99:99:99";
    return ta.localeCompare(tb);
  });
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">First trade of day</CardTitle>
      </CardHeader>
      <CardContent>
        <ol className="space-y-1 text-xs font-mono">
          {sorted.map((a, i) => {
            const ts = map[a];
            return (
              <li key={a} className="flex items-center gap-2">
                <span className="w-5 text-right text-muted-foreground">
                  {ts ? i + 1 : "—"}
                </span>
                <span className="w-5 font-semibold"
                      style={{ color: armColor(a) }}>{a}</span>
                <span>
                  {ts ? ts + " UTC" : (
                    <span className="text-muted-foreground">none yet</span>
                  )}
                </span>
              </li>
            );
          })}
        </ol>
      </CardContent>
    </Card>
  );
}

/** Recent orders with the news headline that triggered each. */
export function OrderAttributionTile() {
  const { data } = useSWR<OrderAttrResp>(
    "/api/experiment/order-attribution?limit=20", fetcher,
    { refreshInterval: 20_000 },
  );
  const rows = data?.orders ?? [];
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">
          Order → triggering news
          <span className="ml-2 text-xs font-normal text-muted-foreground">
            last {rows.length} orders
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="text-xs">
        <table className="w-full font-mono">
          <thead className="text-[11px] text-muted-foreground">
            <tr>
              <th className="text-left">time</th>
              <th className="text-left">arm</th>
              <th className="text-left">ticker</th>
              <th className="text-left">triggered by</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={`${r.ts}-${i}`} className="border-t border-slate-800">
                <td className="py-1 pr-2 text-[11px]">{r.ts}</td>
                <td className="pr-2 font-semibold"
                    style={{ color: armColor(r.arm) }}>{r.arm}</td>
                <td className="pr-2">{r.ticker}</td>
                <td className="max-w-md truncate text-muted-foreground">
                  {r.headlines.length > 0
                    ? r.headlines[0]
                    : <span className="italic">no news link</span>}
                </td>
              </tr>
            ))}
            {rows.length === 0 && (
              <tr><td colSpan={4}
                       className="py-2 text-center text-muted-foreground">
                no orders yet today
              </td></tr>
            )}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

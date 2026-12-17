import useSWR from "swr";
import { useMemo, useState } from "react";
import {
  Brush,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  BenchmarkResp,
  CompareEquityResp,
  CompareOrdersResp,
  CompareSummaryResp,
  NewsReactionsResp,
} from "@/lib/api";
import { fetcher } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { decodeHtmlEntities } from "@/lib/htmlEntities";
import { TIMEFRAMES, type Timeframe } from "@/lib/timeframe";
import {
  ArmEquitySparklines,
  GateWaterfallTile,
  LLMCostTile,
  MemoryStrip,
  NewsFeedTile,
  OrderFlowTimeline,
  OverlapHeatmapTile,
  PositionGridTile,
  WhipsawTable,
} from "@/components/ExperimentPanels";
import { armLabel } from "@/lib/armLabels";

// Positional palette for arms in display order (A, B, C, ...). The
// 9-arm features-v1 run needs 9 distinct colors; the previous 5-entry
// array wrapped and gave arms A/F, B/G, C/H, D/I the same color. Keep
// in sync with ARM_COLOR_BY_ID in ExperimentPanels.tsx.
const ARM_COLORS = [
  "#34d399", "#fbbf24", "#a78bfa",
  "#f87171", "#38bdf8", "#fb923c",
  "#22d3ee", "#ec4899", "#a3e635",
];

function fmtUsd(n: number | undefined): string {
  if (n === undefined || Number.isNaN(n)) return "-";
  return `$${n.toLocaleString(undefined, {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
  })}`;
}

type MarkerPayload = {
  side: "buy" | "sell" | "both";
  orders: { ticker: string; side: "buy" | "sell"; qty: number }[];
};

type TooltipItem = {
  dataKey?: string | number;
  name?: string;
  value?: number | string | null;
  color?: string;
  payload?: Partial<MarkerPayload> & { ts?: number };
};

function CompareTooltip({ active, payload, label }: {
  active?: boolean;
  payload?: TooltipItem[];
  label?: number | string;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const lines: { name: string; value: number; color: string }[] = [];
  const markers: { color: string; arm: string; mp: MarkerPayload }[] = [];
  let rowTs: number | undefined;
  for (const p of payload) {
    const row = p.payload as Record<string, unknown> | undefined;
    if (row && typeof row.ts === "number") rowTs = row.ts;
    const key = typeof p.dataKey === "string" ? p.dataKey : "";
    const name = typeof p.name === "string" ? p.name : "";
    // Hard reject any payload entry tied to the ts axis itself. A
    // Recharts quirk can emit a `dataKey="ts"` entry from the XAxis
    // registration, which would otherwise render as a huge number.
    if (key === "ts" || name === "ts") continue;
    // Scatter dataKeys look like "A_marker_y" / "B_marker_y" etc.
    const mMatch = key.match(/^(.+)_marker_y$/);
    if (mMatch && row) {
      const marker = row[`${mMatch[1]}_marker`] as MarkerPayload | null | undefined;
      if (marker && Array.isArray(marker.orders) && marker.orders.length > 0) {
        markers.push({
          color: p.color ?? "#64748b",
          arm: mMatch[1],
          mp: marker,
        });
      }
      continue;
    }
    // Only accept named line entries whose value is a non-giant number
    // (an arm's pct is realistically within [-50, +50]; anything larger
    // is a stray ts leaking through).
    if (typeof p.value === "number" && name && Math.abs(p.value) < 1e6) {
      lines.push({ name, value: p.value, color: p.color ?? "#64748b" });
    }
  }
  if (lines.length === 0 && markers.length === 0) return null;
  const whenMs = typeof rowTs === "number"
    ? rowTs
    : typeof label === "number"
      ? label
      : typeof label === "string" ? Number(label) : undefined;
  return (
    <div className="rounded border border-border/60 bg-background/95 p-2 text-xs shadow-lg min-w-[180px]">
      {whenMs && Number.isFinite(whenMs) ? (
        <div className="mb-1 text-muted-foreground">
          {new Date(whenMs).toLocaleTimeString()}
        </div>
      ) : null}
      {lines.length > 0 && (
        <div className="space-y-0.5">
          {lines.map((h, i) => (
            <div key={`l-${i}`} className="flex items-center gap-2">
              <span className="size-2 rounded-full" style={{ backgroundColor: h.color }} />
              <span className="w-14">{h.name}</span>
              <span className={cn(
                "font-mono tabular-nums",
                h.value > 0 ? "text-success" : h.value < 0 ? "text-danger" : "",
              )}>
                {`${h.value >= 0 ? "+" : ""}${h.value.toFixed(3)}%`}
              </span>
            </div>
          ))}
        </div>
      )}
      {markers.map((m, i) => (
        <div key={`m-${i}`} className="mt-2 border-t border-border/40 pt-1">
          <div className="font-medium" style={{ color: m.color }}>
            arm {m.arm} · {m.mp.orders.length} order{m.mp.orders.length === 1 ? "" : "s"}
          </div>
          {m.mp.orders.map((o, j) => (
            <div key={j} className="flex gap-2 font-mono tabular-nums">
              <span className={o.side === "buy" ? "text-success" : "text-danger"}>
                {o.side === "buy" ? "▲ BUY " : "▼ SELL"}
              </span>
              <span>{o.ticker}</span>
              <span className="text-muted-foreground">× {o.qty.toFixed(2)}</span>
            </div>
          ))}
        </div>
      ))}
    </div>
  );
}

type PerArmSortKey =
  | "arm_id" | "equity" | "delta_dollars" | "delta_pct" | "delta_vs_spy"
  | "delta_vs_spy_overnight"
  | "cash_pct" | "positions_count" | "n_orders" | "turnover"
  | "regen_cost_last5_avg" | "cache_hit_pct";

function PerArmSummaryCard({
  summary, spyPct, overnightPct,
}: {
  summary: CompareSummaryResp | undefined;
  spyPct: number | null;
  overnightPct: number | null;
}) {
  // Click a header to sort by that column: first click descending,
  // second click ascending, third click same column keeps the toggle.
  // Default: equity descending, so the top row is the leading arm.
  const [sortKey, setSortKey] = useState<PerArmSortKey>("equity");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const toggleSort = (k: PerArmSortKey) => {
    if (k === sortKey) setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    else { setSortKey(k); setSortDir("desc"); }
  };
  const getSortVal = (row: typeof summary extends { arms: infer A } ? A : never[number],
                      key: PerArmSortKey): number | string | undefined => {
    const r = row as Record<string, unknown>;
    if (key === "delta_vs_spy") {
      const dp = r.delta_pct as number | undefined;
      return dp === undefined || spyPct === null ? undefined : dp - spyPct;
    }
    if (key === "delta_vs_spy_overnight") {
      const dp = r.delta_pct as number | undefined;
      return dp === undefined || overnightPct === null
        ? undefined : dp - overnightPct;
    }
    return r[key] as number | string | undefined;
  };
  const rows = [...(summary?.arms ?? [])];
  rows.sort((a, b) => {
    const av = getSortVal(a as never, sortKey);
    const bv = getSortVal(b as never, sortKey);
    // Push undefineds to the bottom regardless of direction - leading
    // dashes above sorted numbers would be misleading.
    if (av === undefined && bv === undefined) return 0;
    if (av === undefined) return 1;
    if (bv === undefined) return -1;
    if (typeof av === "number" && typeof bv === "number") {
      return sortDir === "desc" ? bv - av : av - bv;
    }
    const as = String(av), bs = String(bv);
    return sortDir === "desc" ? bs.localeCompare(as) : as.localeCompare(bs);
  });
  const Header = ({ k, label, align, title }: {
    k: PerArmSortKey; label: string; align: "left" | "right"; title?: string;
  }) => {
    const active = sortKey === k;
    const arrow = !active ? "" : sortDir === "desc" ? " ▼" : " ▲";
    return (
      <th
        className={cn(
          "cursor-pointer select-none py-2 hover:text-foreground",
          align === "left" ? "text-left" : "text-right",
          active ? "text-foreground" : "",
        )}
        onClick={() => toggleSort(k)}
        title={title}
      >
        {label}{arrow}
      </th>
    );
  };
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-sm">Per-arm summary</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full text-sm [&_th]:px-3 [&_th]:whitespace-nowrap [&_td]:px-3 [&_th:first-child]:pl-0 [&_td:first-child]:pl-0 [&_th:last-child]:pr-0 [&_td:last-child]:pr-0">
            <thead className="text-xs uppercase text-muted-foreground">
              <tr className="border-b border-border/60">
                <Header k="arm_id" label="arm" align="left" />
                <Header k="equity" label="equity" align="right" />
                <Header k="delta_dollars" label="Δ $" align="right" />
                <Header k="delta_pct" label="Δ %" align="right" />
                <Header
                  k="delta_vs_spy" label="Δ vs SPY" align="right"
                  title={spyPct !== null
                    ? `SPY today: ${spyPct >= 0 ? "+" : ""}${spyPct.toFixed(3)}%`
                    : "SPY benchmark pending"}
                />
                <Header
                  k="delta_vs_spy_overnight" label="Δ vs O/N" align="right"
                  title={overnightPct !== null
                    ? `SPY overnight (close->open), cumulative in-window: ${overnightPct >= 0 ? "+" : ""}${overnightPct.toFixed(3)}%`
                    : "SPY overnight baseline pending"}
                />
                <Header k="cash_pct" label="cash %" align="right" />
                <Header k="positions_count" label="pos" align="right" />
                <Header k="n_orders" label="orders" align="right" />
                <Header k="turnover" label="turnover $" align="right" />
                <Header k="regen_cost_last5_avg" label="regen $ (5-avg)" align="right" />
                <Header k="cache_hit_pct" label="cache %" align="right" />
                <th className="py-2 text-left">held</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const dPos = row.delta_dollars !== undefined && row.delta_dollars >= 0;
                const lbl = armLabel(row.arm_id);
                // Color-dot indexed by arm letter (A=0, B=1, ...) so
                // the dot stays bound to the arm regardless of sort
                // position. Before sort was wired, `i` from map was
                // the arm position too; after sort, we need the
                // canonical arm index.
                const armIdx = row.arm_id.charCodeAt(0)
                  - "A".charCodeAt(0);
                return (
                  <tr key={row.arm_id} className="border-b border-border/40">
                    <td className="py-2 font-medium" title={lbl.label}>
                      <div className="flex items-center gap-2">
                        <span
                          className="inline-block size-2 rounded-full"
                          style={{ backgroundColor: ARM_COLORS[armIdx % ARM_COLORS.length] }}
                        />
                        <span>{row.arm_id}</span>
                        <span className="whitespace-nowrap text-[11px] font-normal text-muted-foreground">
                          {lbl.feature}
                        </span>
                      </div>
                    </td>
                    <td className="py-2 text-right tabular-nums">{fmtUsd(row.equity)}</td>
                    <td className={cn(
                      "py-2 text-right tabular-nums",
                      row.delta_dollars === undefined ? "text-muted-foreground"
                        : dPos ? "text-success" : "text-danger",
                    )}>
                      {row.delta_dollars === undefined ? "-"
                        : `${dPos ? "+" : ""}${fmtUsd(row.delta_dollars)}`}
                    </td>
                    <td className={cn(
                      "py-2 text-right tabular-nums",
                      row.delta_pct === undefined ? "text-muted-foreground"
                        : dPos ? "text-success" : "text-danger",
                    )}>
                      {row.delta_pct === undefined ? "-"
                        : `${dPos ? "+" : ""}${row.delta_pct.toFixed(3)}%`}
                    </td>
                    <td className={cn(
                      "py-2 text-right tabular-nums",
                      row.delta_pct === undefined || spyPct === null
                        ? "text-muted-foreground"
                        : (row.delta_pct - spyPct) >= 0 ? "text-success" : "text-danger",
                    )}>
                      {row.delta_pct === undefined || spyPct === null ? "-"
                        : `${(row.delta_pct - spyPct) >= 0 ? "+" : ""}${(row.delta_pct - spyPct).toFixed(3)}%`}
                    </td>
                    <td className={cn(
                      "py-2 text-right tabular-nums",
                      row.delta_pct === undefined || overnightPct === null
                        ? "text-muted-foreground"
                        : (row.delta_pct - overnightPct) >= 0 ? "text-success" : "text-danger",
                    )}>
                      {row.delta_pct === undefined || overnightPct === null ? "-"
                        : `${(row.delta_pct - overnightPct) >= 0 ? "+" : ""}${(row.delta_pct - overnightPct).toFixed(3)}%`}
                    </td>
                    <td className="py-2 text-right tabular-nums">
                      {row.cash_pct === undefined ? "-" : `${row.cash_pct.toFixed(1)}%`}
                    </td>
                    <td className="py-2 text-right tabular-nums">{row.positions_count ?? 0}</td>
                    <td className="py-2 text-right tabular-nums">{row.n_orders ?? 0}</td>
                    <td className="py-2 text-right tabular-nums">{fmtUsd(row.turnover)}</td>
                    <td
                      className="py-2 text-right tabular-nums text-muted-foreground"
                      title={row.ticks !== undefined
                        ? `total $${(row.regen_cost_total ?? 0).toFixed(4)} over ${row.ticks} ticks`
                        : "no tick_cost data yet"}
                    >
                      {row.regen_cost_last5_avg === undefined ? "-"
                        : `$${row.regen_cost_last5_avg.toFixed(4)}`}
                    </td>
                    <td className="py-2 text-right tabular-nums text-muted-foreground">
                      {row.cache_hit_pct === undefined ? "-" : `${row.cache_hit_pct.toFixed(1)}%`}
                    </td>
                    <td className="py-2 text-xs">
                      <div className="flex flex-wrap gap-1">
                        {(row.positions ?? []).map((p) => (
                          <span
                            key={p.ticker}
                            className={cn(
                              "rounded bg-muted/50 px-1.5 py-0.5 font-medium tabular-nums",
                              p.unrealized_pl_pct >= 0 ? "text-success" : "text-danger",
                            )}
                            title={`${p.ticker}: ${fmtUsd(p.market_value)} (${p.unrealized_pl_pct >= 0 ? "+" : ""}${p.unrealized_pl_pct.toFixed(2)}%)`}
                          >
                            {p.ticker}
                          </span>
                        ))}
                        {(row.positions ?? []).length === 0 ? (
                          <span className="text-muted-foreground">-</span>
                        ) : null}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {(summary?.arms ?? []).length === 0 ? (
            <p className="py-8 text-center text-sm text-muted-foreground">
              No arm data yet — waiting for the first snapshot from each arm.
            </p>
          ) : null}
        </div>
      </CardContent>
    </Card>
  );
}

export function ExperimentCompare({ timeframe }: { timeframe: Timeframe }) {
  const tf = TIMEFRAMES[timeframe];
  const { data: summary } = useSWR<CompareSummaryResp>(
    `/api/experiment/compare/summary?period=${tf.period}`,
    fetcher,
    // 20s: each poll fires 3 arms x ~4 Alpaca calls = 12 requests.
    // At 10s we tripped rate limits during live session. 20s stays
    // well under and still feels live for a compare view.
    { refreshInterval: 20_000 },
  );
  const { data: equity } = useSWR<CompareEquityResp>(
    `/api/experiment/compare/equity?period=${tf.period}`,
    fetcher,
    { refreshInterval: 15_000 },
  );
  const { data: reactions } = useSWR<NewsReactionsResp>(
    "/api/experiment/compare/news-reactions?limit=200&window_sec=86400&scan_limit=50000",
    fetcher,
    { refreshInterval: 15_000 },
  );
  const { data: ordersResp } = useSWR<CompareOrdersResp>(
    "/api/experiment/compare/orders",
    fetcher,
    { refreshInterval: 20_000 },
  );
  const { data: overnightResp } = useSWR<BenchmarkResp>(
    `/api/experiment/compare/overnight?symbol=SPY&period=${tf.period}`,
    fetcher,
    { refreshInterval: 60_000 },
  );
  const { data: benchResp } = useSWR<BenchmarkResp>(
    `/api/experiment/compare/benchmark?symbol=SPY&period=${tf.period}`,
    fetcher,
    { refreshInterval: 30_000 },
  );

  // Map arm_id -> current live equity from summary. Used to append a
  // "now" tick to each arm's series so the line renders even with only
  // one persisted snapshot (typical for the first few minutes after a
  // session start).
  const liveByArm = useMemo(() => {
    const m: Record<string, { equity: number; open: number | null }> = {};
    for (const r of summary?.arms ?? []) {
      if (r.equity !== undefined) {
        m[r.arm_id] = {
          equity: r.equity,
          open: r.opening_equity ?? null,
        };
      }
    }
    return m;
  }, [summary]);

  const armIds = equity?.arms.map((a) => a.arm_id) ?? [];

  // Brush zoom range. Null = full window. onChange reads ts values
  // at the picked chartData indices and sets them as the explicit
  // XAxis domain; without this plumbing Brush on a type="number"
  // axis renders but doesn't actually zoom.
  const [zoomRange, setZoomRange] = useState<[number, number] | null>(null);

  // Unified chart data: one row per unique ts (equity snapshot OR
  // order bucket), with per-arm pct values AND per-arm marker fields
  // on the SAME row. Keeping Line and Scatter on one `data` array
  // fixes a Recharts quirk where Scatter with its own `data` prop
  // can drift from Line's x-axis indexing - which was causing
  // markers to visually snap to the latest chartData row's ts
  // regardless of their actual order time.
  const chartData = useMemo(() => {
    if (!equity || equity.arms.length === 0) return [];
    const now = Date.now();
    type ArmSeries = { ts: number; pct: number }[];
    type OrderItem = { ticker: string; side: "buy" | "sell"; qty: number };
    type MarkerBucket = { side: "buy" | "sell" | "both"; orders: OrderItem[] };

    const perArmNormalized: Record<string, ArmSeries> = {};
    for (const arm of equity.arms) {
      const live = liveByArm[arm.arm_id];
      const baseline =
        live?.open ?? (arm.points.length > 0 ? arm.points[0].equity : null);
      if (baseline === null || baseline <= 0) {
        perArmNormalized[arm.arm_id] = [];
        continue;
      }
      const series: ArmSeries = arm.points.map((p) => ({
        ts: new Date(p.ts).getTime(),
        pct: (p.equity / baseline - 1) * 100,
      }));
      if (live) {
        const last = series[series.length - 1];
        const livePct = (live.equity / baseline - 1) * 100;
        if (!last || now - last.ts > 5000) {
          series.push({ ts: now, pct: livePct });
        }
      }
      perArmNormalized[arm.arm_id] = series;
    }

    // Bucket orders by (arm, 2s window). One regen fires N orders
    // in ~100ms, so bucket them into a single marker.
    const BUCKET_MS = 2000;
    const markersByArm: Record<string, Record<number, MarkerBucket>> = {};
    if (ordersResp) {
      for (const o of ordersResp.orders) {
        const ots = new Date(o.ts).getTime();
        const bts = Math.round(ots / BUCKET_MS) * BUCKET_MS;
        const map = (markersByArm[o.arm_id] ||= {});
        const b = map[bts];
        if (b) {
          b.orders.push({ ticker: o.ticker, side: o.side, qty: o.qty });
          if (b.side !== o.side) b.side = "both";
        } else {
          map[bts] = {
            side: o.side,
            orders: [{ ticker: o.ticker, side: o.side, qty: o.qty }],
          };
        }
      }
    }

    // SPY benchmark as a sorted series for last-value interpolation
    // at each chartData row's ts. Rendered as a dashed line later.
    const spySeries: { ts: number; pct: number }[] = (benchResp?.points ?? [])
      .map((p) => ({ ts: new Date(p.ts).getTime(), pct: p.pct }))
      .sort((a, b) => a.ts - b.ts);

    // Overnight-only SPY (close-to-open accumulation), after
    // Cliff/Cooper/Gulen 2008. A mechanical MOC->MOO cycle the arms
    // should at least beat.
    const overnightSeries: { ts: number; pct: number }[] =
      (overnightResp?.points ?? [])
        .map((p) => ({ ts: new Date(p.ts).getTime(), pct: p.pct }))
        .sort((a, b) => a.ts - b.ts);

    const allTs = Array.from(new Set([
      ...Object.values(perArmNormalized).flatMap((s) => s.map((p) => p.ts)),
      ...Object.values(markersByArm).flatMap((m) => Object.keys(m).map(Number)),
      now,
    ])).sort((a, b) => a - b);

    return allTs.map((ts) => {
      const row: Record<string, number | string | MarkerBucket | null> = { ts };
      for (const [armId, series] of Object.entries(perArmNormalized)) {
        let val: number | null = null;
        for (const p of series) {
          if (p.ts <= ts) val = p.pct;
          else break;
        }
        row[armId] = val;
        const marker = markersByArm[armId]?.[ts];
        // Marker Y is this arm's pct AT this ts (so the marker sits
        // on the line). Null when no order for this arm at this ts.
        row[`${armId}_marker_y`] = marker && val !== null ? val : null;
        row[`${armId}_marker`] = marker ?? null;
      }
      let spy: number | null = null;
      for (const p of spySeries) {
        if (p.ts <= ts) spy = p.pct;
        else break;
      }
      row.SPY = spy;
      let overnight: number | null = null;
      for (const p of overnightSeries) {
        if (p.ts <= ts) overnight = p.pct;
        else break;
      }
      row.SPY_OVERNIGHT = overnight;
      return row;
    });
  }, [equity, liveByArm, ordersResp, benchResp, overnightResp]);

  return (
    <div className="space-y-4">
      <PerArmSummaryCard
        summary={summary}
        spyPct={(() => {
          const pts = benchResp?.points ?? [];
          return pts.length > 0 ? pts[pts.length - 1].pct : null;
        })()}
        overnightPct={(() => {
          const pts = overnightResp?.points ?? [];
          return pts.length > 0 ? pts[pts.length - 1].pct : null;
        })()}
      />
      <Card>
        <CardHeader>
          <CardTitle className="text-sm flex items-center justify-between gap-4">
            <span>
              Experiment comparison
              {summary ? (
                <span className="ml-2 text-xs font-normal text-muted-foreground">
                  {summary.experiment} · {summary.arms.length} arms
                </span>
              ) : null}
            </span>
            {zoomRange ? (
              <button
                type="button"
                onClick={() => setZoomRange(null)}
                className="text-xs font-normal text-primary hover:underline"
              >
                reset zoom
              </button>
            ) : null}
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-[380px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData}>
                <CartesianGrid stroke="#22252b" strokeDasharray="3 3" />
                <XAxis
                  dataKey="ts"
                  type="number"
                  allowDataOverflow
                  domain={zoomRange ?? ["auto", "auto"]}
                  scale="time"
                  tickFormatter={(t) =>
                    new Date(t as number).toLocaleTimeString([], {
                      hour: "2-digit", minute: "2-digit",
                    })
                  }
                  stroke="#64748b"
                  fontSize={11}
                />
                <YAxis
                  tickFormatter={(v) => `${(v as number).toFixed(2)}%`}
                  stroke="#64748b"
                  fontSize={11}
                  domain={["auto", "auto"]}
                />
                <Tooltip
                  content={<CompareTooltip />}
                  cursor={{ stroke: "#64748b", strokeDasharray: "3 3", strokeWidth: 1 }}
                  wrapperStyle={{ outline: "none" }}
                  isAnimationActive={false}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Brush
                  dataKey="ts"
                  height={22}
                  travellerWidth={8}
                  stroke="#64748b"
                  fill="#0b0d10"
                  tickFormatter={(t) =>
                    new Date(t as number).toLocaleTimeString([], {
                      hour: "2-digit", minute: "2-digit",
                    })
                  }
                  onChange={(range: { startIndex?: number; endIndex?: number }) => {
                    if (range.startIndex === undefined
                        || range.endIndex === undefined
                        || chartData.length === 0) return;
                    const sIdx = Math.max(0, Math.min(range.startIndex, chartData.length - 1));
                    const eIdx = Math.max(0, Math.min(range.endIndex, chartData.length - 1));
                    const s = chartData[sIdx]?.ts;
                    const e = chartData[eIdx]?.ts;
                    if (typeof s === "number" && typeof e === "number"
                        && s < e && (sIdx > 0 || eIdx < chartData.length - 1)) {
                      setZoomRange([s, e]);
                    } else {
                      setZoomRange(null);
                    }
                  }}
                />
                {armIds.map((id, i) => (
                  <Line
                    key={id}
                    type="monotone"
                    dataKey={id}
                    stroke={ARM_COLORS[i % ARM_COLORS.length]}
                    strokeWidth={2}
                    dot={false}
                    connectNulls
                    name={`arm ${id}`}
                  />
                ))}
                <Line
                  type="monotone"
                  dataKey="SPY"
                  stroke="#94a3b8"
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                  dot={false}
                  connectNulls
                  name="SPY"
                  isAnimationActive={false}
                />
                <Line
                  type="stepAfter"
                  dataKey="SPY_OVERNIGHT"
                  stroke="#f59e0b"
                  strokeWidth={1.25}
                  strokeDasharray="2 4"
                  dot={false}
                  connectNulls
                  name="SPY overnight only"
                  isAnimationActive={false}
                />
                {armIds.map((id, i) => {
                  const color = ARM_COLORS[i % ARM_COLORS.length];
                  return (
                    <Scatter
                      key={`sc-${id}`}
                      dataKey={`${id}_marker_y`}
                      fill={color}
                      stroke={color}
                      name={`${id} orders`}
                      legendType="none"
                      isAnimationActive={false}
                      shape={(props: {
                        cx?: number; cy?: number;
                        payload?: Record<string, unknown>;
                      }) => {
                        const { cx = 0, cy = 0, payload } = props;
                        const marker = payload?.[`${id}_marker`] as
                          { side: "buy" | "sell" | "both" } | null | undefined;
                        if (!marker) return <g />;
                        const side = marker.side;
                        const r = 5;
                        if (side === "both") {
                          const d = `M${cx},${cy - r} L${cx + r},${cy} L${cx},${cy + r} L${cx - r},${cy} Z`;
                          return <path d={d} fill={color} stroke={color} strokeWidth={1} />;
                        }
                        const buy = side === "buy";
                        const d = buy
                          ? `M${cx},${cy - r} L${cx + r},${cy + r} L${cx - r},${cy + r} Z`
                          : `M${cx},${cy + r} L${cx + r},${cy - r} L${cx - r},${cy - r} Z`;
                        return <path d={d} fill={color} stroke={color} strokeWidth={1} />;
                      }}
                    />
                  );
                })}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">
            % change from each arm's session-open baseline. Markers:
            <span className="mx-1 font-mono">▲</span>buy,
            <span className="mx-1 font-mono">▼</span>sell,
            <span className="mx-1 font-mono">◆</span>mixed. Hover for
            ticker × qty. Drag the handles on the slider below to zoom
            into any window of the session.
          </p>
        </CardContent>
      </Card>

      {/* Overview tiles (ArmsTrading / SpendCaps / JevCache / SignalCache)
          live in ExperimentHeaderStrip, not here. */}

      {/* Fleet-shape row: sparklines + overlap + LLM cost side-by-side. */}
      <div className="grid gap-4 lg:grid-cols-[1fr_auto_1fr]">
        <ArmEquitySparklines />
        <OverlapHeatmapTile />
        <LLMCostTile />
      </div>

      <PositionGridTile />

      {/* Pipeline row: where news dies / when orders fire / memory. */}
      <div className="grid gap-4 lg:grid-cols-3">
        <GateWaterfallTile />
        <OrderFlowTimeline />
        <MemoryStrip />
      </div>

      <NewsFeedTile />

      {/* Diagnostics. */}
      <WhipsawTable />

      <Card>
        <CardHeader>
          <CardTitle className="text-sm">
            News reactions
            {reactions?.news_reactions ? (
              <span className="ml-2 text-xs font-normal text-muted-foreground">
                last {reactions.news_reactions.length} · reactivity window
                today
              </span>
            ) : null}
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="max-h-[420px] overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-card text-[10px] uppercase text-muted-foreground">
                <tr className="border-b border-border/60">
                  <th className="py-2 text-left">time</th>
                  <th className="py-2 text-left">ticker</th>
                  <th className="py-2 text-left">headline</th>
                  {armIds.map((id) => (
                    <th key={id} className="py-2 text-center">
                      {id}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(reactions?.news_reactions ?? [])
                  .filter((row) =>
                    // Hide rows where every arm was either "no reaction"
                    // or "skip" — those add noise without showing any
                    // divergence. Only rows with at least one real regen
                    // (with orders) are worth surfacing.
                    Object.values(row.per_arm).some(
                      (r) => r?.reacted === "regen" || r?.reacted === "orders",
                    ),
                  )
                  .map((row) => (
                  <tr
                    key={`${row.ts}-${row.ticker ?? ""}`}
                    className="border-b border-border/40"
                  >
                    <td className="py-1.5 pr-2 text-muted-foreground tabular-nums">
                      {new Date(row.ts).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                      })}
                    </td>
                    <td className="py-1.5 pr-2 font-medium">
                      {row.ticker ?? "-"}
                    </td>
                    <td
                      className="max-w-[380px] truncate py-1.5 pr-2 text-muted-foreground"
                      title={decodeHtmlEntities(row.headline ?? "")}
                    >
                      {decodeHtmlEntities(row.headline ?? "")}
                    </td>
                    {armIds.map((id) => {
                      const r = row.per_arm[id];
                      if (!r || r.reacted === "none") {
                        return (
                          <td
                            key={id}
                            className="py-1.5 text-center text-muted-foreground/50"
                            title="no reaction within 5 min"
                          >
                            —
                          </td>
                        );
                      }
                      if (r.reacted === "skip") {
                        return (
                          <td key={id} className="py-1.5 text-center">
                            <span
                              className="rounded bg-muted/40 px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground"
                              title={`${r.kind} in ${r.seconds}s`}
                            >
                              skip
                            </span>
                          </td>
                        );
                      }
                      // regen or orders — show the actual trades.
                      const orders = r.orders ?? [];
                      const regen = r.regen;
                      const hoverTitle = regen
                        ? `regen #${regen.rec_id} in ${regen.seconds}s · ${regen.trigger ?? "?"} · ${regen.targets_count} targets · cash ${regen.cash_pct ?? "?"}%`
                        : "orders within 5 min (no matching regen)";
                      return (
                        <td key={id} className="py-1.5 px-1 align-top">
                          <div
                            className="flex flex-col items-center gap-0.5"
                            title={hoverTitle}
                          >
                            {orders.length === 0 ? (
                              <span className="rounded bg-primary/10 px-1.5 py-0.5 text-[10px] font-medium text-primary/80 ring-1 ring-primary/20">
                                regen · no trade
                              </span>
                            ) : (
                              orders.map((o, i) => {
                                const isBuy = o.side === "buy";
                                return (
                                  <span
                                    key={`${o.ticker}-${o.side}-${i}`}
                                    className={cn(
                                      "flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium tabular-nums",
                                      isBuy
                                        ? "bg-success/15 text-success ring-1 ring-success/30"
                                        : "bg-danger/15 text-danger ring-1 ring-danger/30",
                                    )}
                                  >
                                    <span>{isBuy ? "↑" : "↓"}</span>
                                    <span>{o.ticker}</span>
                                    <span className="opacity-70">
                                      {o.qty.toFixed(2)}
                                    </span>
                                  </span>
                                );
                              })
                            )}
                            {regen ? (
                              <span className="text-[9px] text-muted-foreground/70 tabular-nums">
                                {regen.seconds < 60
                                  ? `${regen.seconds.toFixed(0)}s`
                                  : `${(regen.seconds / 60).toFixed(1)}m`}
                              </span>
                            ) : null}
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            {(reactions?.news_reactions ?? []).length === 0 ? (
              <p className="py-8 text-center text-sm text-muted-foreground">
                Waiting for news events + arm reactions.
              </p>
            ) : null}
          </div>
          <p className="mt-2 text-xs text-muted-foreground">
            Each cell shows what the arm actually did in the 5 min after
            the news: ↑ green = buy, ↓ red = sell, with ticker + share
            qty. "regen · no trade" = model re-thought but held. "skip"
            = classified non-material. "—" = no reaction. Hover for
            regen id / trigger / cash%.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}

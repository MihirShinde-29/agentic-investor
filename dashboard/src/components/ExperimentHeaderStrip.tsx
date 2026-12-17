import useSWR from "swr";
import { Database, Gauge, Receipt, Users, Zap } from "lucide-react";
import { fetcher } from "@/lib/api";
import type { JevLatencyResp } from "@/lib/api";
import { cn } from "@/lib/utils";

type LlmCostResp = {
  date: string;
  providers: Record<string, {
    calls: number; cost_usd: number;
    prompt_tokens: number; completion_tokens: number;
  }>;
  total_usd: number;
};

// First-paint fallbacks. Live caps come from /api/experiment/status
// (xai_cap_usd / ensemble_cap_usd), served from flags.py; these only
// show up during the initial SWR hydrate or against an older server
// build that omits those fields.
const XAI_CAP_FALLBACK = 20.0;
const ENSEMBLE_CAP_FALLBACK = 20.0;

type StatusResp = {
  arms: {
    arm_id: string;
    n_snapshots_today: number;
    n_orders_today: number;
  }[];
  cache_counts: {
    xai_spend_usd: number;
    ensemble_spend_usd: number;
    xai_cap_usd?: number;
    ensemble_cap_usd?: number;
    pead_today?: number;
    correlation_today?: number;
    regime_fred_today?: number;
    fundamentals_today?: number;
    social_today?: number;
  };
};
type JevCacheResp = { hits: number; stores: number; hit_rate_pct: number };

function Tile({
  label, value, hint, inlineHint, icon: Icon, accent = "text-foreground",
}: {
  label: string;
  value: string;
  hint?: string;
  inlineHint?: React.ReactNode;
  icon: React.ComponentType<{ className?: string }>;
  accent?: string;
}) {
  return (
    <div className="flex items-center gap-3 rounded-lg border border-border/40 bg-card/60 px-3 py-2.5">
      <div className="grid size-9 place-items-center rounded-md bg-muted/40 text-muted-foreground">
        <Icon className="size-4" />
      </div>
      <div className="min-w-0">
        <div className="text-[10px] uppercase tracking-wider text-muted-foreground">
          {label}
        </div>
        <div className="flex min-w-0 items-baseline gap-2">
          <div className={cn("text-sm font-semibold tabular", accent)}>{value}</div>
          {inlineHint && (
            <div className="truncate text-[11px] tabular text-muted-foreground">
              {inlineHint}
            </div>
          )}
        </div>
        {hint && (
          <div className="truncate text-[10px] tabular text-muted-foreground">
            {hint}
          </div>
        )}
      </div>
    </div>
  );
}

/** Compact strip of experiment-wide status tiles for the compare view.
 *  Mirrors HeaderStrip's shape but reads the experiment-level endpoints
 *  (status / jev-cache) instead of the single-arm /api/portfolio. */
export function ExperimentHeaderStrip() {
  const { data: status } = useSWR<StatusResp>(
    "/api/experiment/status", fetcher, { refreshInterval: 15_000 },
  );
  const { data: jev } = useSWR<JevCacheResp>(
    "/api/experiment/jev-cache", fetcher, { refreshInterval: 15_000 },
  );
  const { data: lat } = useSWR<JevLatencyResp>(
    "/api/experiment/jev-latency?limit=400",
    fetcher, { refreshInterval: 60_000 },
  );
  const { data: llmCost } = useSWR<LlmCostResp>(
    "/api/experiment/llm-cost/providers",
    fetcher, { refreshInterval: 30_000 },
  );

  const arms = status?.arms ?? [];
  const total = arms.length;
  const trading = arms.filter((a) => a.n_orders_today > 0);
  const quietIds = arms
    .filter((a) => a.n_orders_today === 0)
    .map((a) => a.arm_id).join("");

  const xai = status?.cache_counts?.xai_spend_usd ?? 0;
  const ens = status?.cache_counts?.ensemble_spend_usd ?? 0;
  const xaiCap = status?.cache_counts?.xai_cap_usd ?? XAI_CAP_FALLBACK;
  const ensCap = status?.cache_counts?.ensemble_cap_usd ?? ENSEMBLE_CAP_FALLBACK;
  const xaiPct = (xai / xaiCap) * 100;
  const ensPct = (ens / ensCap) * 100;
  const capAccent = (pct: number) =>
    pct >= 95 ? "text-danger"
      : pct >= 80 ? "text-amber-300"
      : "text-foreground";
  const worstCapPct = Math.max(xaiPct, ensPct);

  const jevHits = jev?.hits ?? 0;
  const jevStores = jev?.stores ?? 0;
  const jevRate = jev?.hit_rate_pct ?? 0;

  // p95 of per-headline ms_max over today's Jev calls; shows the
  // tail-latency shape as one number instead of a sparkline.
  const jevMs = (lat?.jev ?? []).map((r) => r.ms_max).sort((a, b) => a - b);
  const p95 = jevMs.length > 0
    ? jevMs[Math.min(jevMs.length - 1, Math.floor(jevMs.length * 0.95))]
    : 0;
  const pMax = jevMs.length > 0 ? jevMs[jevMs.length - 1] : 0;
  const latAccent = p95 >= 1000 ? "text-danger"
    : p95 >= 500 ? "text-amber-300"
    : "text-foreground";

  const cc: NonNullable<StatusResp["cache_counts"]> =
    status?.cache_counts ?? {
      xai_spend_usd: 0, ensemble_spend_usd: 0,
    };
  const signalTotal = (cc.pead_today ?? 0)
    + (cc.correlation_today ?? 0)
    + (cc.regime_fred_today ?? 0)
    + (cc.fundamentals_today ?? 0)
    + (cc.social_today ?? 0);

  const oai = llmCost?.providers.openai.cost_usd ?? 0;
  const ant = llmCost?.providers.anthropic.cost_usd ?? 0;
  const xaiLlm = llmCost?.providers.xai.cost_usd ?? 0;
  const llmTotal = llmCost?.total_usd ?? 0;

  return (
    <div className="grid grid-cols-2 gap-2.5 md:grid-cols-3 xl:grid-cols-5">
      <Tile
        icon={Users}
        label="Arms trading today"
        value={`${trading.length} / ${total}`}
        hint={
          quietIds
            ? `no trades: ${quietIds.split("").join(" ")}`
            : "all arms firing"
        }
        accent={trading.length === total ? "text-success"
          : trading.length === 0 ? "text-danger"
          : "text-foreground"}
      />
      <Tile
        icon={Zap}
        label="Jev cache hit"
        value={`${jevRate.toFixed(0)}%`}
        hint={`${jevHits} hits · ${jevStores} stores`}
        accent={jevRate >= 30 ? "text-success" : "text-foreground"}
      />
      <Tile
        icon={Gauge}
        label="Gate p95"
        value={jevMs.length > 0 ? `${Math.round(p95)}ms` : "—"}
        hint={jevMs.length > 0
          ? `n=${jevMs.length} · max ${Math.round(pMax)}ms`
          : "no gate calls yet"}
        accent={latAccent}
      />
      <Tile
        icon={Database}
        label="Signal cache files"
        value={signalTotal.toString()}
        hint={
          `pead ${cc.pead_today ?? 0} · corr ${cc.correlation_today ?? 0}`
          + ` · regime ${cc.regime_fred_today ?? 0}`
          + ` · fund ${cc.fundamentals_today ?? 0}`
          + ` · soc ${cc.social_today ?? 0}`
        }
      />
      <Tile
        icon={Receipt}
        label="LLM $ today"
        value={llmCost ? `$${llmTotal.toFixed(2)}` : "—"}
        inlineHint={llmCost ? (
          <>
            <span style={{ color: "#10a37f" }}>oai</span>{" "}
            ${oai.toFixed(2)}{"  "}
            <span style={{ color: "#d97757" }}>ant</span>{" "}
            ${ant.toFixed(2)}{"  "}
            <span style={{ color: "#1d9bf0" }}>xai</span>{" "}
            ${xaiLlm.toFixed(2)}
          </>
        ) : undefined}
        accent={capAccent(worstCapPct)}
      />
    </div>
  );
}

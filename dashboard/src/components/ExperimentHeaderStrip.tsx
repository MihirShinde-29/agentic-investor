import useSWR from "swr";
import { Database, DollarSign, Users, Zap } from "lucide-react";
import { fetcher } from "@/lib/api";
import { cn } from "@/lib/utils";

// Daily caps live in `src/agentic_investor/flags.py`. Mirror the
// defaults; bump these if the flags change.
const XAI_CAP_USD = 2.0;
const ENSEMBLE_CAP_USD = 10.0;

type StatusResp = {
  arms: {
    arm_id: string;
    n_snapshots_today: number;
    n_orders_today: number;
  }[];
  cache_counts: {
    xai_spend_usd: number;
    ensemble_spend_usd: number;
    pead_today?: number;
    correlation_today?: number;
    regime_fred_today?: number;
    fundamentals_today?: number;
    social_today?: number;
  };
};
type JevCacheResp = { hits: number; stores: number; hit_rate_pct: number };

function Tile({
  label, value, hint, icon: Icon, accent = "text-foreground",
}: {
  label: string;
  value: string;
  hint?: string;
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
        <div className={cn("text-sm font-semibold tabular", accent)}>{value}</div>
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

  const arms = status?.arms ?? [];
  const total = arms.length;
  const trading = arms.filter((a) => a.n_orders_today > 0);
  const quietIds = arms
    .filter((a) => a.n_orders_today === 0)
    .map((a) => a.arm_id).join("");

  const xai = status?.cache_counts?.xai_spend_usd ?? 0;
  const ens = status?.cache_counts?.ensemble_spend_usd ?? 0;
  const xaiPct = (xai / XAI_CAP_USD) * 100;
  const ensPct = (ens / ENSEMBLE_CAP_USD) * 100;
  const capAccent = (pct: number) =>
    pct >= 95 ? "text-danger"
      : pct >= 80 ? "text-amber-300"
      : "text-foreground";
  const worstCapPct = Math.max(xaiPct, ensPct);

  const jevHits = jev?.hits ?? 0;
  const jevStores = jev?.stores ?? 0;
  const jevRate = jev?.hit_rate_pct ?? 0;

  const cc: NonNullable<StatusResp["cache_counts"]> =
    status?.cache_counts ?? {
      xai_spend_usd: 0, ensemble_spend_usd: 0,
    };
  const signalTotal = (cc.pead_today ?? 0)
    + (cc.correlation_today ?? 0)
    + (cc.regime_fred_today ?? 0)
    + (cc.fundamentals_today ?? 0)
    + (cc.social_today ?? 0);

  return (
    <div className="grid grid-cols-2 gap-2.5 md:grid-cols-4">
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
        icon={DollarSign}
        label="Daily spend caps"
        value={`$${(xai + ens).toFixed(2)}`}
        hint={`xAI $${xai.toFixed(2)}/${XAI_CAP_USD.toFixed(0)} · ens $${ens.toFixed(2)}/${ENSEMBLE_CAP_USD.toFixed(0)}`}
        accent={capAccent(worstCapPct)}
      />
      <Tile
        icon={Zap}
        label="Jev cache hit"
        value={`${jevRate.toFixed(0)}%`}
        hint={`${jevHits} hits · ${jevStores} stores`}
        accent={jevRate >= 30 ? "text-success" : "text-foreground"}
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
    </div>
  );
}

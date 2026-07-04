"""Human-readable anomaly explanations."""

from __future__ import annotations

from datetime import datetime

from streamwatch.root_cause.localiser import RootCauseResult


class AnomalyExplainer:
    """Convert raw anomaly detection output into natural-language explanations.

    Targets network operations centre (NOC) staff at Vodafone, BT Group,
    Siemens, and Ericsson who need actionable summaries without data science
    background.
    """

    # Domain-specific interpretation hints keyed by feature name patterns
    _DOMAIN_HINTS: dict[str, str] = {
        "latency": "high network latency — check routing and upstream congestion",
        "packet_loss": "packet loss event — inspect link quality and hardware",
        "cpu": "CPU saturation — check for runaway processes or overload",
        "memory": "memory pressure — look for leaks or unexpected workload growth",
        "throughput": "throughput anomaly — may indicate traffic burst or link failure",
        "error_rate": "elevated error rate — inspect application logs and dependencies",
        "jitter": "jitter spike — QoS degradation, check traffic shaping",
        "temperature": "temperature alert — hardware thermal event, check cooling",
        "voltage": "voltage anomaly — power supply issue, check UPS",
        "signal": "signal degradation — RF interference or antenna fault",
    }

    def _hint(self, feature: str) -> str:
        f = feature.lower()
        for key, hint in self._DOMAIN_HINTS.items():
            if key in f:
                return hint
        return "unexpected sensor behaviour — review recent changes"

    def explain(
        self,
        result: RootCauseResult,
        timestamp: datetime | None = None,
        score: float | None = None,
        severity: str = "unknown",
    ) -> str:
        lines: list[str] = []
        ts = timestamp.isoformat() if timestamp else "unknown time"
        lines.append(f"ANOMALY ALERT — {ts}")
        lines.append(f"Severity: {severity.upper()}")
        if score is not None:
            lines.append(f"Score:    {score:.3f}")
        lines.append("")
        lines.append("Root cause analysis:")

        for rank, (feat, contrib) in enumerate(result.top_features[:3], start=1):
            hint = self._hint(feat)
            lines.append(f"  #{rank}  {feat} ({contrib:.1%}) — {hint}")

        lines.append("")
        lines.append("Recommended actions:")
        top_feat = result.top_features[0][0] if result.top_features else "unknown"
        hint = self._hint(top_feat)
        lines.append(f"  1. Investigate {top_feat}: {hint}")
        lines.append("  2. Check alert correlation for co-occurring incidents")
        lines.append("  3. Compare with baseline window from 24h ago")
        return "\n".join(lines)

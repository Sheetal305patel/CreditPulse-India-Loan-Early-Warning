"""Formatting and clean chart helpers for the Indian Bank EWS Streamlit dashboard."""

from __future__ import annotations

import altair as alt
import pandas as pd


def format_inr_crore(amount_inr: float) -> str:
    cr = amount_inr / 1e7
    return f"₹{cr:,.2f} Cr"


def format_inr_lakh(amount_inr: float) -> str:
    lakh = amount_inr / 1e5
    if lakh >= 100:
        return f"₹{amount_inr / 1e7:,.2f} Cr"
    return f"₹{lakh:,.2f} L"


def format_inr_exact(amount_inr: float) -> str:
    """Format INR with Indian comma grouping (e.g., ₹12,45,000)."""
    val = int(round(amount_inr))
    s = str(abs(val))
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last3
    return f"-₹{formatted}" if val < 0 else f"₹{formatted}"


CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1320px;
    }
    .ews-header {
        padding: 0.9rem 1.2rem;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1E3A8A;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .ews-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        line-height: 1.25;
    }
    .ews-subtitle {
        font-size: 0.92rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        border-color: #93C5FD;
        box-shadow: 0 3px 8px rgba(30, 58, 138, 0.07);
    }
    .brand-pill {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #1E3A8A;
        background: #DBEAFE;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .badge-high {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #FEE2E2;
        color: #991B1B;
    }
    .badge-watch {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #FEF3C7;
        color: #92400E;
    }
    .badge-low {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #DCFCE7;
        color: #166534;
    }
    .disclaimer-box {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        font-size: 0.84rem;
        color: #1E3A8A;
        margin-bottom: 0.9rem;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin: 0.4rem 0 0.6rem 0;
    }
</style>
"""


def kpi_card_html(label: str, value: str, subtext: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def risk_badge_html(band: str) -> str:
    cls = {"High": "badge-high", "Watch": "badge-watch"}.get(band, "badge-low")
    return f'<span class="{cls}">{band} Risk</span>'


def clean_line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    y_title: str = "",
    height: int = 290,
) -> alt.Chart:
    hover = alt.selection_point(
        fields=[x],
        nearest=True,
        on="pointerover",
        empty=False,
    )
    tooltips = [alt.Tooltip(f"{x}:O", title="Month"), alt.Tooltip(f"{y}:Q", title=y_title or y, format=".2f")]
    if color:
        tooltips.append(alt.Tooltip(f"{color}:N", title="Series"))

    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:O", title="Month", axis=alt.Axis(labelAngle=-40, labelFontSize=11)),
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(labelFontSize=11)),
    )

    if color:
        color_enc = alt.Color(f"{color}:N", title="Series", scale=alt.Scale(range=["#1E3A8A", "#0D9488", "#D97706"]))
        lines = base.mark_line(strokeWidth=2.5).encode(color=color_enc)
        points = base.mark_circle(size=55).encode(
            color=color_enc,
            opacity=alt.condition(hover, alt.value(1), alt.value(0.25)),
            tooltip=tooltips,
        ).add_params(hover)
    else:
        lines = base.mark_line(strokeWidth=2.5, color="#1E3A8A")
        points = base.mark_circle(size=55, color="#1E3A8A").encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0.3)),
            tooltip=tooltips,
        ).add_params(hover)

    rule = (
        alt.Chart(df)
        .mark_rule(color="#CBD5E1", strokeDash=[3, 3])
        .encode(x=alt.X(f"{x}:O"))
        .transform_filter(hover)
    )

    return (
        alt.layer(lines, rule, points)
        .properties(height=height)
        .configure_axis(gridColor="#E2E8F0")
        .configure_view(strokeWidth=0)
    )


def clean_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    x_title: str = "",
    y_title: str = "",
    color_hex: str = "#1E3A8A",
    horizontal: bool = True,
    height: int = 300,
    tooltip_cols: list[str] | None = None,
) -> alt.Chart:
    tips = tooltip_cols if tooltip_cols else ([y, x] if horizontal else [x, y])
    hover = alt.selection_point(on="pointerover", empty=False)
    if horizontal:
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusEnd=4, color=color_hex)
            .encode(
                y=alt.Y(f"{y}:N", sort="-x", title=y_title, axis=alt.Axis(labelFontSize=11, labelLimit=200)),
                x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(labelFontSize=11)),
                opacity=alt.condition(hover, alt.value(1.0), alt.value(0.85)),
                tooltip=tips,
            )
            .add_params(hover)
        )
    else:
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=color_hex)
            .encode(
                x=alt.X(f"{x}:N", title=x_title, axis=alt.Axis(labelAngle=-30, labelFontSize=11)),
                y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(labelFontSize=11)),
                opacity=alt.condition(hover, alt.value(1.0), alt.value(0.85)),
                tooltip=tips,
            )
            .add_params(hover)
        )
    return chart.properties(height=height).configure_axis(gridColor="#E2E8F0").configure_view(strokeWidth=0)


def risk_heatmap_chart(df: pd.DataFrame, height: int = 300) -> alt.Chart:
    """Interactive State x Branch Tier risk heatmap."""
    base = alt.Chart(df).encode(
        x=alt.X("branch_tier:N", title="Branch Tier", sort=["Metro", "Urban", "Semi-Urban"]),
        y=alt.Y("state:N", title="State"),
    )
    rect = base.mark_rect(cornerRadius=4, stroke="#FFFFFF", strokeWidth=2).encode(
        color=alt.Color(
            "flagged_pct:Q",
            title="Flagged (%)",
            scale=alt.Scale(scheme="orangered"),
        ),
        tooltip=[
            alt.Tooltip("state:N", title="State"),
            alt.Tooltip("branch_tier:N", title="Branch Tier"),
            alt.Tooltip("accounts:Q", title="Accounts"),
            alt.Tooltip("aum_cr:Q", title="AUM (₹ Cr)", format=".2f"),
            alt.Tooltip("flagged_pct:Q", title="Flagged (%)", format=".1f"),
            alt.Tooltip("avg_score_pct:Q", title="Avg Score (%)", format=".1f"),
        ],
    )
    text = base.mark_text(fontSize=11, fontWeight="bold").encode(
        text=alt.Text("flagged_pct:Q", format=".1f"),
        color=alt.condition(alt.datum.flagged_pct > 12, alt.value("#FFFFFF"), alt.value("#0F172A")),
    )
    return (rect + text).properties(height=height).configure_view(strokeWidth=0)

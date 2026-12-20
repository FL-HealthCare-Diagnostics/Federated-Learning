"""Small Altair chart helpers with one restrained, consistent style."""
from __future__ import annotations

import altair as alt
import pandas as pd

METHOD_COLORS = {"Local": "#9a9a9a", "Pooled": "#34557a", "FedAvg": "#c08a3e", "FedProx": "#5b8a6b"}
FLAMBY_COLORS = {"This project": "#34557a", "FLamby benchmark": "#b9b9b9"}
FONT = "Source Sans Pro, Helvetica, Arial, sans-serif"


def _style(chart, height=300, title=None, subtitle=None):
    # Explicit white background and dark text, so charts read the same in Streamlit's light and dark themes.
    if title:
        chart = chart.properties(title=alt.Title(title, subtitle=subtitle or "", subtitleColor="#555555",
                                                 fontSize=14, subtitleFontSize=12))
    return (chart.properties(height=height, background="white",
                             padding={"left": 12, "top": 12, "right": 12, "bottom": 8})
            .configure_axis(labelFont=FONT, titleFont=FONT, labelFontSize=12, titleFontSize=12, grid=True,
                            gridColor="#eeeeee", domainColor="#888888", labelColor="#333333", titleColor="#333333",
                            tickColor="#888888")
            .configure_legend(labelFont=FONT, titleFont=FONT, labelFontSize=12, titleFontSize=12, orient="bottom",
                              labelColor="#333333", titleColor="#333333")
            .configure_title(font=FONT, fontSize=14, anchor="start", fontWeight="normal", color="#222222")
            .configure_view(strokeWidth=0))


def _color(field, mapping, title):
    present = list(mapping)
    return alt.Color(f"{field}:N", title=title, scale=alt.Scale(domain=present, range=[mapping[m] for m in present]))


def bar_with_sd(df, x, y, sd, title, y_title, color_field=None, colors=None, domain=None, height=300, x_title=None,
                x_sort=None, subtitle=None):
    """Bars of a mean with +/- SD error bars. The y scale starts at zero (or the given domain)."""
    d = df.copy()
    d["_lo"], d["_hi"] = d[y] - d[sd].fillna(0), d[y] + d[sd].fillna(0)
    yscale = alt.Scale(domain=domain, zero=True) if domain else alt.Scale(zero=True)
    color_field = color_field or x
    enc_color = _color(color_field, colors, "Method") if colors else alt.value("#34557a")
    base = alt.Chart(d)
    bars = base.mark_bar(size=34).encode(
        x=alt.X(f"{x}:N", title=x_title or "", sort=x_sort, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=yscale),
        color=enc_color,
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{y}:Q", format=".4f", title="mean"),
                 alt.Tooltip(f"{sd}:Q", format=".4f", title="SD")])
    err = base.mark_errorbar(color="#333333", thickness=1.2).encode(
        x=alt.X(f"{x}:N", sort=x_sort), y=alt.Y("_lo:Q", title=y_title), y2="_hi:Q")
    return _style(bars + err, height, title, subtitle)


def grouped_bar_with_sd(df, group, member, y, sd, title, y_title, colors, domain=(0, 1), height=340, member_title="Method",
                        group_sort=None, member_sort=None, subtitle=None):
    """Grouped bars (one group per client) with +/- SD error bars."""
    d = df.copy()
    d["_lo"], d["_hi"] = d[y] - d[sd].fillna(0), d[y] + d[sd].fillna(0)
    member_sort = member_sort or list(colors)
    base = alt.Chart(d)
    bars = base.mark_bar().encode(
        x=alt.X(f"{group}:N", title="", sort=group_sort, axis=alt.Axis(labelAngle=0, labelLimit=160)),
        xOffset=alt.XOffset(f"{member}:N", sort=member_sort),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(domain=list(domain), zero=True)),
        color=alt.Color(f"{member}:N", title=member_title, sort=member_sort,
                        scale=alt.Scale(domain=[m for m in member_sort if m in colors],
                                        range=[colors[m] for m in member_sort if m in colors])),
        tooltip=[alt.Tooltip(f"{group}:N"), alt.Tooltip(f"{member}:N"),
                 alt.Tooltip(f"{y}:Q", format=".4f", title="mean"), alt.Tooltip(f"{sd}:Q", format=".4f", title="SD")])
    err = base.mark_errorbar(color="#333333", thickness=1).encode(
        x=alt.X(f"{group}:N", sort=group_sort), xOffset=alt.XOffset(f"{member}:N", sort=member_sort),
        y=alt.Y("_lo:Q", title=y_title), y2="_hi:Q")
    return _style(bars + err, height, title, subtitle)


def interval_chart(df, y, x, lo, hi, color, title, x_title, colors, height=320, subtitle=None):
    """Point estimate with an interval (used for bootstrap CIs)."""
    base = alt.Chart(df)
    rule = base.mark_rule(strokeWidth=2).encode(
        y=alt.Y(f"{y}:N", title=""), yOffset=alt.YOffset(f"{color}:N"),
        x=alt.X(f"{lo}:Q", title=x_title, scale=alt.Scale(domain=[0, 1])), x2=f"{hi}:Q",
        color=_color(color, colors, "Method"))
    pt = base.mark_point(filled=True, size=50).encode(
        y=alt.Y(f"{y}:N"), yOffset=alt.YOffset(f"{color}:N"), x=alt.X(f"{x}:Q"), color=_color(color, colors, "Method"),
        tooltip=[y, color, alt.Tooltip(f"{x}:Q", format=".3f"), alt.Tooltip(f"{lo}:Q", format=".3f"),
                 alt.Tooltip(f"{hi}:Q", format=".3f")])
    return _style(rule + pt, height, title, subtitle)


def round_curves(df, x, y, sd, color, title, y_title, colors, height=330, domain=None, subtitle=None):
    """Mean over seeds per logged round with a +/- SD band. Points mark the logged rounds (no interpolation
    beyond straight segments between consecutive logged rounds)."""
    d = df.copy()
    d["_lo"], d["_hi"] = d[y] - d[sd].fillna(0), d[y] + d[sd].fillna(0)
    yscale = alt.Scale(domain=list(domain)) if domain else alt.Scale(zero=False)
    base = alt.Chart(d)
    band = base.mark_area(opacity=0.15).encode(
        x=alt.X(f"{x}:Q", title="Communication round", scale=alt.Scale(nice=False)),
        y=alt.Y("_lo:Q", title=y_title, scale=yscale), y2="_hi:Q",
        color=_color(color, colors, "Method"))
    line = base.mark_line(point=alt.OverlayMarkDef(size=14), strokeWidth=2).encode(
        x=alt.X(f"{x}:Q"), y=alt.Y(f"{y}:Q", scale=yscale), color=_color(color, colors, "Method"),
        strokeDash=alt.StrokeDash(f"{color}:N", title="Method",
                                  scale=alt.Scale(domain=list(colors), range=[[6, 4] if m == "FedProx" else [1, 0] for m in colors])),
        tooltip=[alt.Tooltip(f"{x}:Q", title="round"), color, alt.Tooltip(f"{y}:Q", format=".4f", title="mean"),
                 alt.Tooltip(f"{sd}:Q", format=".4f", title="SD over seeds")])
    return _style(band + line, height, title, subtitle)


def heatmap(matrix: pd.DataFrame, title, value_title, height=320, subtitle=None):
    d = matrix.reset_index().melt(id_vars=matrix.index.name or "index", var_name="Client B", value_name="value")
    d = d.rename(columns={matrix.index.name or "index": "Client A"})
    order = list(matrix.index)
    base = alt.Chart(d).encode(
        x=alt.X("Client B:N", sort=order, title="", axis=alt.Axis(labelAngle=-30, grid=False)),
        y=alt.Y("Client A:N", sort=order, title="", axis=alt.Axis(grid=False)))
    rect = base.mark_rect().encode(
        color=alt.Color("value:Q", title=value_title, scale=alt.Scale(scheme="blues", domainMin=0)),
        tooltip=["Client A", "Client B", alt.Tooltip("value:Q", format=".3f")])
    text = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text=alt.Text("value:Q", format=".3f"),
        color=alt.condition(alt.datum.value > float(d["value"].max()) * 0.5, alt.value("white"), alt.value("#111111")))
    return _style(rect + text, height, title, subtitle)


def labelled_scatter(df, x, y, label, title, x_title, y_title, height=320, subtitle=None):
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(zero=True)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=False)))
    pts = base.mark_point(filled=True, size=70, color="#34557a").encode(
        tooltip=[label, alt.Tooltip(f"{x}:Q", format=".4f"), alt.Tooltip(f"{y}:Q", format=".4f")])
    txt = base.mark_text(align="left", dx=7, dy=-6, fontSize=11, color="#333333").encode(text=f"{label}:N")
    return _style(pts + txt, height, title, subtitle)

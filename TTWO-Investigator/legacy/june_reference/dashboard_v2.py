"""
dashboard_v2.py — AI CEO: Strategic Intelligence Agent for Take-Two Interactive.
INTERACTIVE EDITION: KPI command strip + GTA countdown, global filters,
hover-rich charts, clickable drill-downs, plus all 8 reports and 3 live tools.
Run: cd ~/anaconda_projects && python -m streamlit run dashboard_v2.py
"""

import json
import re
from pathlib import Path
from collections import Counter
from datetime import date

import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="AI CEO — Take-Two Strategic Intelligence",
                   layout="wide", page_icon="🎮")

# ── Intelligence Terminal theme ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp { background-color: #0B0E13; }
html, body, [class*="css"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { font-family: 'IBM Plex Sans', sans-serif; color: #E6E8EB; }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.01em; color: #F2F4F7; }
.stApp [data-testid="stMain"] h2 { border-left: 3px solid #E8B339; padding-left: 14px; margin-top: 0.2rem; }
.stApp [data-testid="stMain"] h3 { color: #C7CDD6; font-weight: 600; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-family: 'IBM Plex Mono', monospace !important; text-transform: uppercase; letter-spacing: 0.10em; font-size: 0.70rem !important; color: #8B95A5 !important; }
[data-testid="stMetric"] { background: #141921; border: 1px solid #1F2630; border-top: 2px solid #E8B339; border-radius: 0; padding: 16px 18px; }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; font-weight: 600; color: #F2F4F7; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p { font-family: 'IBM Plex Mono', monospace; text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.68rem; color: #8B95A5; }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"], [data-testid="stExpander"] details, .stButton > button, [data-testid="stTextArea"] textarea, [data-testid="stChatInput"] { border-radius: 0 !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #1F2630 !important; }
[data-testid="stExpander"] { border: 1px solid #1F2630; background: #10151C; }
.stButton > button { font-family: 'IBM Plex Mono', monospace; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 500; border: 1px solid #1F2630; transition: all 0.12s ease; }
.stButton > button:hover { border-color: #E8B339; color: #E8B339; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] { color: #0B0E13 !important; font-weight: 600; border: 1px solid #E8B339; }
[data-testid="stSidebar"] { background: #0E1219; border-right: 1px solid #1F2630; }
[data-testid="stSidebar"] h1 { font-family: 'Space Grotesk', sans-serif; color: #E8B339; font-size: 1.35rem; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #6B7382 !important; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDataFrame"] { font-family: 'IBM Plex Mono', monospace; }
[data-testid="stChatMessage"] { border-radius: 0; background: #10151C; }
[data-testid="stTabs"] button { font-family: 'IBM Plex Mono', monospace; text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.78rem; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #E8B339; border-bottom-color: #E8B339; }
.kpi-card { background: #141921; border: 1px solid #1F2630; border-top: 2px solid #E8B339; padding: 14px 16px; height: 100%; }
.kpi-label { font-family: 'IBM Plex Mono', monospace; text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.64rem; color: #8B95A5; }
.kpi-value { font-family: 'IBM Plex Mono', monospace; font-weight: 600; font-size: 1.6rem; color: #F2F4F7; line-height: 1.1; margin-top: 4px; }
.kpi-sub { font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem; color: #6B7382; margin-top: 2px; }
.countdown { background: linear-gradient(135deg, #1a1206 0%, #141921 100%); border: 1px solid #E8B339; border-top: 2px solid #E8B339; padding: 14px 16px; height: 100%; }
.countdown .kpi-value { color: #E8B339; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #0B0E13; }
::-webkit-scrollbar-thumb { background: #1F2630; border: 2px solid #0B0E13; }
::-webkit-scrollbar-thumb:hover { background: #E8B339; }
</style>
""", unsafe_allow_html=True)

DATA    = Path("data")
COMPANY = "Take-Two Interactive"
TICKER  = "NASDAQ: TTWO"

SOURCE_LABELS = {
    "news":              "Financial / business news",
    "steam":             "Steam player reviews",
    "sec":               "SEC filings",
    "earnings_call":     "Earnings call transcripts",
    "gaming_press":      "Specialist gaming press",
    "rockstar_newswire": "Rockstar official newswire",
}

PLOT_BG = "#141921"
AMBER   = "#E8B339"
POS_C   = "#1a9850"
NEG_C   = "#d73027"


@st.cache_data
def load_analysis():
    return json.loads((DATA / "strategic_analysis.json").read_text())

@st.cache_data
def load_kb():
    return json.loads((DATA / "merged_knowledge_base.json").read_text())


# ── Parsing helpers ──────────────────────────────────────────────────────────
SECTION_KEYS = {"KEY FINDINGS": "findings", "OPPORTUNITIES": "opportunities",
                "RISKS": "risks", "TRENDS": "trends",
                "RECOMMENDATION": "recommendation", "PRIORITY": "priority",
                "EXPECTED IMPACT": "expected_impact", "RISK ASSESSMENT": "risk_assessment"}

def parse_sections(text):
    out = {"findings": [], "opportunities": [], "risks": [], "trends": [],
           "recommendation": "", "priority": "", "expected_impact": "", "risk_assessment": ""}
    current = None
    for line in (text or "").split("\n"):
        s = line.strip()
        if not s:
            continue
        head = s.rstrip(":").upper()
        if head.startswith("PRIORITY"):
            val = s.split(":", 1)[-1].strip()
            if val:
                out["priority"] = val
            current = "priority"
            continue
        if head in SECTION_KEYS:
            current = SECTION_KEYS[head]
            continue
        if current is None:
            continue
        clean = s.lstrip("-• ").strip()
        if current in ("recommendation", "expected_impact", "risk_assessment"):
            out[current] += ((" " if out[current] else "") + clean)
        elif current == "priority":
            if not out["priority"]:
                out["priority"] = clean
        elif clean:
            out[current].append(clean)
    return out

CONF_COLOR = {"HIGH": "#1a9850", "MEDIUM": "#f0a500", "LOW": "#d73027"}

def conf_badge(conf):
    label = conf.get("label", "?")
    color = CONF_COLOR.get(label, "#888")
    n = conf.get("distinct_sources", "?")
    return (f"<span style='background:{color};color:white;padding:3px 12px;"
            f"border-radius:0;font-size:0.78em;font-weight:600;letter-spacing:0.05em'>"
            f"{label} CONFIDENCE · {n} SOURCES</span>")

def render_text_block(text):
    for line in (text or "").split("\n"):
        s = line.strip()
        if not s:
            continue
        if s.rstrip(":").isupper() and s.endswith(":"):
            st.markdown(f"**{s}**")
        elif s.startswith("-"):
            st.markdown(f"- {s.lstrip('- ').strip()}")
        else:
            st.markdown(s)

@st.cache_data
def steam_df(_kb):
    rows = []
    for d in _kb:
        if d.get("source") != "steam":
            continue
        up = str(d.get("voted_up", "")).lower() == "true"
        try:
            pt = float(d.get("playtime_hours") or 0)
        except (TypeError, ValueError):
            pt = 0.0
        rows.append({"game": d.get("query", "Unknown"),
                     "sentiment": "Positive" if up else "Negative",
                     "language": d.get("language", "unknown"),
                     "playtime_hours": pt})
    return pd.DataFrame(rows)

def theme_lookup(analysis):
    return {a["theme"]: a for a in analysis["analyses"]}

def evidence_expander(analysis_item):
    with st.expander(f"📎 Evidence behind this analysis ({analysis_item.get('n_sources', 0)} sources)"):
        for i, d in enumerate(analysis_item.get("sources", []), 1):
            snippet = " ".join((d.get("text") or "")[:240].split())
            st.markdown(
                f"**[{i}] {d.get('source','?')}** · {str(d.get('outlet',''))[:50]} — "
                f"*{str(d.get('title',''))[:80]}*  \n"
                f"<span style='color:#666;font-size:0.85em'>\"{snippet}…\"</span>",
                unsafe_allow_html=True)


# ── Interactive helpers (tested in _test_interactive.py) ─────────────────────
def find_gta_date(analysis):
    """Read the GTA VI launch date the AGENT derived from evidence (not hardcoded)."""
    MONTHS = {m: i for i, m in enumerate(
        ["january","february","march","april","may","june","july",
         "august","september","october","november","december"], 1)}
    for item in analysis.get("analyses", []):
        text = (item.get("response") or "").lower()
        m = re.search(r"(january|february|march|april|may|june|july|august|"
                      r"september|october|november|december)\s+(\d{1,2}),?\s+(\d{4})", text)
        if m:
            try:
                return date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))
            except ValueError:
                continue
    return None

def compute_kpis(analysis, kb):
    counts = Counter(d.get("source", "?") for d in kb)
    steam = [d for d in kb if d.get("source") == "steam"]
    pos = sum(1 for d in steam if str(d.get("voted_up","")).lower() == "true")
    pct_pos = round(100 * pos / len(steam), 1) if steam else 0.0
    conf_counts = Counter(a["confidence"]["label"] for a in analysis.get("analyses", []))
    high_pri = sum(1 for a in analysis.get("analyses", [])
                   if "PRIORITY: High" in (a.get("response") or ""))
    return {"documents": len(kb), "sources": len(counts),
            "steam_reviews": counts.get("steam", 0), "pct_positive": pct_pos,
            "conf_counts": dict(conf_counts), "high_priority": high_pri,
            "themes": len(analysis.get("analyses", []))}

def filter_analyses(analyses, sel_themes, sel_conf):
    out = []
    for a in analyses:
        if sel_themes and a["theme"] not in sel_themes:
            continue
        if sel_conf and a["confidence"]["label"] not in sel_conf:
            continue
        out.append(a)
    return out

def kpi_card(label, value, sub="", countdown=False):
    cls = "countdown" if countdown else "kpi-card"
    return (f"<div class='{cls}'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div>"
            f"<div class='kpi-sub'>{sub}</div></div>")

def style_fig(fig, height=340, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                      font=dict(color="#E6E8EB", family="IBM Plex Sans"),
                      showlegend=legend)
    return fig


# ── Sections ─────────────────────────────────────────────────────────────────
def section_overview(analysis, kb):
    st.header("Command Overview")
    st.caption(f"{COMPANY} · {TICKER}")

    k = compute_kpis(analysis, kb)
    gta = find_gta_date(analysis)
    days = (gta - date.today()).days if gta else None

    cols = st.columns(6)
    cards = [
        ("Documents", f"{k['documents']:,}", "live knowledge base"),
        ("Sources", str(k["sources"]), "independent feeds"),
        ("Player sentiment", f"{k['pct_positive']}%", "positive on Steam"),
        ("High-priority", str(k["high_priority"]), "actions flagged"),
        ("Themes", str(k["themes"]), "strategic analyses"),
    ]
    for col, (label, val, sub) in zip(cols, cards):
        col.markdown(kpi_card(label, val, sub), unsafe_allow_html=True)
    if days is not None:
        cols[5].markdown(
            kpi_card("GTA VI launch", f"T-{days}", f"days · {gta:%b %d, %Y}", countdown=True),
            unsafe_allow_html=True)
    else:
        cols[5].markdown(kpi_card("GTA VI launch", "—", "date pending"), unsafe_allow_html=True)

    st.markdown("")
    col_a, col_b = st.columns(2)
    col_a.markdown("**Industry:** Interactive Entertainment / Video Games")
    collected   = [d.get("collected_at", "")[:16] for d in kb if d.get("collected_at")]
    last_update = max(collected).replace("T", " ") + " UTC" if collected else "n/a"
    col_b.markdown(f"**Last updated:** {last_update}")

    st.markdown(
        "This agent is a **strategic advisor to the CEO**. It continuously collects live "
        "intelligence on Take-Two from six independent sources, analyzes it with a local "
        "open-source LLM, and produces evidence-backed recommendations — the human CEO decides.")

    counts = Counter(d.get("source", "?") for d in kb)
    tab1, tab2 = st.tabs(["Source breakdown", "Confidence spread"])
    with tab1:
        df = pd.DataFrame(
            [{"Source": SOURCE_LABELS.get(s, s), "Documents": n,
              "Share": f"{100*n/len(kb):.1f}%"} for s, n in counts.most_common()])
        fig = px.bar(df, x="Documents", y="Source", orientation="h", text="Documents",
                     custom_data=["Share"], color_discrete_sequence=[AMBER])
        fig.update_traces(hovertemplate="<b>%{y}</b><br>%{x:,} docs<br>%{customdata[0]} of corpus<extra></extra>")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(style_fig(fig, legend=False), use_container_width=True)
    with tab2:
        cc = k["conf_counts"]
        order = ["HIGH", "MEDIUM", "LOW"]
        dfc = pd.DataFrame([{"Confidence": c, "Analyses": cc.get(c, 0)} for c in order])
        fig2 = px.bar(dfc, x="Confidence", y="Analyses", color="Confidence",
                      color_discrete_map={"HIGH": POS_C, "MEDIUM": "#f0a500", "LOW": NEG_C},
                      text="Analyses")
        fig2.update_traces(hovertemplate="<b>%{x}</b><br>%{y} analyses<extra></extra>")
        st.plotly_chart(style_fig(fig2, legend=False), use_container_width=True)


def section_market(analysis, flt):
    st.header("Market Intelligence")
    by_theme = theme_lookup(analysis)
    shown = 0
    for theme in ["Competitive Landscape", "GTA VI Launch Strategy"]:
        item = by_theme.get(theme)
        if not item or (flt and theme not in flt):
            continue
        shown += 1
        st.subheader(theme)
        st.markdown(conf_badge(item["confidence"]), unsafe_allow_html=True)
        parsed = parse_sections(item["response"])
        st.markdown(f"*Agent routed to: {', '.join(item.get('routed_to', []))}*")
        for f in parsed["findings"]:
            st.markdown(f"- {f}")
        evidence_expander(item)
        st.divider()
    if shown == 0:
        st.info("No market-intelligence themes match the current filter.")


def section_opportunities(analysis, flt):
    st.header("Opportunity Monitor")
    st.caption("Opportunities the agent surfaced across all strategic analyses")
    found = False
    for item in analysis["analyses"]:
        if flt and item["theme"] not in flt:
            continue
        parsed = parse_sections(item["response"])
        opps = parsed["opportunities"]
        if not opps:
            continue
        found = True
        conf  = item["confidence"]
        impact = {"HIGH": "High", "MEDIUM": "Medium"}.get(conf["label"], "Low")
        with st.container(border=True):
            st.subheader(f"🟢 {item['theme']}")
            st.markdown(
                f"<span style='background:#1a5c2e;color:#7fffb0;padding:2px 10px;"
                f"font-size:0.75em;font-weight:600;letter-spacing:0.05em'>"
                f"IMPACT LEVEL: {impact.upper()}</span>", unsafe_allow_html=True)
            for o in opps:
                st.markdown(f"- {o}")
            if parsed.get("expected_impact"):
                st.markdown(f"**Expected Impact:** {parsed['expected_impact']}")
    if not found:
        st.info("No opportunities match the current filter.")


def section_risks(analysis, flt):
    st.header("Risk Monitor")
    st.caption("Risks the agent surfaced across all strategic analyses")
    RISK_CATS = {"GTA VI Launch Strategy": "Operational", "Player Sentiment": "Reputational",
                 "Financial Health": "Financial", "Regulatory and Business Risks": "Regulatory",
                 "Competitive Landscape": "Strategic", "Emerging Trends": "Strategic"}
    SEV_BG   = {"HIGH": "#7a0000", "MEDIUM": "#7a4400", "LOW": "#1a3a00"}
    SEV_TEXT = {"HIGH": "#ffb3b3", "MEDIUM": "#ffd280", "LOW": "#b3ffb3"}

    rows = []
    for item in analysis["analyses"]:
        if flt and item["theme"] not in flt:
            continue
        parsed = parse_sections(item["response"])
        if not parsed["risks"]:
            continue
        rows.append({"Theme": item["theme"], "Severity": item["confidence"]["label"],
                     "Category": RISK_CATS.get(item["theme"], "Strategic"),
                     "Risk count": len(parsed["risks"])})
    if rows:
        dfr = pd.DataFrame(rows)
        sev_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
        dfr["sev_n"] = dfr["Severity"].map(sev_rank)
        fig = px.scatter(dfr, x="Category", y="sev_n", size="Risk count", color="Severity",
                         text="Theme", size_max=40,
                         color_discrete_map={"HIGH": NEG_C, "MEDIUM": "#f0a500", "LOW": POS_C},
                         custom_data=["Theme", "Risk count"])
        fig.update_traces(textposition="top center",
                          hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} risks<extra></extra>")
        fig.update_yaxes(tickvals=[1,2,3], ticktext=["LOW","MEDIUM","HIGH"], title="Severity")
        st.plotly_chart(style_fig(fig, height=360), use_container_width=True)

    for item in analysis["analyses"]:
        if flt and item["theme"] not in flt:
            continue
        parsed   = parse_sections(item["response"])
        risks    = parsed["risks"]
        if not risks:
            continue
        severity = item["confidence"]["label"]
        category = RISK_CATS.get(item["theme"], "Strategic")
        with st.container(border=True):
            st.subheader(f"🔴 {item['theme']}")
            cols = st.columns(2)
            cols[0].markdown(
                f"<span style='background:{SEV_BG.get(severity,'#333')};"
                f"color:{SEV_TEXT.get(severity,'#fff')};padding:2px 10px;"
                f"font-size:0.75em;font-weight:600;letter-spacing:0.05em'>"
                f"SEVERITY: {severity}</span>", unsafe_allow_html=True)
            cols[1].markdown(
                f"<span style='background:#1a1f2e;color:#8B95A5;padding:2px 10px;"
                f"font-size:0.75em;font-weight:600;letter-spacing:0.05em'>"
                f"CATEGORY: {category.upper()}</span>", unsafe_allow_html=True)
            for r in risks:
                st.markdown(f"- {r}")
            if parsed.get("risk_assessment"):
                st.markdown(f"**Risk Assessment:** {parsed['risk_assessment']}")


def section_trends(analysis):
    st.header("Emerging Trends")
    st.caption("Technology, market, and customer behaviour shifts the agent identified")
    by_theme    = theme_lookup(analysis)
    trends_item = by_theme.get("Emerging Trends")
    if trends_item:
        parsed = parse_sections(trends_item["response"])
        st.markdown(conf_badge(trends_item["confidence"]), unsafe_allow_html=True)
        st.markdown("")
        if parsed.get("trends"):
            st.markdown("**Trends to watch:**")
            for t in parsed["trends"]:
                st.markdown(f"- 📈 {t}")
        if parsed.get("findings"):
            st.markdown("**Key findings:**")
            for f in parsed["findings"]:
                st.markdown(f"- {f}")
        if parsed.get("recommendation"):
            with st.container(border=True):
                st.markdown(f"**Agent recommendation:** {parsed['recommendation']}")
                if parsed.get("expected_impact"):
                    st.markdown(f"✅ **Expected Impact:** {parsed['expected_impact']}")
        evidence_expander(trends_item)
    st.divider()
    st.markdown("**Trends also surfaced across other analyses:**")
    for item in analysis["analyses"]:
        if item["theme"] == "Emerging Trends":
            continue
        parsed = parse_sections(item["response"])
        if parsed.get("trends"):
            st.markdown(f"*{item['theme']}*")
            for t in parsed["trends"]:
                st.markdown(f"- {t}")


def section_sentiment(kb):
    st.header("Sentiment Analysis")
    st.caption("Quantitative read across ALL Steam player reviews")
    df = steam_df(kb)
    if df.empty:
        st.info("No Steam reviews found.")
        return

    games = sorted(df["game"].unique())
    chosen = st.multiselect("Filter by game", games, default=games)
    view = df[df["game"].isin(chosen)] if chosen else df
    if view.empty:
        st.info("No reviews for the selected games.")
        return

    total   = len(view)
    pos     = int((view["sentiment"] == "Positive").sum())
    pct_pos = round(100 * pos / total, 1)
    c1, c2, c3 = st.columns(3)
    c1.metric("Reviews analyzed", f"{total:,}")
    c2.metric("Positive", f"{pct_pos}%")
    c3.metric("Negative", f"{round(100 - pct_pos, 1)}%")

    left, right = st.columns(2)
    with left:
        overall = view["sentiment"].value_counts().reset_index()
        overall.columns = ["sentiment", "count"]
        fig = px.pie(overall, names="sentiment", values="count", title="Overall sentiment",
                     color="sentiment", hole=0.45,
                     color_discrete_map={"Positive": POS_C, "Negative": NEG_C})
        fig.update_traces(hovertemplate="<b>%{label}</b><br>%{value:,} reviews<br>%{percent}<extra></extra>")
        st.plotly_chart(style_fig(fig, height=350), use_container_width=True)
    with right:
        by_game = view.groupby(["game", "sentiment"]).size().reset_index(name="count")
        fig2 = px.bar(by_game, x="count", y="game", color="sentiment", orientation="h",
                      title="Sentiment by game",
                      color_discrete_map={"Positive": POS_C, "Negative": NEG_C})
        fig2.update_traces(hovertemplate="<b>%{y}</b><br>%{x:,} %{fullData.name} reviews<extra></extra>")
        fig2.update_layout(barmode="stack", yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(style_fig(fig2, height=350), use_container_width=True)

    with st.container(border=True):
        st.markdown("**📰 News Sentiment**")
        st.markdown(
            "News sentiment is captured qualitatively through the agent's Market Intelligence "
            "and Competitive Landscape analyses, which pull from financial news articles. The agent "
            "surfaced both positive signals (sales beats, stock surges) and negative ones "
            "(guidance miss, delay fears) — indicating **mixed** news sentiment.")

    rate = (view.assign(is_pos=view["sentiment"].eq("Positive"))
              .groupby("game")
              .agg(reviews=("is_pos", "size"), positive_pct=("is_pos", "mean"))
              .reset_index())
    rate["positive_pct"] = (rate["positive_pct"] * 100).round(1)
    rate = rate.sort_values("reviews", ascending=False)
    st.markdown("**Positivity rate by game**")
    st.dataframe(rate, use_container_width=True, hide_index=True)


def section_recommendations(analysis, flt):
    st.header("Strategic Recommendations")
    st.caption("The agent's evidence-backed recommendation per strategic theme")
    PRI_BG   = {"High": "#7a0000", "Medium": "#7a4400", "Low": "#1a3a00"}
    PRI_TEXT = {"High": "#ffb3b3", "Medium": "#ffd280", "Low": "#b3ffb3"}
    shown = 0
    for item in analysis["analyses"]:
        if flt and item["theme"] not in flt:
            continue
        parsed = parse_sections(item["response"])
        rec    = parsed["recommendation"]
        pri    = parsed.get("priority", "").strip().title() or "Medium"
        impact = parsed.get("expected_impact", "")
        risk   = parsed.get("risk_assessment", "")
        shown += 1
        with st.container(border=True):
            top = st.columns([3, 1, 1])
            top[0].subheader(item["theme"])
            top[1].markdown(conf_badge(item["confidence"]), unsafe_allow_html=True)
            top[2].markdown(
                f"<span style='background:{PRI_BG.get(pri,'#333')};"
                f"color:{PRI_TEXT.get(pri,'#fff')};padding:3px 12px;"
                f"font-size:0.78em;font-weight:600;letter-spacing:0.05em'>"
                f"PRIORITY: {pri.upper()}</span>", unsafe_allow_html=True)
            st.markdown(f"**Recommendation:** {rec or '*No recommendation parsed.*'}")
            if impact:
                st.markdown(f"✅ **Expected Impact:** {impact}")
            if risk:
                st.markdown(f"⚠️ **Risk Assessment:** {risk}")
            evidence_expander(item)
    if shown == 0:
        st.info("No recommendations match the current filter.")


def section_briefing(analysis):
    st.header("CEO Briefing")
    st.caption("Synthesis across all analyses — what the agent would tell the CEO today")
    with st.container(border=True):
        render_text_block(analysis.get("ceo_briefing", ""))


# ── Live agent features ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading the AI engine (first time only, ~30s)…")
def get_engine():
    import strategic_engine as se
    import advisory_board as ab
    import react_test as rt
    return se, ab, rt


def chat_answer(se, question, history):
    prior = history[:-1][-6:]
    convo = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in prior)
    sources = se.route_sources(question)
    docs = se.rerank_diverse(question, se.gather_candidates(question, sources, per_source=6),
                             sources, top_k=6, min_per_source=1)
    context = se.build_context(docs)
    prompt = f"""You are the strategic advisor to the CEO of Take-Two Interactive, in an
ongoing conversation. Use the conversation so far to resolve follow-up questions.

CONVERSATION SO FAR:
{convo if convo else '(this is the first question)'}

EVIDENCE FOR THE CURRENT QUESTION:
{context}

CURRENT QUESTION: {question}

Answer conversationally but concisely, grounded ONLY in the evidence. Cite sources
like [1], [2] where relevant. End with a one-line bottom-line for the CEO."""
    return se.clean_output(se.ask_llm(prompt, think=False))


def section_chat(se):
    st.header("💬 Ask the Agent")
    st.caption("Strategic Q&A grounded in your live data. The agent remembers this conversation.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
    q = st.chat_input("e.g., What's the single biggest risk right now?")
    if q:
        st.session_state.chat_history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    ans = chat_answer(se, q, st.session_state.chat_history)
                except Exception as e:
                    ans = f"Sorry — something went wrong: {e}"
            st.markdown(ans)
        st.session_state.chat_history.append({"role": "assistant", "content": ans})
    if st.session_state.chat_history and st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()


def section_advisory_board(se, ab):
    st.header("🏛 Advisory Board")
    st.caption("Four advisors brief from their own evidence domain; the agent synthesizes "
               "one recommendation for the CEO — highlighting agreement and conflict.")
    default_q = ("Should Take-Two prioritize maximizing the GTA VI launch, or invest "
                 "first in rebuilding player trust after recent game backlash?")
    question = st.text_area("Question for the board", value=default_q, height=80)
    if st.button("Convene the board", type="primary"):
        try:
            briefs = []
            for adv in ab.ADVISORS:
                with st.spinner(f"{adv['role']} reviewing {', '.join(adv['sources'])}…"):
                    briefs.append(ab.advisor_brief(question, adv))
            with st.spinner("Chief Strategic Advisor synthesizing for the CEO…"):
                rec = ab.synthesize_for_ceo(question, briefs)
            st.session_state.ab_result = {"question": question, "briefs": briefs, "rec": rec}
        except Exception as e:
            st.error(f"The board ran into a problem: {e}")
    if "ab_result" in st.session_state:
        r = st.session_state.ab_result
        st.divider()
        st.caption(f"**Question:** {r['question']}")
        cols = st.columns(2)
        for i, b in enumerate(r["briefs"]):
            with cols[i % 2].container(border=True):
                st.markdown(f"**{b['role']}**  \n_consulting: {', '.join(b['sources'])}_")
                st.markdown(b["brief"])
        st.subheader("→ Recommendation for the CEO")
        with st.container(border=True):
            render_text_block(r["rec"])


def run_react_traced(se, rt, question, max_iter=2):
    trace = []
    sources = se.route_sources(question)
    trace.append(f"**Step 0** — agent routed to: {', '.join(sources)}")
    evidence = se.rerank_diverse(question, se.gather_candidates(question, sources, per_source=6),
                                 sources, top_k=6, min_per_source=1)
    seen = {d["id"] for d in evidence}
    trace.append(f"**Step 0** — gathered {len(evidence)} initial documents")
    for i in range(1, max_iter + 1):
        context = se.build_context(evidence)
        reflect = f"""You are researching this question for the CEO of Take-Two Interactive:
"{question}"
Evidence gathered so far:
{context}
Decide whether this evidence is SUFFICIENT to write a complete, confident answer,
or whether ONE more targeted search would materially improve it.
Respond in EXACTLY this format and nothing else:
THOUGHT: <one sentence: what you have, and what (if anything) is still missing>
ACTION: ANSWER
   (or, ONLY if a specific gap remains:)
ACTION: SEARCH: <a short, specific search phrase for the missing information>"""
        decision = se.ask_llm(reflect, think=False)
        thought, action, subquery = rt.parse_react(decision)
        trace.append(f"**Iteration {i} — THOUGHT:** {thought[:220]}")
        trace.append(f"**Iteration {i} — ACTION:** {action}" +
                     (f" → _'{subquery}'_" if subquery else ""))
        if action == "ANSWER":
            trace.append(f"**Iteration {i}** — agent judged evidence sufficient.")
            break
        new_docs = se.rerank_diverse(subquery, se.gather_candidates(subquery, sources, per_source=4),
                                     sources, top_k=4, min_per_source=1)
        added = [d for d in new_docs if d["id"] not in seen]
        for d in added:
            seen.add(d["id"])
        evidence.extend(added)
        trace.append(f"**Iteration {i} — OBSERVATION:** +{len(added)} new docs "
                     f"(evidence now {len(evidence)})")
        if not added:
            trace.append(f"**Iteration {i}** — no new information; stopping early.")
            break
    context = se.build_context(evidence)
    prompt = f"""You are a strategic intelligence analyst advising the CEO of Take-Two Interactive.
EVIDENCE:
{context}
STRATEGIC QUESTION: {question}
KEY FINDINGS:
- finding (cite source)
OPPORTUNITIES:
- opportunity
RISKS:
- risk
RECOMMENDATION:
One clear, evidence-backed action the CEO should take."""
    answer = ""
    for _ in range(2):
        answer = se.clean_output(se.ask_llm(prompt, think=False))
        if se._analysis_ok(answer):
            break
    conf = se.confidence(evidence)
    conf_str = (f"Confidence: **{conf['label']}** · {conf['distinct_sources']} "
                f"distinct sources · {len(evidence)} documents")
    return trace, answer, conf_str


def section_react(se, rt):
    st.header("🔬 Deep Analysis (ReAct)")
    st.caption("The agent reasons in steps: searches, reflects on what's missing, "
               "searches again, then answers over everything gathered. Capped at 2 cycles.")
    default_q = ("How should Take-Two balance the GTA VI launch against player trust "
                 "problems and its over-reliance on the Grand Theft Auto franchise?")
    question = st.text_area("Question for deep analysis", value=default_q, height=80)
    if st.button("Run deep analysis", type="primary"):
        try:
            with st.spinner("Agent reasoning in steps… (several minutes)"):
                trace, answer, conf = run_react_traced(se, rt, question)
            st.session_state.react_result = {"q": question, "trace": trace,
                                             "answer": answer, "conf": conf}
        except Exception as e:
            st.error(f"Deep analysis ran into a problem: {e}")
    if "react_result" in st.session_state:
        r = st.session_state.react_result
        st.divider()
        with st.container(border=True):
            st.markdown("**Reasoning trace**")
            for step in r["trace"]:
                st.markdown(step)
        st.subheader("Final answer")
        st.markdown(r["conf"])
        with st.container(border=True):
            render_text_block(r["answer"])


# ── App ──────────────────────────────────────────────────────────────────────
REPORTS = ["Company Overview", "Market Intelligence", "Opportunity Monitor",
           "Risk Monitor", "Emerging Trends", "Sentiment Analysis",
           "Strategic Recommendations", "CEO Briefing"]
LIVE    = ["💬 Ask the Agent", "🏛 Advisory Board", "🔬 Deep Analysis (ReAct)"]
FILTERABLE = {"Market Intelligence", "Opportunity Monitor", "Risk Monitor",
              "Strategic Recommendations"}


def main():
    analysis = load_analysis()
    kb       = load_kb()
    all_themes = [a["theme"] for a in analysis["analyses"]]

    st.sidebar.title("🎮 AI CEO Agent")
    st.sidebar.caption(f"{COMPANY}\n\n{TICKER}")
    st.sidebar.divider()
    section = st.sidebar.radio("Reports", REPORTS)
    st.sidebar.divider()
    live = st.sidebar.radio("Live agent  (slow, on-demand)", ["— none —"] + LIVE)

    flt_themes = None
    if live == "— none —" and section in FILTERABLE:
        st.sidebar.divider()
        st.sidebar.markdown("**🎚 Filters**")
        flt_themes = st.sidebar.multiselect("Themes", all_themes, default=all_themes)
        sel_conf = st.sidebar.multiselect("Confidence", ["HIGH", "MEDIUM", "LOW"],
                                          default=["HIGH", "MEDIUM", "LOW"])
        flt_themes = [t for t in flt_themes
                      if theme_lookup(analysis)[t]["confidence"]["label"]
                      in (sel_conf or ["HIGH","MEDIUM","LOW"])]

    st.sidebar.divider()
    st.sidebar.markdown("**🔄 Data Refresh**")
    try:
        _rf  = json.loads(Path("data/last_refresh.json").read_text())
        _ts  = _rf.get("timestamp", "")[:16].replace("T", " ")
        _dur = _rf.get("duration_s", "?")
        st.sidebar.caption(f"Last refreshed: {_ts} UTC\nDuration: {_dur}s")
    except Exception:
        st.sidebar.caption("No refresh run yet this session.")
    if st.sidebar.button("🔄 Refresh Now", help="Re-run all collectors + re-embed (~10-15 min)"):
        st.session_state.refresh_running = True
    if st.session_state.get("refresh_running"):
        st.sidebar.info("Refresh running — see main panel.")
        with st.spinner("Collecting fresh data…"):
            log_box = st.empty()
            log_box.code("Starting refresh pipeline…")
            try:
                import refresh_data as _rd
                success, log_lines, elapsed = _rd.refresh_all()
                log_box.code("\n".join(log_lines))
                st.cache_data.clear()
                st.session_state.refresh_running = False
                st.sidebar.success(f"Done in {elapsed}s — data reloaded!")
                st.rerun()
            except Exception as e:
                log_box.code(f"Refresh error: {e}")
                st.session_state.refresh_running = False
    st.sidebar.divider()
    st.sidebar.caption("Strategic intelligence, advisory only. The human CEO decides.")

    if live in LIVE:
        se, ab, rt = get_engine()
        if live == LIVE[0]:   section_chat(se)
        elif live == LIVE[1]: section_advisory_board(se, ab)
        elif live == LIVE[2]: section_react(se, rt)
        return

    if section == "Company Overview":            section_overview(analysis, kb)
    elif section == "Market Intelligence":       section_market(analysis, flt_themes)
    elif section == "Opportunity Monitor":       section_opportunities(analysis, flt_themes)
    elif section == "Risk Monitor":              section_risks(analysis, flt_themes)
    elif section == "Emerging Trends":           section_trends(analysis)
    elif section == "Sentiment Analysis":        section_sentiment(kb)
    elif section == "Strategic Recommendations": section_recommendations(analysis, flt_themes)
    elif section == "CEO Briefing":              section_briefing(analysis)


if __name__ == "__main__":
    main()

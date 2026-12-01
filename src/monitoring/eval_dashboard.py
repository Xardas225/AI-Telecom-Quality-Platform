"""
EVAL DASHBOARD — визуализация результатов eval.

Запуск:
    streamlit run src/monitoring/eval_dashboard.py
"""

import json
import streamlit as st
from pathlib import Path
from collections import Counter, defaultdict

st.set_page_config(page_title="AI Telecom — Eval Dashboard", page_icon="📊", layout="wide")

RESULTS_PATH = Path(__file__).parent.parent.parent / "data" / "logs" / "eval_results.json"


@st.cache_data(ttl=30)
def load_results():
    if not RESULTS_PATH.exists():
        return None
    with open(RESULTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def verdict_emoji(v):
    return {"passed": "✅", "partial": "🟡", "failed": "❌"}.get(v, "⏭")


# ── TAB 1: Overview ─────────────────────────
def tab_overview(results):
    verdicts = [r.get("verdict") for r in results]
    passed, partial, failed = verdicts.count("passed"), verdicts.count("partial"), verdicts.count("failed")
    total = len(results)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("✅ Passed", f"{passed}/{total}")
    c2.metric("🟡 Partial", f"{partial}/{total}")
    c3.metric("❌ Failed", f"{failed}/{total}")
    c4.metric("Pass Rate", f"{(passed+partial)/total*100:.0f}%")

    scores = defaultdict(list)
    for r in results:
        js = r.get("judge_scores") or {}
        for k in ["overall", "correctness", "completeness", "relevance", "tone"]:
            scores[k].append(float(js.get(k, 0)))

    st.subheader("Средние оценки судьи")
    mc = st.columns(5)
    avg = lambda k: sum(scores[k]) / len(scores[k]) if scores[k] else 0
    for i, (k, label) in enumerate([
        ("overall", "Overall"), ("correctness", "Correctness"),
        ("completeness", "Completeness"), ("relevance", "Relevance"), ("tone", "Tone"),
    ]):
        mc[i].metric(label, f"{avg(k):.2f}")

    st.subheader("Распределение вердиктов")
    v_counts = Counter(verdicts)
    st.bar_chart({
        "Passed": [v_counts.get("passed", 0)],
        "Partial": [v_counts.get("partial", 0)],
        "Failed": [v_counts.get("failed", 0)],
    })


# ── TAB 2: Categories ───────────────────────
def tab_categories(results):
    st.subheader("Качество по категориям")
    cat_scores = defaultdict(list)
    cat_verdicts = defaultdict(list)
    for r in results:
        cat = r["test_case"].get("category", "unknown")
        js = r.get("judge_scores") or {}
        cat_scores[cat].append(float(js.get("overall", 0)))
        cat_verdicts[cat].append(r.get("verdict"))

    cats = sorted(cat_scores.keys())
    avgs = {c: sum(cat_scores[c]) / len(cat_scores[c]) for c in cats}

    col_chart, col_table = st.columns([2, 1])
    with col_chart:
        st.bar_chart({"Avg Overall": avgs})

    with col_table:
        for cat in sorted(cats, key=lambda c: avgs[c]):
            v = cat_verdicts[cat]
            emoji = "🔴" if avgs[cat] < 0.4 else ("🟡" if avgs[cat] < 0.7 else "🟢")
            st.metric(f"{emoji} {cat}", f"{avgs[cat]:.2f}")


# ── TAB 3: Errors ───────────────────────────
def tab_errors(results):
    st.subheader("Типы ошибок (root causes)")
    error_counts = Counter()
    error_cases = defaultdict(list)
    for r in results:
        da = r.get("debug_analysis")
        if da and r.get("verdict") == "failed":
            et = da.get("error_type", "unknown")
            if et.startswith("ErrorType."):
                et = et.split(".", 1)[1]
            error_counts[et] += 1
            error_cases[et].append(r["test_case"]["id"])

    if error_counts:
        st.bar_chart(dict(error_counts))
        st.subheader("Детали")
        for et, count in error_counts.most_common():
            with st.expander(f"**{et}** — {count} кейс(ов)"):
                st.write(f"Кейсы: {', '.join(error_cases[et])}")
    else:
        st.success("Ошибок нет!")


# ── TAB 4: Cases ────────────────────────────
def tab_cases(results):
    st.subheader("Все кейсы")
    filter_v = st.selectbox("Фильтр", ["all", "passed", "partial", "failed"])

    for r in results:
        v = r.get("verdict")
        if filter_v != "all" and v != filter_v:
            continue

        tc = r["test_case"]
        js = r.get("judge_scores") or {}
        br = r.get("bot_response") or {}

        with st.expander(
            f"{verdict_emoji(v)} {tc['id']} — {tc['query'][:50]} "
            f"(score: {float(js.get('overall', 0)):.2f})"
        ):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Категория:** `{tc.get('category')}`")
                st.markdown(f"**Intent бота:** `{br.get('intent_detected')}`")
                st.markdown(f"**Latency:** {br.get('latency_ms', 0):.0f}ms")
            with col2:
                if js:
                    st.markdown(f"**Overall:** {float(js.get('overall', 0)):.2f}")
                    st.markdown(f"**Correctness:** {float(js.get('correctness', 0)):.2f}")
                    st.markdown(f"**Reasoning:** {str(js.get('reasoning', ''))[:150]}")

            answer = br.get("answer", "")
            if answer:
                st.markdown("**Ответ бота:**")
                st.code(str(answer)[:500], language=None)


# ── TAB 5: Diagnoses ────────────────────────
def tab_diagnoses(results):
    st.subheader("🩺 Диагнозы ошибок (Debug Analyzer)")

    failed_with_diag = [
        r for r in results
        if r.get("verdict") == "failed" and r.get("debug_analysis")
    ]

    if not failed_with_diag:
        st.success("Нет failed кейсов!")
        return

    st.caption("Root cause + suggested fix для каждой ошибки")

    for r in sorted(
        failed_with_diag,
        key=lambda x: float((x.get("judge_scores") or {}).get("overall", 0)),
    ):
        da = r["debug_analysis"]
        tc = r["test_case"]
        et = da.get("error_type", "?")
        if et.startswith("ErrorType."):
            et = et.split(".", 1)[1]

        with st.error(f"**{tc['id']}** — [{et}]"):
            st.markdown(f"**Root Cause:** {da.get('root_cause', '?')}")
            st.markdown(f"**Suggested Fix:** {da.get('suggested_fix', '?')}")
            ev = da.get("evidence", "")
            if ev:
                st.code(str(ev)[:300], language=None)


# ── MAIN ────────────────────────────────────
def main():
    data = load_results()

    st.title("📊 AI Telecom Quality Platform — Eval Dashboard")

    if data is None:
        st.warning("Нет результатов. Запустите: `python -u scripts/run_eval.py`")
        st.info("Или demo: `python scripts/make_demo_results.py`")
        return

    results = [r for r in data["results"] if r]
    st.caption(f"Прогон: {data['timestamp']} | Кейсов: {len(results)}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📈 Overview", "📂 Categories", "🔍 Errors", "📋 Cases", "🩺 Diagnoses"]
    )

    with tab1: tab_overview(results)
    with tab2: tab_categories(results)
    with tab3: tab_errors(results)
    with tab4: tab_cases(results)
    with tab5: tab_diagnoses(results)


main()
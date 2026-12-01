import os
import json
import hashlib
from pathlib import Path

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

import src  
import report_pdf  
import re


report_pdf.start() 

ai_tab = src.main(include_ai=True)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
api_key = os.getenv("GOOGLE_API_KEY")

REPORT_DIR = Path(__file__).resolve().parent.parent / "report"
REPORT_DIR.mkdir(exist_ok=True)

if not api_key:
    st.error("No GOOGLE_API_KEY found. Put it in the .env file in the project folder.")
    st.stop()

MODEL = "gemini-3.5-flash-lite"  

llm = ChatGoogleGenerativeAI(
    model=MODEL,
    temperature=0.1,
    api_key=api_key,
    max_retries=2,  # retry a busy model (503), but not so often that it eats the daily quota
)

# AI answers are saved here, so refreshing or restarting the app does not
# spend more of the free daily quota. Delete this file to get fresh answers.
CACHE_FILE = REPORT_DIR / "ai_responses.json"

def load_cache():
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def to_text(content):
    """Newer models return a list of parts instead of a string; join the text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                parts.append(part.get("text", ""))
        return "".join(parts)
    return str(content)


def ask_ai(key, prompt):

    key = f"{key}_{hashlib.md5(prompt.encode('utf-8')).hexdigest()[:8]}"
    cache = load_cache()
    if key in cache:
        return to_text(cache[key])
    try:
        answer = to_text(llm.invoke(prompt).content)
    except Exception as e:
        st.warning("The AI model is busy or unavailable right now. Try again later.")
        st.caption(str(e))
        return None
    cache[key] = answer
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return answer


def parse_json(text):
    """Models often wrap JSON in ```json ... ``` fences; strip them before parsing."""
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


PLOT_ICONS = {
    "boxplot": "📦", "box": "📦", "bar": "📊", "histogram": "📶",
    "scatter": "🔵", "heatmap": "🟥", "line": "📈", "violin": "🎻", "pie": "🥧",
}


def shrink_headings(text):
    """Turn the AI's big markdown headings (#, ##, ###) into small ones so they
    don't look bigger than the page's own section headers."""
    return re.sub(r"^#{1,3}\s", "##### ", text, flags=re.MULTILINE)


EVAL_FILE = REPORT_DIR / "ai_evaluations.json"

def load_evaluations():
    if EVAL_FILE.exists():
        try:
            return json.loads(EVAL_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_evaluation(widget_key):
    saved = load_evaluations()
    new_value = st.session_state[widget_key]

    if new_value in (None, "") and saved.get(widget_key):
        return

    saved[widget_key] = new_value
    EVAL_FILE.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")

    backup = EVAL_FILE.with_name("ai_evaluations_backup.json")
    backup.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")

def evaluation_box(key):
    """Accepted / modified / rejected choice plus a justification, for the report.
    Saved to ai_evaluations.json so it survives refreshes and restarts."""
    saved = load_evaluations()
    options = ["Accepted", "Modified", "Rejected"]

    # Restore saved answers whenever a box is missing or has come back empty
    for widget_key, default in [(f"{key}_decision", options[0]), (f"{key}_why", "")]:
        current = st.session_state.get(widget_key)
        if current in (None, "") and saved.get(widget_key):
            st.session_state[widget_key] = saved[widget_key]
        elif widget_key not in st.session_state:
            st.session_state[widget_key] = default

    st.markdown("**📝 My evaluation**")
    st.radio(
        "Decision",
        options,
        horizontal=True,
        key=f"{key}_decision",
        label_visibility="collapsed",
        on_change=save_evaluation,
        args=(f"{key}_decision",),
    )
    st.text_area(
        "Why?",
        key=f"{key}_why",
        placeholder="Explain why you accepted, modified, or rejected the AI's suggestion...",
        height="content",
        on_change=save_evaluation,
        args=(f"{key}_why",),
    )

with ai_tab:
    st.title("AI-Assisted Data Science Report")
    st.write(
        "This synthetic dataset contains 1,980 transaction records from a multi-location "
        "grocery store chain (2023–2025), covering store locations, product categories, "
        "customer purchases, and promotions. Columns include customer_id, store_name, "
        "transaction_date, aisle, product_name, quantity, unit_price, total_amount, "
        "discount_amount, and final_amount."
    )

    df = src.df  # the dataframe is already loaded in src.py

    summary = f"""

    Column types:
    {df.dtypes.to_string()}

    Missing values per column:
    {df.isnull().sum().to_string()}

    Descriptive statistics:
    {df.describe(include='all').transpose().to_string()}
    """

    st.header("1. AI Data Overview")

    overview_prompt = f"""
    You are a data analyst working on a Data Science project on different grocery store pricing by unit.

    Research question: How do grocery prices (unit_price) vary across
    stores? Do grocery stores differ significantly in their prices for the same products?
    Are some grocery stores consistently more expensive than others across different product categories?
    Does the price difference between grocery stores vary by product category?
    

    Analyze the grocery dataset summarized below and give:
    1. A data quality assessment (missing values, suspicious values, possible outliers)
    2. Key insights relevant to how prices vary across stores
    3. Suggestions for further analysis or data collection

    Be specific and refer to actual column names and numbers from the summary.

    Dataset summary:
    {summary}
    """

    with st.spinner("AI is analyzing the dataset..."):
        overview = ask_ai("overview", overview_prompt)

    if overview:
        with st.container(border=True):
            st.caption(f"Generated by {MODEL}")
            st.markdown(shrink_headings(overview))
        evaluation_box("overview")

    # AI interaction 2: suggested EDA plots
    st.header("2. AI-Suggested EDA Plots")

    eda_prompt = f"""
    You are a senior data scientist working on a data science project on different grocery store pricing by unit.

    Research question: How do grocery prices (unit_price) vary across
    stores? Do grocery stores differ significantly in their prices for the same products?
    Are some grocery stores consistently more expensive than others across different product categories?
    Does the price difference between grocery stores vary by product category?

    Dataset summary:
    {summary}

    Suggest a list of exploratory data analysis (EDA) plots that would help answer the research question.
    Rank them from most to least useful. Suggest at least 4 plots, but no more than 6.
    Make sure to include why each plot is useful and what it helps answer.

    Return ONLY a JSON list of EDA plots to generate. Each item must have:
    - "plot_type"  (e.g. "boxplot", "bar", "histogram", "scatter", "heatmap")
    - "columns"    (list of column names from the dataset)
    - "reason"     (one sentence on how it helps answer the research question)
    """

    with st.spinner("AI is suggesting plots..."):
        eda_text = ask_ai("eda_plots", eda_prompt)

    if eda_text:
        plots = parse_json(eda_text)
        if isinstance(plots, dict):         
            plots = next((v for v in plots.values() if isinstance(v, list)), [plots])

        if plots:
            st.caption(f"Generated by {MODEL} · {len(plots)} plots suggested")
            grid = st.columns(2)
            for i, plot in enumerate(plots):
                plot_type = str(plot.get("plot_type", "plot"))
                icon = PLOT_ICONS.get(plot_type.lower(), "📈")
                cols = plot.get("columns", [])
                if isinstance(cols, str):
                    cols = [cols]
                with grid[i % 2].container(border=True):
                    st.markdown(f"#### {icon} {i + 1}. {plot_type.title()}")
                    st.markdown(" ".join(f"`{c}`" for c in cols))
                    st.write(plot.get("reason", ""))
        else:
            st.markdown(shrink_headings(eda_text)) 

        evaluation_box("eda")


    # AI interaction 3: statistical tests suggestions
    st.header("3. AI-Suggested Statistical Tests")

    stats_prompt = f"""
    You are a statistician helping a student on a data science project.

    Research questions:
    1. Do grocery stores differ significantly in their prices (unit_price) for the same products?
    2. Are some grocery stores consistently more expensive than others across product categories?
    3. Does the price difference between stores vary by product category?

    Project requirement: perform at least one formal statistical test (e.g. t-test, ANOVA,
    Chi-square test, correlation analysis). For each test state the null
    hypothesis, explain why the test is appropriate, report the test statistic and p-value,
    and interpret the result.

    Dataset summary:
    {summary}

    Suggest the most suitable statistical tests, ranked from most to least important.
    Prefer simple, standard tests. Mention key assumptions and a fallback test if they fail.
    Suggest at least 3 tests, but no more than 6.

    Return ONLY a JSON list. Each item must have:
    - "test": name of the test
    - "question": which research question it answers
    - "null_hypothesis": the H0 in plain words
    - "alternative_hypothesis": the H1 in plain words
    - "columns": list of column names used
    - "why": one sentence on why this test fits
    - "assumptions": short list of assumptions to check
    - "fallback": a test to use if the assumptions are not met
    """

    with st.spinner("AI is suggesting statistical tests..."):
        stats_text = ask_ai("stats_tests", stats_prompt)

    if stats_text:
        tests = parse_json(stats_text)
        if isinstance(tests, dict):
            tests = next((v for v in tests.values() if isinstance(v, list)), [tests])

        if tests:
            st.caption(f"Generated by {MODEL} · {len(tests)} tests suggested")
            for i, t in enumerate(tests, 1):
                with st.container(border=True):
                    st.markdown(f"#### Test {i}. {t.get('test', 'Test')}")
                    if t.get("question"):
                        st.markdown(f"**Answers:** {t['question']}")
                    st.markdown(f"**H₀:** {t.get('null_hypothesis', '-')}  \n"
                                f"**H₁:** {t.get('alternative_hypothesis', '-')}")
                    cols = t.get("columns", [])
                    if isinstance(cols, str):
                        cols = [cols]
                    if cols:
                        st.markdown("**Columns:** " + " ".join(f"`{c}`" for c in cols))
                    if t.get("why"):
                        st.markdown(f"**Why:** {t['why']}")
                    assumptions = t.get("assumptions", [])
                    if isinstance(assumptions, str):
                        assumptions = [assumptions]
                    if assumptions:
                        st.markdown("**Assumptions:** " + "; ".join(str(a) for a in assumptions))
                    if t.get("fallback"):
                        st.markdown(f"**If assumptions fail:** {t['fallback']}")
        else:
            st.markdown(shrink_headings(stats_text))

        evaluation_box("stats")

    # AI interaction 4: machine learning suggestions
    st.header("4. AI-Suggested Machine Learning Approach")

    ml_prompt = f"""
    You are a senior machine learning engineer helping a student whose working on a data science project.

    Research question: Do grocery stores differ in their prices (unit_price) for the same
    products, and are some stores consistently more expensive across product categories?

    Project requirement: implement ONE baseline machine learning model (e.g. Logistic
    Regression, Decision Tree, Linear Regression) and ONE more advanced model (e.g. Random
    Forest, XGBoost, LightGBM, Neural Network).

    Dataset summary:
    {summary}

    Recommend a machine learning setup that helps answer the research question.
    Mention what is important to predict (target) and what features to use. Suggest a baseline model and an advanced model,
    and explain why each is appropriate. Suggest evaluation metrics to report. 
    Recommend at least 3 features, but no more than 10. Please list it from best and most simple to least important.
    Watch out for data leakage: columns calculated from the target must not be used as features.

    Return ONLY a JSON object with these keys:
    - "task_type": "regression" or "classification"
    - "target": the column to predict
    - "features": list of column names to use as inputs
    - "exclude": list of objects with "column" and "reason" for columns that must NOT be used
    - "baseline_model": object with "name" and "why"
    - "advanced_model": object with "name" and "why"
    - "metrics": list of evaluation metrics to report
    - "how_it_answers_question": one or two sentences linking the models to the research question
    """

    with st.spinner("AI is suggesting a machine learning approach..."):
        ml_text = ask_ai("ml_suggestion", ml_prompt)

    if ml_text:
        ml = parse_json(ml_text)
        if isinstance(ml, list) and ml and isinstance(ml[0], dict):
            ml = ml[0]

        if isinstance(ml, dict):
            st.caption(f"Generated by {MODEL}")

            c1, c2 = st.columns(2)
            c1.metric("Task type", str(ml.get("task_type", "-")).title())
            c2.metric("Target to predict", str(ml.get("target", "-")))

            m1, m2 = st.columns(2)
            for col, key, label in [(m1, "baseline_model", "Baseline model"),
                                    (m2, "advanced_model", "Advanced model")]:
                model = ml.get(key, {})
                if isinstance(model, str):
                    model = {"name": model}
                with col.container(border=True):
                    st.markdown(f"#### {' ' if key == 'baseline_model' else ' '} {label}: {model.get('name', '-')}")
                    st.write(model.get("why", ""))

            with st.container(border=True):
                st.markdown("** Features to use**")
                st.markdown(" ".join(f"`{f}`" for f in ml.get("features", [])) or "-")

                st.markdown("** Columns to exclude**")
                for item in ml.get("exclude", []):
                    if isinstance(item, dict):
                        st.markdown(f"- `{item.get('column', '')}`: {item.get('reason', '')}")
                    else:
                        st.markdown(f"- `{item}`")

                st.markdown("** Metrics to report**")
                st.markdown(", ".join(str(m) for m in ml.get("metrics", [])) or "-")

            if ml.get("how_it_answers_question"):
                st.info(f"**How this answers the research question:** {ml['how_it_answers_question']}")
        else:
            st.markdown(shrink_headings(ml_text))  # fall back to raw text

        evaluation_box("ml")

    # AI interaction 5: conclusion based on the project's actual results
    st.header("5. AI-Drafted Conclusion")

    project_results = report_pdf.get_report_text(skip=("AI", "Conclusion"))

    conclusion_prompt = f"""
    You are a data scientist helping a student whose writing the conclusion of project report.

    Research questions:
    1. Do grocery stores differ significantly in their prices (unit_price) for the same products?
    2. Are some grocery stores consistently more expensive than others across product categories?
    3. Does the price difference between stores vary by product category?

    Below are the project's ACTUAL results, copied from the analysis app (data cleaning,
    hypothesis tests with statistics and p-values, machine learning results, and figure
    interpretations). Base the conclusion ONLY on these results; do not invent numbers.

    Project results:
    {project_results}

    Write a conclusion in markdown with these sections:
    1. Answer to each research question (cite the relevant test, statistic, and p-value)
    2. What the machine learning results add
    3. Limitations of the data and the analysis
    4. Recommendations or next steps

    Keep it clear and concise.
    """

    if not project_results:
        st.info("The project results are not available yet, so the conclusion cannot be drafted.")
    else:
        with st.spinner("AI is drafting a conclusion..."):
            conclusion = ask_ai("conclusion", conclusion_prompt)

        if conclusion:
            with st.container(border=True):
                st.caption(f"Generated by {MODEL} · based on the results in the other tabs")
                st.markdown(shrink_headings(conclusion))
            evaluation_box("conclusion")


report_pdf.finish(
    REPORT_DIR / "Final Streamlit Report.pdf",
    github_url="https://github.com/libby-zou/Data-Science-Project",
)
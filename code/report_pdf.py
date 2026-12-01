import hashlib
import io
import re
import threading
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

MAX_TABLE_ROWS = 25

if not hasattr(DeltaGenerator, "_report_state"):
    DeltaGenerator._report_state = threading.local() 
_state = DeltaGenerator._report_state

def _rec():
    return getattr(_state, "rec", None)


def _add(kind, payload):
    rec = _rec()
    if rec is not None:
        rec["sections"].setdefault(rec["current"], []).append((kind, payload))


def _table(data):
    """Snapshot a table as a list of string rows (header first)."""
    if isinstance(data, pd.Series):
        data = data.to_frame()
    if isinstance(data, np.ndarray) and data.ndim == 2:
        data = pd.DataFrame(data)
    df = data
    total = len(df)
    df = df.head(MAX_TABLE_ROWS)
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    rows = [[str(c) for c in df.columns]]
    for _, r in df.iterrows():
        rows.append([_fmt(v) for v in r.tolist()])
    note = f"(showing first {MAX_TABLE_ROWS} of {total:,} rows)" if total > MAX_TABLE_ROWS else ""
    return rows, note


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return ""
        if float(v).is_integer():
            return f"{int(v):,}"
        return f"{v:.4f}" if abs(v) < 1 else f"{v:,.2f}"
    if v is None or (not isinstance(v, (list, tuple, np.ndarray)) and pd.isna(v)):
        return ""
    return str(v)


def _text_of(value):
    if isinstance(value, (list, tuple, np.ndarray, pd.Index, pd.api.extensions.ExtensionArray)):
        return ", ".join(str(x) for x in value)
    return str(value)


def _record(name, args, kwargs, result):
    if name == "write":
        text_parts = []
        for a in args:
            if isinstance(a, (pd.DataFrame, pd.Series)) or (isinstance(a, np.ndarray) and a.ndim == 2):
                if text_parts:
                    _add("md", " ".join(text_parts))
                    text_parts = []
                _add("table", _table(a))
            else:
                text_parts.append(_text_of(a))
        if text_parts:
            _add("md", " ".join(text_parts))
    elif name in ("markdown", "caption"):
        body = args[0] if args else kwargs.get("body", "")
        _add("caption" if name == "caption" else "md", str(body))
    elif name in ("title", "header", "subheader"):
        level = {"title": 1, "header": 2, "subheader": 3}[name]
        _add("md", "#" * level + " " + str(args[0] if args else kwargs.get("body", "")))
    elif name in ("success", "info", "warning", "error"):
        _add("box:" + name, str(args[0] if args else kwargs.get("body", "")))
    elif name == "metric":
        label = args[0] if args else kwargs.get("label", "")
        value = args[1] if len(args) > 1 else kwargs.get("value", "")
        _add("md", f"**{label}:** {value}")
    elif name == "dataframe":
        data = args[0] if args else kwargs.get("data")
        if data is not None:
            _add("table", _table(data))
    elif name == "json":
        import json
        body = args[0] if args else kwargs.get("body")
        _add("code", json.dumps(body, indent=2, default=str) if not isinstance(body, str) else body)
    elif name == "pyplot":
        fig = args[0] if args else kwargs.get("fig")
        if fig is not None:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            _add("image", buf.getvalue())
    elif name == "radio":
        label = args[0] if args else kwargs.get("label", "")
        _add("md", f"**{label}:** {result}")
    elif name == "text_area":
        label = args[0] if args else kwargs.get("label", "")
        _add("md", f"**{label}** {result if result else '(not filled in yet)'}")
    elif name == "divider":
        _add("divider", "")


RECORDED = ["write", "markdown", "caption", "title", "header", "subheader", "success",
            "info", "warning", "error", "metric", "dataframe", "json", "pyplot",
            "radio", "text_area", "divider"]


def _wrap(name, fn):
    if getattr(fn, "_report_wrapped", False):
        return fn

    def wrapper(*args, **kwargs):
        state = DeltaGenerator._report_state
        depth = getattr(state, "depth", 0)
        state.depth = depth + 1
        try:
            result = fn(*args, **kwargs)
        finally:
            state.depth = depth
        if depth == 0 and getattr(DeltaGenerator._report_state, "rec", None) is not None:
            # DeltaGenerator methods get `self` as first arg; drop it
            a = args[1:] if args and isinstance(args[0], DeltaGenerator) else args
            try:
                DeltaGenerator._report_record(name, a, kwargs, result)
            except Exception:
                pass  # never break the app because of the PDF
        return result

    wrapper._report_wrapped = True
    return wrapper


class _Tab:
    """Wraps a Streamlit tab so we know which section content belongs to."""

    def __init__(self, tab, name):
        self._tab, self._name = tab, name

    def __enter__(self):
        rec = _rec()
        if rec is not None:
            self._prev = rec["current"]
            rec["current"] = self._name
        return self._tab.__enter__()

    def __exit__(self, *exc):
        rec = _rec()
        if rec is not None:
            rec["current"] = getattr(self, "_prev", "")
        return self._tab.__exit__(*exc)

    def __getattr__(self, item):
        return getattr(self._tab, item)


def _patch():
    for name in RECORDED:
        if hasattr(DeltaGenerator, name):
            setattr(DeltaGenerator, name, _wrap(name, getattr(DeltaGenerator, name)))
        if hasattr(st, name):
            setattr(st, name, _wrap(name, getattr(st, name)))

    orig_tabs = st.tabs
    if not getattr(orig_tabs, "_report_wrapped", False):
        def tabs(names, *args, **kwargs):
            real = orig_tabs(names, *args, **kwargs)
            rec = getattr(DeltaGenerator._report_state, "rec", None)
            if rec is not None:
                rec["order"] = list(names)
            return [DeltaGenerator._report_tab(t, n) for t, n in zip(real, names)]
        tabs._report_wrapped = True
        st.tabs = tabs


_patch()
DeltaGenerator._report_record = _record  # always point at the newest copy of this file
DeltaGenerator._report_tab = _Tab


def start():
    """Call at the very top of the app (right after imports)."""
    _state.rec = {"sections": {}, "current": "", "order": []}
    _state.depth = 0


def get_report_text(skip=("AI",), max_chars=30000):
    """Plain-text version of everything shown so far (text, results, metrics, small tables),
    tab by tab. Tabs whose name contains any word in `skip` are left out.
    Used to give the AI the project's actual results."""
    rec = _rec()
    if rec is None:
        return ""
    out = []
    for name in rec["order"]:
        if any(word in name for word in skip):
            continue
        out.append(f"\n=== {_clean(name)} ===")
        for kind, payload in rec["sections"].get(name, []):
            if kind in ("md", "caption") or kind.startswith("box:"):
                out.append(_clean(payload))
            elif kind == "table":
                rows, _ = payload
                if len(rows) <= 15:
                    out.append("\n".join(" | ".join(r) for r in rows))
    text = "\n".join(t for t in out if t)
    return text[:max_chars]

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍←-⇿]",
)
_EMOJI_KEEP = {"→": "->"}  # arrows that might appear in text


def _clean(text):
    for k, v in _EMOJI_KEEP.items():
        text = text.replace(k, v)
    text = _EMOJI.sub("", text)
    return text.strip()


def _fingerprint(rec):
    h = hashlib.sha256()
    for name in [""] + rec["order"]:
        h.update(name.encode())
        for kind, payload in rec["sections"].get(name, []):
            h.update(kind.encode())
            if isinstance(payload, bytes):
                h.update(hashlib.sha256(payload).digest())
            else:
                h.update(repr(payload).encode())
    return h.hexdigest()


def _build_pdf(rec, path, github_url=None):
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

    class ReportPDF(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font("DejaVu", size=8)
            self.set_text_color(130, 130, 130)
            self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="C")
            self.set_text_color(0, 0, 0)

    pdf = ReportPDF(format="letter")
    pdf.set_auto_page_break(True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_font("DejaVu", "", str(font_dir / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(font_dir / "DejaVuSans-Bold.ttf"))
    pdf.add_font("DejaVu", "I", str(font_dir / "DejaVuSans-Oblique.ttf"))
    pdf.add_font("DejaVu", "BI", str(font_dir / "DejaVuSans-BoldOblique.ttf"))
    pdf.set_font("DejaVu", size=10)

    def md_line(line, size=10):
        line = line.replace("`", "").replace("--", "–").replace("__", "")
        pdf.set_font("DejaVu", size=size)
        pdf.multi_cell(0, size * 0.5, line, markdown=True, align="L", new_x="LMARGIN", new_y="NEXT")

    def heading(text, level):
        size = {1: 18, 2: 15, 3: 13, 4: 11.5}.get(level, 10.5)
        pdf.ln(2 if level > 2 else 4)
        pdf.set_font("DejaVu", "B", size)
        pdf.multi_cell(0, size * 0.5, text.replace("**", "").replace("`", ""),
                       align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
        pdf.set_font("DejaVu", size=10)

    def markdown_block(text):
        for raw in _clean(text).split("\n"):
            line = raw.rstrip()
            if not line.strip():
                pdf.ln(2)
                continue
            if re.fullmatch(r"\s*[-*_]{3,}\s*", line):
                pdf.ln(1)
                continue
            m = re.match(r"^(#{1,6})\s+(.*)", line.strip())
            if m:
                heading(m.group(2), len(m.group(1)))
                continue
            m = re.match(r"^(\s*)[-*+]\s+(.*)", line)
            if m:
                indent = 4 + 4 * (len(m.group(1)) // 2)
                pdf.set_x(pdf.l_margin + indent)
                pdf.set_font("DejaVu", size=10)
                pdf.multi_cell(pdf.epw - indent, 5, "• " + m.group(2).replace("`", "").replace("--", "–"),
                               markdown=True, align="L", new_x="LMARGIN", new_y="NEXT")
                continue
            m = re.match(r"^(\s*)(\d+[.)])\s+(.*)", line)
            if m:
                indent = 4 + 4 * (len(m.group(1)) // 2)
                pdf.set_x(pdf.l_margin + indent)
                pdf.set_font("DejaVu", size=10)
                pdf.multi_cell(pdf.epw - indent, 5, f"{m.group(2)} " + m.group(3).replace("`", "").replace("--", "–"),
                               markdown=True, align="L", new_x="LMARGIN", new_y="NEXT")
                continue
            md_line(line.strip())

    def table(rows, note):
        ncols = len(rows[0])
        size = 8 if ncols <= 5 else 7 if ncols <= 8 else 6 if ncols <= 11 else 5
        pdf.set_font("DejaVu", size=size)
        pdf.ln(1)
        with pdf.table(
            width=pdf.epw,
            line_height=size * 0.55,
            text_align="LEFT",
            borders_layout="HORIZONTAL_LINES",
            headings_style=FontFace(emphasis="BOLD", fill_color=(235, 241, 250)),
        ) as t:
            for i, r in enumerate(rows):
                row = t.row()
                for cell in r:
                    row.cell(_clean(cell))
        if note:
            pdf.set_font("DejaVu", "I", 8)
            pdf.cell(0, 5, note, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", size=10)
        pdf.ln(2)

    colors = {"success": (225, 243, 230), "info": (225, 236, 250),
              "warning": (252, 243, 220), "error": (252, 228, 228)}

    def box(kind, text):
        pdf.set_fill_color(*colors.get(kind, (240, 240, 240)))
        pdf.set_font("DejaVu", size=10)
        pdf.ln(1)
        pdf.multi_cell(0, 5, _clean(text).replace("`", "").replace("--", "–"),
                       markdown=True, fill=True, padding=2, align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    def render(items):
        for kind, payload in items:
            if kind == "md":
                markdown_block(payload)
            elif kind == "caption":
                pdf.set_font("DejaVu", "I", 8.5)
                pdf.set_text_color(90, 90, 90)
                pdf.multi_cell(0, 4.5, _clean(payload).replace("`", ""), align="L", new_x="LMARGIN", new_y="NEXT")
                pdf.set_text_color(0, 0, 0)
                pdf.set_font("DejaVu", size=10)
                pdf.ln(1)
            elif kind == "table":
                table(*payload)
            elif kind.startswith("box:"):
                box(kind[4:], payload)
            elif kind == "code":
                pdf.set_font("DejaVu", size=8)
                pdf.multi_cell(0, 4, _clean(payload), align="L", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("DejaVu", size=10)
            elif kind == "image":
                pdf.ln(2)
                pdf.image(io.BytesIO(payload), w=pdf.epw)
                pdf.ln(2)
            elif kind == "divider":
                pdf.ln(2)

    pdf.add_page()
    render(rec["sections"].get("", []))
    pdf.set_font("DejaVu", "I", 9)
    pdf.cell(0, 6, f"Generated {datetime.now():%B %d, %Y at %I:%M %p}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("DejaVu", "B", 13)
    pdf.cell(0, 8, "Contents", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=11)
    for i, name in enumerate(rec["order"], 1):
        pdf.cell(0, 6.5, f"{i}. {_clean(name)}", new_x="LMARGIN", new_y="NEXT")

    for i, name in enumerate(rec["order"], 1):
        pdf.add_page()
        pdf.set_font("DejaVu", "B", 20)
        pdf.multi_cell(0, 10, f"{i}. {_clean(name)}", align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(37, 125, 224)
        pdf.set_line_width(0.6)
        pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.l_margin + pdf.epw, pdf.get_y() + 1)
        pdf.ln(5)
        pdf.set_font("DejaVu", size=10)
        render(rec["sections"].get(name, []))

    if github_url:
        pdf.ln(8)
        pdf.set_draw_color(200, 200, 200)
        pdf.set_line_width(0.3)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + pdf.epw, pdf.get_y())
        pdf.ln(4)
        pdf.set_font("DejaVu", "B", 12)
        pdf.cell(0, 7, "Project Source Code", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", size=10)
        pdf.cell(0, 6, "The full code and data for this project are available on GitHub:",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(37, 125, 224)
        pdf.set_font("DejaVu", size=10)
        pdf.cell(0, 6, github_url, link=github_url, new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)

    pdf.output(str(path))


def finish(path, github_url=None):
    """Call at the very end of the app. Shows a sidebar button that builds the PDF.
    The sidebar also says whether the PDF is up to date with what the app shows."""
    rec = _rec()
    _state.rec = None
    if rec is None:
        return

    path = Path(path)
    hash_file = path.with_name("." + path.stem.replace(" ", "_") + ".hash")
    fingerprint = _fingerprint(rec) + (github_url or "")
    old = hash_file.read_text().strip() if hash_file.exists() else ""
    up_to_date = path.exists() and fingerprint == old

    st.sidebar.markdown("### 📄 PDF report")
    if st.sidebar.button("Generate PDF report", type="primary", width="stretch"):
        try:
            with st.sidebar:
                with st.spinner("Building PDF..."):
                    _build_pdf(rec, path, github_url)
            hash_file.write_text(fingerprint)
            up_to_date = True
            st.sidebar.success(f"Saved: {path.name}")
        except PermissionError:
            st.sidebar.warning(f"Couldn't save {path.name}. Close it if it's open in a PDF viewer, then try again.")
        except Exception as e:
            st.sidebar.warning(f"Couldn't build the PDF: {e}")
    elif up_to_date:
        st.sidebar.info("The PDF is up to date with the app.")
    elif path.exists():
        st.sidebar.warning("The app has changed since the last PDF. Press the button to update it.")
    else:
        st.sidebar.caption("No PDF yet. Press the button to create it.")

    if path.exists():
        st.sidebar.download_button("⬇Download PDF", path.read_bytes(),
                                   file_name=path.name, mime="application/pdf",
                                   width="stretch")
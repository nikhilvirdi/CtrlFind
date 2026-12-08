"""Interactive demo: paste a problem statement, get ranked Python solutions.

  python demo.py        then open http://127.0.0.1:7860

A locally generated training version store can supply version scopes.
"""
from __future__ import annotations

import html
import os
import random
import time

import numpy as np

from src.config import DEFAULT_K, TRAINING_VERSIONS_DIR
from src.data import load_corpus, validate_training_version_store
from src.encoder import E5
from src.evolution import History
from src.ranking import passers_first, similarity_order
from src.execute import VerificationOutcome, allows_trailing_padding, parse_example, verify
from src.versions import VersionStore
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pygments.styles import get_all_styles

_STYLE = "github-dark" if "github-dark" in set(get_all_styles()) else "monokai"
_LEXER = PythonLexer()
_FMT = HtmlFormatter(style=_STYLE, noclasses=True, nowrap=True)


def _highlight(code: str) -> str:
    return highlight(code, _LEXER, _FMT)


SHOW = 10         # results rendered on the page
CODE_LINES = 40    # lines of code shown per result
ALL = "All versions"

print("loading dataset and model...")
E = E5()
DEMO_EXAMPLES = (
    "Read one integer and print its double.\n\n-----Example-----\nInput\n7\nOutput\n14",
    "Read two integers and print the larger value.\n\n-----Example-----\nInput\n3 9\nOutput\n9",
)

# The searchable pool: every version's entries, or just the original corpus.
STORE = VersionStore(TRAINING_VERSIONS_DIR)
if STORE.exists():
    validate_training_version_store(TRAINING_VERSIONS_DIR)
    HIST = History(STORE, E)
    POOL_IDS = [e.doc_id for e in HIST.entries]
    POOL_TEXT = [e.text for e in HIST.entries]
    POOL_VERS = [e.versions for e in HIST.entries]
    POOL_EMB = HIST.emb
    SCOPES = {v: HIST.rows[v] for v in reversed(HIST.names)}
    SCOPES[ALL] = np.arange(len(POOL_IDS))
    TIE_KEYS = HIST.tie_keys
    print(f"versions: {', '.join(HIST.names)}, {len(POOL_IDS)} distinct entries, "
          f"{HIST.encoded} encoded now, {HIST.build_seconds:.0f}s")
else:
    HIST = None
    corpus = load_corpus()
    POOL_IDS, POOL_TEXT = corpus.doc_ids, corpus.doc_texts
    TIE_KEYS = dict(enumerate(POOL_IDS))
    POOL_VERS = [["original"]] * len(POOL_IDS)
    POOL_EMB, n_new = E.encode_docs(corpus.retrieval_texts)
    SCOPES = {"Original": np.arange(len(POOL_IDS))}
    if n_new:
        E.save()
    print(f"index: {len(POOL_IDS)} snippets, no version history")
print(f"device {E.device}")

_VERDICTS: dict[tuple[int, str, str, str, bool], bool] = {}

VERDICT_TEXT = {
    "passed": "Produced the expected output",
    "failed": "Wrong output or crashed",
    "unavailable": "Execution could not be verified",
    "skipped": "Not run",
}


def _card(rank, i, score, verdict, was) -> str:
    lines = POOL_TEXT[i].splitlines()
    code = "\n".join(lines[:CODE_LINES])
    if len(lines) > CODE_LINES:
        code += f"\n# ... {len(lines) - CODE_LINES} more lines"
    tags = []
    if was and was != rank:
        tags.append(f'<span class="moved">was {was}</span>')
    vers = ", ".join(POOL_VERS[i]) if HIST else ""
    where = f"{html.escape(POOL_IDS[i])}" + (f" in {vers}" if vers else "")
    return (
        f'<article class="hit {verdict}">'
        f'<header><span class="rank">{rank}</span>'
        f'<span class="verdict">{VERDICT_TEXT[verdict]}</span>{"".join(tags)}'
        f'<span class="meta">{where}, similarity {score:.3f}</span></header>'
        f'<pre><code>{_highlight(code)}</code></pre></article>'
    )


def search(query: str, scope: str, k: int, do_verify: bool):
    query = (query or "").strip()
    if not query:
        return "Paste a problem statement, or load a demo example.", ""
    k = int(k)
    rows = SCOPES[scope]

    t = time.perf_counter()
    q_emb, _ = E.encode_queries([query])
    t_encode = time.perf_counter() - t

    t = time.perf_counter()
    sims = POOL_EMB[rows] @ q_emb[0]
    score = {int(rows[j]): float(sims[j]) for j in range(len(rows))}
    order = similarity_order(score, tie_keys=TIE_KEYS)
    t_search = time.perf_counter() - t

    cand = order[:k]
    before = {i: r for r, i in enumerate(cand, 1)}
    verdicts, t_verify, note, reused = {}, 0.0, "", 0
    example = parse_example(query) if do_verify else None
    if do_verify and example is None:
        note = "No example input and output found in the query, so results keep the similarity order."
    if example:
        padding = allows_trailing_padding(query)
        ex_key = (*example, padding)
        cache_keys = {i: (i, POOL_TEXT[i], *ex_key) for i in cand}
        todo = [i for i in cand if cache_keys[i] not in _VERDICTS]
        reused = len(cand) - len(todo)
        failed_capture = set()
        if todo:
            t = time.perf_counter()
            outcomes = verify([POOL_TEXT[i] for i in todo], example, allow_trailing_padding=padding, detailed=True)
            for i, outcome in zip(todo, outcomes, strict=True):
                if outcome is VerificationOutcome.INFRASTRUCTURE_ERROR:
                    failed_capture.add(i)
                else:
                    _VERDICTS[cache_keys[i]] = outcome is VerificationOutcome.PASS
            t_verify = time.perf_counter() - t
        passed = {i: _VERDICTS.get(cache_keys[i], False) for i in cand}
        verdicts = {i: ("unavailable" if i in failed_capture else "passed" if ok else "failed")
                    for i, ok in passed.items()}
        if failed_capture:
            note = f"Execution could not verify {len(failed_capture)} candidate(s). These results were not cached."
        ranked = passers_first(cand, {i for i in passed if passed[i]})
    else:
        ranked = cand

    n_pass = sum(v == "passed" for v in verdicts.values())
    stats = (
        "| | |\n|---|---|\n"
        f"| Encode query | {t_encode*1000:.0f} ms |\n"
        f"| Search {len(rows):,} snippets | {t_search*1000:.1f} ms |\n"
        + (f"| Run top {k} on the example | {t_verify:.2f} s, {n_pass} produced the expected output"
           + (f", {reused} reused from earlier runs" if reused else "") + " |\n"
           if example else "")
    )
    if note:
        stats += f"\n{note}"

    cards = "".join(
        _card(r, i, score[i], verdicts.get(i, "skipped"), before.get(i))
        for r, i in enumerate(ranked[:SHOW], 1)
    )
    return stats, cards


def load_example(idx):
    return DEMO_EXAMPLES[int(idx or 0) % len(DEMO_EXAMPLES)]


def random_example():
    i = random.randrange(len(DEMO_EXAMPLES))
    return i, DEMO_EXAMPLES[i]


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Jost:wght@500;600;700&display=swap');
.hit { background: #111827; color: #E5E7EB; border-left: 3px solid #4B5563;
       border-radius: 4px; padding: 0.7rem 0.9rem; margin: 0 0 1rem; }
.hit.passed { border-left-color: #2DD4BF; }
.hit.failed { border-left-color: #374151; }
.hit header { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: baseline;
              margin-bottom: 0.4rem; font-size: 0.92rem; }
.hit .rank { font-weight: 600; font-size: 1.15rem; color: #F9FAFB; min-width: 1.6rem; }
.hit.passed .verdict { color: #2DD4BF; font-weight: 700; }
.hit.failed .verdict, .hit.skipped .verdict { color: #9CA3AF; }
.hit .moved { color: #9CA3AF; }
.hit .meta { color: #6B7280; margin-left: auto; }
.hit pre { background: #0D1117; color: #E6EDF3; line-height: 1.5; font-size: 0.84rem;
           padding: 0.75rem 0.9rem; border-radius: 4px; max-height: 22rem;
           overflow: auto; margin: 0;
           font-family: "JetBrains Mono", ui-monospace, monospace;
           font-variant-ligatures: none; }
.hit pre code { background: transparent; color: inherit; font-family: inherit; }
#intro h1 { font-family: "Jost", system-ui, sans-serif;
            font-weight: 600; letter-spacing: -0.01em; }
"""


def build_ui():
    import gradio as gr

    theme = gr.themes.Base(
        primary_hue="teal", neutral_hue="slate",
        font=[gr.themes.GoogleFont("Manrope"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )
    scopes = list(SCOPES)
    default_scope = scopes[-2] if HIST else scopes[0]   # the original version
    with gr.Blocks(title="Find the code that solves it") as app:
        gr.Markdown(
            "# Find the code that solves it\n"
            "Paste a programming problem. Python solutions are ranked by meaning first, "
            "then the top candidates are run on the problem's own example, and any that "
            "print the expected output move to the top.",
            elem_id="intro",
        )
        with gr.Row():
            with gr.Column(scale=5):
                query = gr.Textbox(label="Problem statement", lines=16,
                                   placeholder="Paste a problem, including its example input and output")
                with gr.Row():
                    idx = gr.Number(label="Demo example", value=0, precision=0, minimum=0,
                                    maximum=len(DEMO_EXAMPLES) - 1)
                    load_btn = gr.Button("Load problem")
                    rand_btn = gr.Button("Load a random problem")
                scope = gr.Radio(scopes, value=default_scope, label="Search in",
                                 visible=bool(HIST))
                k = gr.Slider(10, 100, value=DEFAULT_K, step=10, label="Candidates to run")
                do_verify = gr.Checkbox(value=False, label="Run candidates on the example")
                run_btn = gr.Button("Find solutions", variant="primary")
                stats = gr.Markdown()
            with gr.Column(scale=7):
                results = gr.HTML()

        load_btn.click(load_example, [idx], [query])
        rand_btn.click(random_example, None, [idx, query])
        run_btn.click(search, [query, scope, k, do_verify], [stats, results])
    return app, theme


if __name__ == "__main__":
    app, theme = build_ui()
    app.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=7860,
               theme=theme, css=CSS)

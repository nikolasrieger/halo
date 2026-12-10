"""Render a self-contained evidence report from saved summaries and optional paired analysis."""

import argparse
import html
import json
from pathlib import Path

INTERACTION = """
<script type="text/javascript">
(() => {
  const budget = document.getElementById('budget');
  const outcome = document.getElementById('outcome');
  const examples = Array.from(document.querySelectorAll('.example'));
  const update = () => {
    const cap = budget.value;
    document.querySelectorAll('[data-budget]').forEach(cell => {
      cell.hidden = cap !== 'all' && cell.dataset.budget !== cap;
    });
    let shown = 0;
    examples.forEach(item => {
      const b = item.dataset.baseCorrect === 'true' && item.dataset.baseFinished === 'true'
        && (cap === 'all' || Number(item.dataset.baseTokens) <= Number(cap));
      const c = item.dataset.candidateCorrect === 'true' && item.dataset.candidateFinished === 'true'
        && (cap === 'all' || Number(item.dataset.candidateTokens) <= Number(cap));
      const category = b && c ? 'bothcorrect' : b ? 'regressions' : c ? 'gains' : 'bothfail';
      item.hidden = outcome.value !== 'all' && category !== outcome.value;
      if (!item.hidden) shown += 1;
    });
    const count = document.getElementById('example-count');
    if (count) count.textContent = `${shown} of ${examples.length} paired examples shown.`;
  };
  budget.addEventListener('change', update);
  outcome.addEventListener('change', update);
  document.querySelectorAll('.js-controls').forEach(item => { item.hidden = false; });
  update();
})();
</script>
"""


def escape(value):
    return html.escape(str(value))


def read_paired_examples(baseline_path, candidate_path):
    runs = []
    for path in (baseline_path, candidate_path):
        indexed = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["id"]), str(row.get("seed", "")))
            if key in indexed:
                raise ValueError("Example files need unique item and seed keys")
            if not isinstance(row.get("correct"), bool) or not isinstance(row.get("finished"), bool):
                raise ValueError("Examples require boolean correct and finished values")
            if isinstance(row.get("num_tokens"), bool) or not isinstance(row.get("num_tokens"), int):
                raise ValueError("Examples require integer token counts")
            indexed[key] = row
        runs.append(indexed)
    baseline, candidate = runs
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Example files must contain the same nonempty item and seed sets")
    examples = []
    for key in sorted(baseline):
        before, after = baseline[key], candidate[key]
        if not before.get("prompt") or "answer" not in before:
            raise ValueError("Examples need prompt text and a gold answer")
        if before["prompt"] != after.get("prompt") or before["answer"] != after.get("answer"):
            raise ValueError("Paired example prompts and gold answers must match")
        examples.append({"id": key[0], "seed": key[1], "baseline": before, "candidate": after})
    return examples


def render_examples(examples):
    if not examples:
        return ""
    cards = []
    for example in examples:
        before, after = example["baseline"], example["candidate"]
        attributes = []
        replies = []
        for prefix, label, row in (("base", "Base", before), ("candidate", "Round 2", after)):
            for field in ("correct", "finished"):
                attributes.append(f'data-{prefix}-{field}="{str(row[field]).lower()}"')
            attributes.append(f'data-{prefix}-tokens="{int(row["num_tokens"])}"')
            replies.append(
                f"<section><h3>{label}</h3><p>{int(row['num_tokens'])} tokens · "
                f"EOS {'reached' if row['finished'] else 'not reached'} · "
                f"boxed answer {'correct' if row['correct'] else 'incorrect or missing'}</p>"
                f"<pre>{escape(row.get('text', 'Reply text not recorded'))}</pre></section>"
            )
        cards.append(
            f'<details class="example" {" ".join(attributes)}><summary>{escape(example["id"])} · '
            f"{int(before['num_tokens'])} → {int(after['num_tokens'])} tokens</summary>"
            f"<h3>Prompt</h3><p>{escape(before['prompt'])}</p>"
            f"<p>Gold answer: <code>{escape(before['answer'])}</code></p>"
            '<div class="replies">' + "".join(replies) + "</div></details>"
        )
    return (
        "<h2>Every paired example</h2><p>All paired IDs appear in deterministic sorted order. "
        "No examples were selected by hand. Gains and regressions refer to correctness within the selected "
        "budget, not unconstrained capability. With all budgets visible, filters use the recorded generation cap.</p>"
        '<p id="example-count" role="status">' + str(len(examples)) + " paired examples.</p>" + "".join(cards)
    )


def render_report(summaries, analysis=None):
    budgets = sorted({int(budget) for _, _, summary in summaries for budget in summary.get("accuracy_by_budget", {})})
    rows = []
    for label, _path, summary in summaries:
        accuracy = summary.get("accuracy_by_budget", {})
        cells = [
            escape(label),
            escape(summary.get("completions", "not recorded")),
            escape(summary.get("seed", "unknown")),
        ]
        accuracy_cells = []
        for budget in budgets:
            value = accuracy.get(str(budget))
            score = f"{100 * value:.1f}%" if isinstance(value, (int, float)) else "not recorded"
            bar = (
                f'<span class="bar" style="width:{100 * value:.2f}%"></span>'
                if isinstance(value, (int, float))
                else ""
            )
            accuracy_cells.append(f'<td data-budget="{budget}"><span>{score}</span>{bar}</td>')
        tokens = summary.get("mean_tokens")
        cells.append(f"{tokens:.1f}" if isinstance(tokens, (int, float)) else "not recorded")
        seconds = summary.get("generation_seconds")
        cells.append(f"{seconds:.1f}" if isinstance(seconds, (int, float)) else "not recorded")
        cells.append(escape(summary.get("max_new_tokens", "unknown")))
        rows.append(
            "<tr>"
            + "".join(f"<td>{cell}</td>" for cell in cells[:3])
            + "".join(accuracy_cells)
            + "".join(f"<td>{cell}</td>" for cell in cells[3:])
            + "</tr>"
        )
    sources = "".join(f"<li>{escape(label)}: <code>{escape(path)}</code></li>" for label, path, _ in summaries)
    paired = ""
    if analysis:
        delta = analysis["token_difference"]
        low, high = delta["bootstrap95"]
        paired_rows = []
        for budget, counts in analysis["paired_outcomes"].items():
            values = []
            for model in ("baseline", "candidate"):
                score = analysis[model]["accuracy_by_budget"][budget]
                lower, upper = score["wilson95"]
                values.append(f"{100 * score['value']:.1f}% [{100 * lower:.1f}, {100 * upper:.1f}]")
            paired_rows.append(
                f'<tr data-budget="{escape(budget)}"><td>{escape(budget)}</td><td>{values[0]}</td><td>{values[1]}</td>'
                f"<td>{counts['baseline_only_correct']}</td><td>{counts['candidate_only_correct']}</td></tr>"
            )
        failures = []
        for model in ("baseline", "candidate"):
            summary = analysis[model]
            failures.append(
                f"{model.capitalize()}: {summary['unfinished']} unfinished, "
                f"{summary['finished_incorrect']} finished but incorrect, "
                f"{summary['unfinished_with_correct_box']} unfinished with a correct boxed answer."
            )
        overlap = analysis.get("overlap")
        overlap_note = (
            f"<p>Prompt overlap: {overlap['exact_matches']} exact and {overlap['normalized_matches']} "
            f"normalized matches among {overlap['eval_rows']} evaluation rows against "
            f"{overlap['train_rows']} source training prompts. {escape(overlap['limitations'])}</p>"
            if overlap
            else "<p>Prompt overlap was not checked in this analysis.</p>"
        )
        paired = (
            "<h2>Paired evidence</h2>"
            "<p>Only the paired generation files named below contribute to this section. "
            "The summary table above can include additional runs.</p>"
            f"<p>Mean token difference, candidate minus baseline: {delta['mean']:.1f}. "
            f"Item-cluster bootstrap 95% interval: [{low:.1f}, {high:.1f}]. "
            f"{delta['unique_items']} unique items.</p>"
            '<div class="scroll"><table><thead><tr><th>Token budget</th><th>Base accuracy [95% Wilson]</th>'
            "<th>Candidate accuracy [95% Wilson]</th><th>Base only correct</th><th>Candidate only correct</th>"
            "</tr></thead><tbody>" + "".join(paired_rows) + "</tbody></table></div>"
            "<p>"
            + " ".join(failures)
            + "</p>"
            + overlap_note
            + "<p>Intervals do not measure variation across training runs.</p>"
            "<details><summary>Full analysis and provenance</summary>"
            f"<pre>{escape(json.dumps({k: v for k, v in analysis.items() if k != 'examples'}, indent=2))}</pre></details>"
        )
    options = '<option value="all">All budgets</option>' + "".join(
        f'<option value="{budget}">{budget} tokens</option>' for budget in budgets
    )
    controls = (
        '<div class="js-controls controls" hidden><label for="budget">Accuracy budget</label>'
        f'<select id="budget">{options}</select><label for="outcome">Paired outcomes</label>'
        '<select id="outcome"><option value="all">All examples</option><option value="gains">Gains</option>'
        '<option value="regressions">Regressions</option><option value="bothcorrect">Both correct</option>'
        '<option value="bothfail">Both fail</option></select></div>'
    )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Concise reasoning evidence</title><style>
body{background:#080c12;color:#efefef;font:16px/1.6 Arial,sans-serif;max-width:1250px;margin:auto;padding:32px}
h1,h2{font-family:Georgia,serif;font-weight:400}p,li{color:#c6c9cd}table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:12px;border-bottom:1px solid #26303e;font-variant-numeric:tabular-nums;min-width:90px}
th{color:#91c8ff;font-weight:400}.notice{border-left:3px solid #ff73c9;padding:18px;background:#131a25}
.scroll{overflow-x:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}code{overflow-wrap:anywhere}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:18px 0}
select{background:#131a25;color:#efefef;border:1px solid #52647a;border-radius:6px;padding:9px;font:inherit}
details{border:1px solid #26303e;padding:16px;border-radius:8px;margin:12px 0;background:#101720}
summary{cursor:pointer;color:#b8d9ff}summary:focus-visible,select:focus-visible{outline:3px solid #91c8ff}
.replies{display:grid;grid-template-columns:1fr 1fr;gap:24px}.replies section{min-width:0}
.replies pre{max-height:550px;overflow:auto;background:#080c12;padding:16px;font-size:14px}
.bar{display:block;height:4px;background:#91c8ff;border-radius:3px;margin-top:6px;max-width:100%}
[hidden]{display:none!important}h1{font-size:42px;line-height:1.15}h2{margin-top:40px}
@media(max-width:700px){body{padding:18px}.replies{grid-template-columns:1fr}h1{font-size:32px}}
</style><h1>Concise reasoning evidence explorer</h1>
<p>Development evidence · prior arithmetic evaluation and fresh-instance split · one generation seed per tuned model.</p>
<p class="notice">Exploratory measurements. Small samples and restrictive generation caps can exaggerate
apparent accuracy gains when the baseline is truncated. These results do not establish preserved accuracy
at a generous cap, general capability retention, or matching latency savings.</p>
<p>Accuracy requires the correct boxed answer and an EOS-terminated reply within the stated token budget.
Mean tokens includes every reply, including unfinished replies. Each row retains its own sampling seed.
Generation seconds measure the saved batch run and exclude model loading.</p>
<p>The prior “fresh” set uses new instances from the same arithmetic templates. It has now been inspected and is
development evidence, not an untouched final test. Token counts and measured generation seconds are separate metrics.</p>"""
        + controls
        + '<div class="scroll"><table><thead><tr><th>Run</th><th>Items</th><th>Seed</th>'
        + "".join(f'<th data-budget="{budget}">Accuracy ≤{budget}</th>' for budget in budgets)
        + "<th>Mean tokens</th><th>Generation seconds</th><th>Generation cap</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        + paired
        + render_examples(analysis.get("examples", []) if analysis else [])
        + "<h2>Sources</h2><ul>"
        + sources
        + "</ul>"
        + INTERACTION
        + "</html>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--baseline-generations", type=Path)
    parser.add_argument("--candidate-generations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    for specification in args.summary:
        if "=" not in specification:
            parser.error("--summary must be LABEL=PATH")
        label, path = specification.split("=", 1)
        summaries.append((label, path, json.loads(Path(path).read_text())))
    if not summaries and not args.analysis:
        parser.error("supply --summary or --analysis")
    analysis = json.loads(args.analysis.read_text()) if args.analysis else None
    if bool(args.baseline_generations) != bool(args.candidate_generations):
        parser.error("supply both --baseline-generations and --candidate-generations")
    if args.baseline_generations:
        if analysis is None:
            analysis = {}
        if not args.analysis:
            parser.error("paired examples require --analysis to identify their measured comparison")
        analysis["examples"] = read_paired_examples(args.baseline_generations, args.candidate_generations)
        analysis["example_sources"] = {
            "baseline": str(args.baseline_generations),
            "candidate": str(args.candidate_generations),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(summaries, analysis))
    print(args.output)


if __name__ == "__main__":
    main()

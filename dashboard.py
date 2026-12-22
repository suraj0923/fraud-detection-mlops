"""Build docs/index.html from lifecycle.json and budgets.json (fictional aggregates)."""
import json
from pathlib import Path

PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Does retraining pay off?</title>
<style>*{box-sizing:border-box}body{margin:auto;max-width:960px;background:#f5f6f7;color:#162538;font:16px/1.55 system-ui;padding:20px 16px}a{color:#8a2f4d}h1{font:normal 40px/1.1 Georgia}section{background:#fff;border:1px solid #dbe1e7;border-radius:12px;padding:18px;margin:18px 0;overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:right;border-bottom:1px solid #dee5ed}td:first-child,th:first-child{text-align:left}select{font:inherit;max-width:100%;padding:6px}footer{color:#526277;font-size:14px}</style>
<nav><b>MOHAMMED SURAJ SHAIK</b> · <a href="https://github.com/suraj0923/fraud-detection-mlops">Code</a></nav>
<h1>Does retraining pay off?</h1><p>__HEADLINE__</p>
<section><label>View <select id="view"></select></label><div id="grid"></div></section>
<footer>Every transaction is generated and fictional. Costs use an assumed review price and say nothing about real payment fraud.</footer>
<script>
const views=__DATA__;
const el=id=>document.getElementById(id);
for(const k in views)el('view').add(new Option(k,k));
const table=list=>'<table><tr>'+Object.keys(list[0]).map(k=>'<th>'+k.replaceAll('_',' ')+'</th>').join('')+'</tr>'+list.map(r=>'<tr>'+Object.values(r).map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table>';
const render=()=>{el('grid').innerHTML=table(views[el('view').value]||views['Month by month'])};
el('view').onchange=render;render();
</script></html>
"""


def page(report, budgets):
    saving = 100 * (1 - report["total_cost"] / report["frozen_total_cost"])
    headline = (f"Over ten simulated months, monitored retraining cost {report['total_cost']:,.0f} "
                f"against {report['frozen_total_cost']:,.0f} for a model never updated "
                f"({saving:.1f}% {'lower' if saving >= 0 else 'higher'}).")
    keep = ("month", "model", "action", "recall", "precision", "cost", "frozen_recall", "frozen_cost")
    views = {"Month by month": [{k: m[k] for k in keep} for m in report["months"]],
             "First model comparison": report["initial_comparison"],
             "Review budgets (simple model)": budgets}
    return PAGE.replace("__HEADLINE__", headline).replace(
        "__DATA__", json.dumps(views).replace("<", "\\u003c"))


if __name__ == "__main__":
    data = [json.loads(Path(n).read_text()) for n in ("lifecycle.json", "budgets.json")]
    Path("docs/index.html").write_text(page(*data))
    print("Wrote docs/index.html")

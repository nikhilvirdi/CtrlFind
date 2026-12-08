"""Render the registered efficiency and quality comparison from saved evidence."""
import json
from pathlib import Path
from statistics import mean

from compare import HERE, KEYS, read

def render():
    selection=read("selection.json")
    winner=selection["finalist"]
    end=read("end_to_end.json")
    lines=["### Results", "", "The registered development screen used 238 training queries. "
           "The fixed finalist and control were evaluated on 239 separate training queries. "
           "All five encoders used the same 8,765 documents and lexical document-ID tie breaking.", ""]
    def add(*text):
        lines.extend(text)
    for half, keys in (("A",KEYS),("B",("e5",winner))):
        summary=read(f"summary_{half}.json")
        add(f"#### Half {half}", "", "| Model | NDCG@10 | MRR@10 | R@10 | R@50 | R@100 | R@200 | ΔR@50 [95% CI], pp | Gold rank better / worse / tied |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for k in keys:
            s=summary[k]
            ci=s["ci95"]["R50"]
            metrics=" | ".join(f"{v:.2f}" for v in s["metrics"].values())
            add(f"| {k} | {metrics} | {s['delta']['R50']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                f"{s['gains']} / {s['losses']} / {s['ties']} |")
        add("")
    add("Development costs use seconds for model load and full indexing, milliseconds for single-query timing, "
        "and MiB for memory and storage. Each sampled working set covers the entire process. The query phase "
        "follows indexing on A, so it can retain allocator memory. Timing excludes download and Docker startup.", "",
        "| Model | Load s | Index s / docs per s | Index CPU core-equivalents | Encode mean / P50 / P95 ms | Search mean ms | Retrieval mean ms | Peak index / query MiB | Matrix MiB | Truncated docs / A queries |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | --- |")
    all_a=read("summary_A.json")
    for k in KEYS:
        r=read(k+"_A.json")
        i=r["indexing"]
        s=all_a[k]
        t=s["timing"]
        add(f"| {k} | {r['load']:.2f} | {i['seconds']:.1f} / {8765/i['seconds']:.2f} | {i['cpu']/i['seconds']:.2f} | "
            f"{t['mean'][0]*1000:.1f} / {t['p50'][0]*1000:.1f} / {t['p95'][0]*1000:.1f} | "
            f"{t['mean'][1]*1000:.2f} | {t['mean'][2]*1000:.1f} | {i['peak_rss']/2**20:.1f} / "
            f"{r['query_peak_rss']/2**20:.1f} | {r['vector_bytes']/2**20:.1f} | {i['truncated']} / {s['truncated_queries']} |")
    frontier = []
    for key in KEYS:
        recall = all_a[key]["metrics"]["R50"]
        latency = all_a[key]["timing"]["mean"][2]
        dominated = any(other["metrics"]["R50"] >= recall and other["timing"]["mean"][2] <= latency
                        and (other["metrics"]["R50"] > recall or other["timing"]["mean"][2] < latency)
                        for other in all_a.values())
        if not dominated:
            frontier.append(key)
    add("",f"The development Recall@50 versus warm retrieval latency Pareto frontier contains {', '.join(frontier)}. "
        "This descriptive comparison uses point estimates. The registered gates also constrain uncertainty, indexing time and memory.",
        "",f"Qualifying development alternatives: {', '.join(selection['eligible']) or 'none'}. Locked finalist: {winner}. "
        "The development file includes the six individual gate outcomes and the three warm timing repeats.", "",
        "| Model | Post-K50 NDCG / MRR | Gold passed / improved | Known incorrect passes | Attempts / timeouts / infrastructure errors | Mean / P95 verification s | Composed mean / P95 s | Container peak MiB |",
        "| --- | --- | --- | ---: | --- | --- | --- | ---: |")
    for k,r in end.items():
        m=r["post"]["metrics"]
        c=r["counts"]
        add(f"| {k} | {m['NDCG10']:.2f} / {m['MRR10']:.2f} | {c['gold_passes']} / {c['gold_improved']} | "
            f"{c['known_wrong']} | {c['attempts']} / {c['timeouts']} / {c['infrastructure']} | "
            f"{r['verify_mean']:.3f} / {r['verify_p95']:.3f} | {r['composed_mean']:.3f} / {r['composed_p95']:.3f} | "
            f"{r['container']['container_peak_bytes']/2**20:.1f} |")
    b=read("summary_B.json")[winner]
    w=end[winner]
    c=end["e5"]
    gates={"development":winner in selection["eligible"],"confirmation_recall":b["delta"]["R50"]>=1.5 and b["ci95"]["R50"][0]>0,
           "confirmation_post_ndcg":w["post"]["ci95"]["NDCG10"][0]>0,
           "combined_cost":w["composed_mean"]<=1.25*c["composed_mean"],
           "known_wrong":w["counts"]["known_wrong"]<=c["counts"]["known_wrong"],
           "infrastructure":w["counts"]["infrastructure"]==0}
    add("",f"Post-K50 paired NDCG@10 difference was {w['post']['delta']['NDCG10']:+.2f} pp, "
        f"95% interval [{w['post']['ci95']['NDCG10'][0]:.2f}, {w['post']['ci95']['NDCG10'][1]:.2f}]. "
        f"Passed gates: {', '.join(k for k, v in gates.items() if v)}. "
        f"Failed gates: {', '.join(k for k, v in gates.items() if not v)}.",
        "",f"Confirmation examples with the largest upward and downward rank changes (query, E5 rank, finalist rank): {b['extremes']}. "
        "The complete paired score files preserve every transition and confidence interval. Known-incorrect counts use the existing "
        "independent witnesses. Other non-gold passes have unresolved behavioral correctness.", "")
    return "\n".join(lines)

if __name__=="__main__":
    print(render())

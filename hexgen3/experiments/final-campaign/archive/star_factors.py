"""Score verified parallel campaign arms and redraw each one-factor plot."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

ENGINES = {"H1": ("h1", "#2C6A9B", "o"), "H2": ("h2", "#A64708", "s"),
           "H3fixed": ("h3", "#137461", "^")}
FACTORS = [
    ("request-rate", "rate_rpm", [4,8,12,16,20], "Offered request rate (requests/min)",
     "Latency under increasing request rate", "128 input tokens  ·  64 output tokens"),
    ("input-length", "input_tokens", [128,256,384,512,768,1024], "Input tokens per request",
     "Latency as prompts get longer", "12 requests/min  ·  64 output tokens"),
    ("output-length", "output_tokens", [64,128,192,256], "Requested output tokens",
     "Latency as output gets longer", "12 requests/min  ·  128 input tokens"),
]
BASE = dict(rate_rpm=12, input_tokens=128, output_tokens=64)
from star_verify import LABEL, PROFILE, enrolled, read


def checked(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path}")
    return blob


def score(root, cell, receipt):
    folder = root / "frozen" / cell["case_id"]
    summary = json.loads(checked(root/receipt["summary"], receipt["summary_sha256"]))
    data = checked(root/receipt["outcomes"], receipt["outcomes_sha256"])
    trace = checked(folder/"trace.jsonl", cell["trace_sha256"])
    offsets = json.loads(checked(folder/"arrivals.json", cell["arrivals_sha256"]))["offsets_s"]
    checked(folder/"case.json", cell["frozen_case_sha256"])
    prompts = [json.loads(x) for x in trace.splitlines()]
    outcomes = [json.loads(x) for x in data.splitlines()]
    by_id = {o["request_id"]:o for o in outcomes}
    if not (len(prompts) == len(offsets) == len(outcomes) == len(by_id) == cell["offered"]
            and {p["request_id"] for p in prompts} == set(by_id)):
        raise ValueError("Missing, duplicate or unexpected request")
    for key in ("offered","engine","assignment","trace_sha256","arrivals_sha256","run_id",
                "input_tokens","output_tokens"):
        if cell[key] != summary[key]:
            raise ValueError(f"{key} differs from enrollment")
    if (summary["case_sha256"] != cell["frozen_case_sha256"] or
        summary["nominal_rpm"] != cell["rate_rpm"] or
        any(summary[k]!=receipt[k] for k in ("attempt_id","slice_id","archive_sha256","full_responses"))):
        raise ValueError("Summary mismatch")
    complete = []
    for prompt, t in zip(prompts, offsets):
        o = by_id[prompt["request_id"]]
        if (t != o["scheduled_offset_s"] or len(prompt["input_ids"])!=cell["input_tokens"]
                or prompt["max_new_tokens"]!=cell["output_tokens"]):
            raise ValueError("Prompt, generation budget or schedule mismatch")
        full = o["outcome"]=="success" and o["actual_output_tokens"]==cell["output_tokens"]
        if full != o["full_response"]:
            raise ValueError("Invalid outcome classification")
        if full:
            latency = o["terminal_offset_s"] - t
            if not math.isfinite(latency) or latency<0:
                raise ValueError("Invalid latency")
            complete.append(latency)
    if len(complete)!=summary["full_responses"] or (complete and not math.isclose(
            mean(complete),summary["mean_successful_s"],abs_tol=1e-7)):
        raise ValueError("Full response readback mismatch")
    missing = len(prompts) - len(complete)
    return dict(engine=cell["engine"], **{k:cell[k] for k in BASE}, seed=cell["seed"],
                scheduled=len(prompts),complete=len(complete),penalized=missing,
                timeouts=sum(o["outcome"]=="timeout" for o in outcomes), failure_penalty_s=180,
                mean_penalized_latency_s=mean(complete+[180]*missing),
                **{k:summary[k] for k in ("mean_successful_s","p50_s","p95_s","p99_s","attainment_60s",
                                         "run_id","attempt_id","case_sha256","archive_sha256")},
                archive=receipt["archive"],receipt=receipt["receipt"])


def render(rows, path, factor, book=None, label=LABEL):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, key, ticks, xlabel, title, fixed = factor
    grid = {(r["engine"],r[key]):r for r in rows}
    if len(grid)!=len(rows):
        raise ValueError("Duplicate cells")
    fig = plt.figure(figsize=(11,7.5),facecolor="white")
    ax = fig.add_axes([.11,.325,.72,.50])
    ink,muted = "#192832","#465760"
    fig.text(.11,.93,title,fontsize=24,weight="bold",color=ink)
    fig.text(.11,.877,label+"  ·  "+fixed,fontsize=12,color=muted)
    span = ticks[-1]-ticks[0]
    limit=130 if len(grid)==len(ticks)*3 and max(v["mean_penalized_latency_s"] for v in rows)<125 else 190
    ax.set(xlim=(ticks[0]-.02*span,ticks[-1]+.01*span),ylim=(0,limit),xticks=ticks,
           yticks=range(0,limit,20 if limit==130 else 30),xlabel=xlabel,ylabel="Mean latency with failure penalty (s)")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce3e6",linewidth=.85)
    ax.spines[["top","right"]].set_visible(False)
    for side in ("bottom","left"):
        ax.spines[side].set_color("#a6b1b5")
    ax.tick_params(colors=muted,labelsize=10)
    ends = {}
    for engine, (label,color,marker) in ENGINES.items():
        values=[grid.get((engine,t),{}).get("mean_penalized_latency_s",math.nan) for t in ticks]
        ax.plot(ticks,values,color=color,marker=marker,ms=8,lw=2.8)
        if math.isfinite(values[-1]):
            ends[engine]=values[-1]
    top=limit-3
    for i,engine in enumerate(sorted(ends,key=ends.get,reverse=True)):
        label,color,_=ENGINES[engine]
        v=ends[engine]
        pos=max(4+12*(len(ends)-1-i),min(top,v))
        top=pos-12
        ax.annotate(f"{label}   {v:.1f} s",xy=(ticks[-1],v),xytext=(1.025,pos),
                    textcoords=ax.get_yaxis_transform(),va="center",weight="bold",color=color,
                    fontsize=12,arrowprops=dict(arrowstyle="-",color=color,lw=.9) if pos!=v else None,
                    annotation_clip=False)
    fig.text(.11,.215,"Full responses / scheduled requests",color=ink,weight="bold",fontsize=12)
    if len(rows)!=len(ticks)*3:
        fig.text(.96,.215,"—  unverified",ha="right",color=muted,fontsize=10)
    for i,(engine,(label,color,_)) in enumerate(ENGINES.items()):
        y=.174-i*.034
        fig.text(.052,y,label,color=color,weight="bold",va="center",fontsize=11)
        for t in ticks:
            x=fig.transFigure.inverted().transform(ax.transData.transform((t,0)))[0]
            r=grid.get((engine,t))
            fig.text(x,y,f'{r["complete"]}/{r["scheduled"]}' if r else "—",
                     va="center",ha="center",color=color,fontsize=11)
    fig.text(.11,.035,"Latency starts at scheduled arrival. Every timeout, error or incomplete response scores 180 s.",
             fontsize=10,color=muted)
    if book is not None:
        book.savefig(fig)
        plt.close(fig)
        return
    for ext in ("png","pdf"):
        tmp=path.with_suffix(".tmp."+ext)
        fig.savefig(tmp,dpi=180)
        tmp.replace(path.with_suffix("."+ext))
    plt.close(fig)


def table(path,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(s.getvalue())
    tmp.replace(path)


def report(root):
    q=json.loads((root/"campaign/queue.json").read_bytes())
    cells={c["run_id"]:c for c in enrolled(root)}
    booked={read(p)["slice_id"] for p in (root/"campaign/booking").glob("*/reservation.json")}
    verified=read(root/"reports/current/archive-index.json")
    receipts={a["attempt_id"]:a for a in verified["verified_measured_attempts"]}
    expected={(e,*dict(BASE,**{f[1]:t}).values()) for f in FACTORS for t in f[2] for e in ENGINES}
    if (len(cells)!=39 or {(c["engine"],*(c[k] for k in BASE)) for c in cells.values()}!=expected
            or q["timeout_from_scheduled_s"]!=180 or q["window_s"]!=300 or q["max_drain_s"]!=240
            or any(c["assignment"]!="A" or c["seed"]!=20261202 for c in cells.values())):
        raise ValueError("Unexpected STAR matrix or policy")
    scores={}
    placements=set()
    for p in sorted((root/"summaries").glob("*/receipt.json")):
        r=json.loads(p.read_bytes())
        if r.get("status")!="verified" or r.get("verified") is not True:
            continue
        rid=r["run_id"]
        if rid in scores or r["slice_id"] not in booked or root/r["receipt"]!=p:
            raise ValueError(f"Duplicate or foreign receipt {p}")
        if r != receipts.get(r["attempt_id"]):
            continue  # The watcher still needs to publish this attempt in the canonical index.
        scores[rid]=score(root,cells[rid],r)
        physical=json.loads((root/r["summary"]).read_bytes())["physical_assignment"]
        placements.add((r["slice_id"], json.dumps(physical, sort_keys=True)))
    if not scores:
        return
    if len(placements)!=1:
        raise ValueError("Placement changed")
    target=root/"reports/penalized-latency"
    target.mkdir(parents=True,exist_ok=True)
    table(target/"all-runs.csv",list(scores.values()))
    for factor in FACTORS:
        name,key=factor[:2]
        rows=sorted([s for s in scores.values() if all(s[k]==v for k,v in BASE.items() if k!=key)],
                    key=lambda s:(s[key],s["engine"]))
        if not rows:
            continue
        for t in factor[2]:
            if len({s["case_sha256"] for s in rows if s[key]==t})>1:
                raise ValueError("Unpaired cases")
        stem=target/name
        signature=hashlib.sha256(Path(__file__).read_bytes()+json.dumps(rows,sort_keys=True).encode()).hexdigest()
        marker=stem.with_suffix(".sha256")
        if marker.is_file() and marker.read_text().strip()==signature and all(
                stem.with_suffix(ext).exists() for ext in (".png",".pdf",".csv")):
            continue
        render(rows,stem,factor)
        table(stem.with_suffix(".csv"),rows)
        marker.write_text(signature+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", action="store_true", help="Also write a three-page PDF after final verification")
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    root=args.archive.resolve()
    report(root)
    if args.book:
        from matplotlib.backends.backend_pdf import PdfPages
        target=root/"reports/penalized-latency"
        if len(read(root/"reports/current/archive-index.json")["verified_measured_attempts"])!=39:
            raise ValueError("The PDF book requires 39 verified captures.")
        with PdfPages(target/(PROFILE+"-latency.pdf")) as book:
            for factor in FACTORS:
                with (target/(factor[0]+".csv")).open() as stream:
                    rows=list(csv.DictReader(stream))
                if len(rows)!=3*len(factor[2]):
                    raise ValueError("Book needs all 39 verified replays")
                for row in rows:
                    row[factor[1]]=int(row[factor[1]])
                    row["mean_penalized_latency_s"]=float(row["mean_penalized_latency_s"])
                render(rows,None,factor,book)

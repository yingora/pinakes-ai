"""Generate six documentation figures from the public-safe P2 aggregates.

No Pinakes imports, network, model loading, retrieval, or benchmark execution.
Run from any directory: python tools/generate_research_figures.py
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
import textwrap

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pinakes-figure-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
CSV = ROOT / "docs/research-evidence/aggregate_results.csv"
ROWS = {r["result_id"]: r for r in csv.DictReader(CSV.open(newline=""))}
PROFILE = json.loads((ROOT / "docs/research-evidence/profile_parameters.json").read_text())["parameters"]
NAVY, TEAL, ORANGE, RED, SLATE = "#18334D", "#007E80", "#C76C35", "#AE3B50", "#60748A"
PALE, GRID, INK = "#EFF4F8", "#DCE5EC", "#203346"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRID, "svg.fonttype": "none", "svg.hashsalt": "pinakes-p3-v1",
    "pdf.fonttype": 42, "savefig.facecolor": "white"})
MANIFEST = []

def nd(key):
    r = ROWS[key]
    return int(r["numerator"]), int(r["denominator"])

def pct(key):
    n, d = nd(key)
    return 100 * n / d

def count(key): return int(ROWS[key]["numerator"])
def fraction(key):
    n, d = nd(key)
    return f"{n}/{d}"

def head(fig, title, subtitle):
    fig.text(.045, .957, title, fontsize=21, fontweight="bold", color=NAVY, va="top")
    fig.text(.045, .900, subtitle, fontsize=10.6, color=SLATE, va="top")

def foot(fig, text):
    fig.text(.045, .024, text, fontsize=9.0, color=SLATE, va="bottom", linespacing=1.5)

def canvas(title, subtitle, height=7.4):
    fig = plt.figure(figsize=(13.2, height))
    head(fig, title, subtitle)
    ax = fig.add_axes([.035, .09, .93, .75])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax

def box(ax, x, y, w, h, title, body, color=NAVY, fill="white", chars=27, body_size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014",
                              facecolor=fill, edgecolor=color, linewidth=1.35))
    title_lines = textwrap.wrap(title, chars)
    ax.text(x+.014, y+h-.026, "\n".join(title_lines), fontsize=11, fontweight="bold", color=color, va="top", linespacing=1.35)
    title_offset = .026 + .036 * len(title_lines) + .018
    ax.text(x+.014, y+h-title_offset, "\n".join(textwrap.wrap(body, chars+2)), fontsize=body_size,
            color=INK, va="top", linespacing=1.5)

def arrow(ax, a, b, color=SLATE, dashed=False, rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.35,
        color=color, linestyle="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}"))

def save(fig, name, title, caption, keys, data=None):
    files = []
    for ext in ("png", "svg", "pdf"):
        path = OUT / f"{name}.{ext}"
        meta = ({"Title": title, "Author": "Pinakes AI", "Creator": "Pinakes P3 Matplotlib script",
                 "CreationDate": None, "ModDate": None} if ext == "pdf" else
                {"Title": title, "Creator": "Pinakes P3 Matplotlib script", "Date": None} if ext == "svg" else
                {"Title": title, "Description": caption, "Software": "Pinakes P3 / Matplotlib"})
        fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=.18, metadata=meta)
        files.append({"path": f"figures/{path.name}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size})
    MANIFEST.append({"id": name, "title": title, "caption": caption, "source_result_ids": keys,
                     "data": data or {}, "files": files, "measurement_origin": "HISTORICAL; NOT_P3_RUNTIME_VALIDATION"})
    plt.close(fig)

def evolution():
    title = "Project evolution: one research history, distinct deliverables"
    fig, ax = canvas(title, "Version relationships and evidence provenance; arrows do not assert Git ancestry or transferable scores.", 8.0)
    box(ax, .015, .62, .20, .30, "Original Minimal / Full", "Native pipelines preserved. Different models, prompts, indexes and budgets.", chars=25)
    box(ax, .275, .62, .20, .30, "Controlled research", "Known-case comparisons and boundary ablations. Explicit confounds and negative findings.", chars=25)
    box(ax, .535, .62, .20, .30, "Unified U0–U11", "Typed local core and optional experiments. Retain the explicit U7 profile.", TEAL, chars=25)
    box(ax, .795, .62, .19, .30, "Frozen F5", "Internal held-out evaluation. All quality gates FAIL; critical reliability FAIL.", RED, chars=23)
    for a,b in [((.219,.77),(.270,.77)),((.479,.77),(.530,.77)),((.739,.77),(.790,.77))]: arrow(ax,a,b)
    box(ax, .535, .31, .20, .22, "F6 engineering", "PASS WITH LIMITATIONS. Actual package, separate acceptance scope.", TEAL, chars=25)
    box(ax, .795, .31, .19, .22, "F7 closeout", "Document delivery PASS. F5 failures remain unchanged.", SLATE, chars=23)
    arrow(ax,(.89,.615),(.89,.56)); arrow(ax,(.88,.56),(.64,.535)); arrow(ax,(.739,.42),(.790,.42))
    box(ax, .015, .015, .46, .22, "Existing runnable public showcase", "Separate public tree: hybrid retrieval, citations, its own validation. No Unified module; historical Unified scores do not measure it.", NAVY, fill=PALE, chars=59)
    box(ax, .535, .015, .45, .22, "This proposal: public-safe research documentation", "Aggregate evidence, reproducible figures and release boundaries. No unpublished application source exported.", TEAL, fill=PALE, chars=57)
    arrow(ax,(.475,.125),(.530,.125),dashed=True)
    foot(fig, "Historical measurements ≠ current public-runtime measurements. P3 prepares documentation only; no merge or publication.")
    save(fig,"01_project_evolution",title,"Minimal/Full, Unified research, existing public application and the documentation proposal are separate version/evidence scopes.",[],{"public_tree_has_unified":False,"application_source_exported":False})

def architecture():
    title = "Unified architecture: the retained U7 research profile"
    fig, ax = canvas(title,"Historical implementation, not source shipped by this documentation change. Default application profile remains dense / fixed5 / native.",8.0)
    box(ax,.24,.82,.52,.13,"Thin UI / CLI → shared UnifiedService", "Original question and explicit configuration; common typed contracts.",chars=68,fill=PALE)
    steps=[("Metadata + budget","Literal original scope; deterministic 5/10 passages."),
           ("Dense retrieval","CPU normalized MiniLM; stable scoped ranking."),
           ("Bounded selection","Sections + actor/time; exact source identity."),
           ("Complete admission","Original passages; compact redundant ID headers only."),
           ("Native local 4B","One answer generation; no semantic verification or correction.")]
    for i,(t,b) in enumerate(steps):
        x=.012+i*.197;box(ax,x,.43,.18,.27,t,b,TEAL if i in (0,2,3)else NAVY,chars=21,body_size=9.8)
        if i<4:arrow(ax,(x+.183,.56),(x+.194,.56))
    arrow(ax,(.5,.815),(.095,.705),rad=.10)
    box(ax,.57,.23,.22,.13,"Still over budget?", "Explicit block; no generation.",ORANGE,chars=29,body_size=9.5)
    arrow(ax,(.705,.425),(.68,.365),ORANGE)
    box(ax,.012,.015,.47,.16,"Private evidence and interaction trace", "Selected/transmitted IDs, actual context, raw/delivered text, tokens, UUID-linked feedback and export. No payloads bundled.",chars=62,body_size=9.5,fill=PALE)
    box(ax,.535,.015,.45,.16,"Implemented experiments remain OFF", "KG · rewriting · guard · verification · correction · planner · controller. Availability does not imply retention.",SLATE,chars=59,body_size=9.5,fill=PALE)
    ax.plot([.89,.89,.44],[.425,.205,.205],color=SLATE,lw=1.35)
    arrow(ax,(.44,.205),(.44,.183))
    foot(fig, "Evidence guard: 12,000 characters; model context: 8,192 tokens; output budget: 1,024 tokens. Characters are not tokens.")
    save(fig,"02_unified_architecture",title,"Explicit U7 selection and transport are distinguished from ordinary defaults and disabled research interfaces.",["Q367","Q368","Q370","Q371","Q372"],{"profile":{k:PROFILE[k]for k in ['retrieval_mode','budget_policy','structure_policy','entity_mode','capacity_policy','kg_mode','verification_mode','rewrite_mode']}})

def development():
    title="U0–U7 development: coverage gains with important boundaries"
    fig=plt.figure(figsize=(13.2,7.8));head(fig,title,"Known teacher cases; all plotted fact denominators = 90. Descriptive records, not independent replications or a causal learning curve.")
    ax=fig.add_axes([.065,.27,.65,.51]);side=fig.add_axes([.785,.27,.18,.51])
    labels=['U0','U2','U3','U4','U6','U7'];rs=['Q019','Q025','Q031','Q049','Q067','Q079'];es=['Q020','Q026','Q032','Q050','Q068','Q080']
    xs=list(range(6));bw=.34
    for offset,keys,color,lab in [(-bw/2,rs,NAVY,'Required-fact recall (R)'),(bw/2,es,TEAL,'Transmitted-evidence recall (E)')]:
        bars=ax.bar([x+offset for x in xs],[pct(k)for k in keys],width=bw,color=color,label=lab,zorder=3)
        for b,k in zip(bars,keys):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.5,fraction(k),ha='center',fontsize=9.5)
    ax.scatter([3+bw/2],[pct('Q056')],color=ORANGE,marker='D',s=30,zorder=5)
    ax.annotate('Later E relabel: 65/90\n(no retrieval change)',xy=(3+bw/2,pct('Q056')),xytext=(2.7,95),fontsize=8.5,color=ORANGE,arrowprops={'arrowstyle':'-','color':ORANGE})
    ax.set_xticks(xs,labels);ax.set_ylim(0,108);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Complete required facts (%)');ax.grid(axis='y',color=GRID,zorder=0);ax.legend(loc='upper left',bbox_to_anchor=(0,1.20),frameon=False,ncol=2,fontsize=10)
    side.bar([0,1],[pct('Q055'),pct('Q061')],color=[NAVY,ORANGE],width=.58,zorder=3)
    for x,k in enumerate(['Q055','Q061']):side.text(x,pct(k)+2,fraction(k),ha='center',fontsize=10)
    side.set_xticks([0,1],['Raw','Delivered']);side.set_ylim(0,108);side.set_yticks([0,50,100]);side.grid(axis='y',color=GRID,zorder=0);side.set_title('U5 guard\nRejected intervention',color=ORANGE,fontsize=11)
    fig.text(.785,.205,'E = 65/90 in both.',fontsize=9.2,color=SLATE)
    fig.text(.065,.155,'U1: persistence / UI infrastructure; no new semantic score. U7: teacher answers and contexts matched U6.',fontsize=10,color=SLATE)
    foot(fig,"U4 E=63/90 is the original annotation; reviewed E=65/90 is retained separately. U5 gain is delivered source material, not raw-model improvement.\nEarly vs atomic-v2 claim precision is not plotted or pooled. R annotations remain provisional, with unresolved bounds in the CSV.")
    save(fig,"03_development_results",title,"U0–U7 fact coverage records with U1 N/A and the rejected U5 delivered intervention separated; no cross-rubric precision chart.",rs+es+['Q056','Q055','Q061'],{"native_stages":labels,"required":[nd(k)for k in rs],"evidence":[nd(k)for k in es],"reviewed_U4_E":nd('Q056'),"U5_raw_delivered":[nd('Q055'),nd('Q061')]})

def interventions():
    title="Research decisions: retained and rejected interventions"
    fig,ax=canvas(title,"Implemented interfaces remain available. Retained research choices do not automatically become ordinary application defaults.",8.8)
    ax.text(.015,.96,'RETAINED IN EXPLICIT U7',color=TEAL,fontweight='bold',fontsize=12)
    ax.text(.535,.96,'REJECTED / DISABLED PROMOTIONS',color=ORANGE,fontweight='bold',fontsize=12)
    retained=[('Literal metadata scope','Original constraints; no silent widening.'),('Bounded 5/10 evidence budget','Rule-based intent; unchanged character guard.'),('Combined structure + original text','Sections and explicit actor/time; no added labels.'),('Exact query identity + compaction','Source-bound identity; no source text removed.')]
    for i,(t,b)in enumerate(retained):box(ax,.012,.71-i*.20,.45,.165,t,b,TEAL,fill='#F1F8F7',chars=58,body_size=10)
    rejected=[('Coverage / grounded prompt','No consistent gain; new errors or lower uncertainty coverage.'),('Guard / source-append correction','More delivered facts did not fix raw errors or applicability.'),('Labels / enumeration expansion','Not promoted after errors or evidence displacement.'),('Semantic KG','Evidence +1 fact; answer recall −2 facts on teacher cases.'),('Planner / conservative controller','Same answers or zero new evidence; 8/21 over-rejections.'),('Semantic verifier','No acceptable semantic batches; accuracy not estimable.'),('Constrained rewriting','Initial source loss; final no validated net gain; no answers.'),('9B replacement','Same evidence did not establish overall reliability superiority.')]
    for i,(t,b)in enumerate(rejected):
        y=.84-i*.105
        ax.text(.535,y,t,color=ORANGE,fontweight='bold',fontsize=10.4,va='top')
        ax.text(.535,y-.038,b,color=INK,fontsize=9.6,va='top')
    foot(fig,"Each finding belongs to its own controlled/diagnostic protocol. No claim that all KG, verification, rewriting or larger models are ineffective.")
    save(fig,"04_intervention_decisions",title,"Retention/disabled matrix preserves negative experiments without conflating different interventions or treating availability as deployment.",['Q025','Q067','Q079','Q085','Q086','Q109','Q310','Q359','Q361','Q366','Q193'],{"retained":[x[0]for x in retained],"rejected":[x[0]for x in rejected]})

def failure():
    title="F5: where required facts were lost between evidence and answer"
    fig,ax=canvas(title,"Eight internal held-out questions, researcher-led / AI-assisted review. This is observed set accounting, not hidden-model causality.",7.5)
    total=count('Q283');e=count('Q284');a=count('Q285');missing=count('Q286');gap=count('Q288')
    assert total==a+gap+missing and e==a+gap
    box(ax,.025,.66,.23,.24,'Reference facts',f'{total} required facts. Frozen source-only reference.',chars=28)
    box(ax,.36,.66,.25,.24,'Complete transmitted support',f'{e}/{total} facts supported. No selected-to-transmitted source-text loss observed.',TEAL,chars=31)
    box(ax,.72,.66,.25,.24,'Complete answers',f'{a}/{total} facts answered with required qualifiers.',NAVY,chars=29)
    arrow(ax,(.26,.78),(.35,.78));arrow(ax,(.615,.78),(.71,.78))
    ax.text(.31,.59,f'{missing} lack complete evidence',ha='center',color=SLATE,fontsize=11)
    ax.text(.69,.59,f'{gap} supported but incomplete in answer',ha='center',color=ORANGE,fontsize=11)
    bar=fig.add_axes([.085,.30,.83,.16]);start=0
    for n,color,label in [(a,NAVY,'Complete answer\n61 / 102'),(gap,ORANGE,'Supported but\nincomplete\n15 / 102'),(missing,'#CAD5DF','No complete evidence\n26 / 102')]:
        bar.barh([0],[n],left=[start],height=.62,color=color)
        bar.text(start+n/2,0,label,ha='center',va='center',fontsize=10,color='white'if color in [NAVY,ORANGE]else INK);start+=n
    bar.set_xlim(0,total);bar.set_ylim(-.5,.5);bar.set_yticks([]);bar.set_xticks([0,26,51,76,102]);bar.set_xlabel('Required facts (count; denominator 102)');bar.spines['left'].set_visible(False)
    fig.text(.085,.15,'Seven critical issue groups are a separate zero-tolerance gate; they are not added to the 41 incompletely answered facts.',fontsize=10,color=RED)
    foot(fig,'F5: all seven quality gates FAIL; critical reliability FAIL. Zero unresolved reviewed materiality items does not mean zero errors.\nAll 61 complete answers had complete evidence: 41 incomplete facts = 26 without complete evidence + 15 with complete evidence.')
    save(fig,"05_f5_failure_analysis",title,"Exact F5 fact-set partition; critical groups remain a separate failed gate and no internal causal mechanism is asserted.",['Q283','Q284','Q285','Q286','Q288','Q281','Q399'],{"required":total,"complete_evidence":e,"complete_answer":a,"without_complete_evidence":missing,"supported_incomplete":gap,"critical_groups":count('Q281')})

def ab():
    title="Post-delivery A/B: exploratory whole-profile comparison"
    fig=plt.figure(figsize=(13.2,7.6));head(fig,title,"A = ordinary dense/fixed5/native; B = explicit U7. Distinct denominators: 14 attempts, 13 shared-success semantic pairs.")
    a1=fig.add_axes([.07,.31,.23,.46]);a2=fig.add_axes([.395,.31,.23,.46]);a3=fig.add_axes([.745,.31,.21,.46])
    a1.bar([0,1],[pct('Q323'),pct('Q333')],width=.55,color=[NAVY,TEAL],zorder=3)
    for x,k in enumerate(['Q323','Q333']):a1.text(x,pct(k)+2.5,fraction(k),ha='center',fontsize=11)
    a1.set_ylim(0,112);a1.set_yticks([0,25,50,75,100]);a1.set_xticks([0,1],['A','B']);a1.set_ylabel('Successful answers (%)');a1.set_title('Runtime success\nAll 14 attempts per profile');a1.grid(axis='y',color=GRID,zorder=0)
    vals=[float(ROWS[k]['value'])for k in ['Q332','Q342']];a2.bar([0,1],vals,width=.55,color=[NAVY,TEAL],zorder=3)
    for x,(k,v)in enumerate(zip(['Q332','Q342'],vals)):a2.text(x,v+.08,f'{fraction(k)}\n≈ {v:.2f} / 3',ha='center',fontsize=10)
    a2.set_ylim(0,3.35);a2.set_yticks([0,1,2,3]);a2.set_xticks([0,1],['A','B']);a2.set_ylabel('Provisional rating (ordinal 0–3)');a2.set_title('Holistic ratings\n13 common-success pairs');a2.grid(axis='y',color=GRID,zorder=0)
    keys=['Q349','Q350','Q351','Q352'];vals=[count(k)for k in keys];labs=['A wins','B wins','Ties','Indeterminate']
    a3.barh(range(4),vals,color=[NAVY,TEAL,'#9CAEBF',ORANGE],height=.6,zorder=3)
    for y,v in enumerate(vals):a3.text(v+.2,y,str(v),va='center',fontsize=11)
    a3.set_yticks(range(4),labs);a3.invert_yaxis();a3.set_xlim(0,14.4);a3.set_xticks([0,7,14]);a3.set_xlabel('Exploratory pair outcomes');a3.set_title('Pair summary\n14 planned pairs');a3.grid(axis='x',color=GRID,zorder=0)
    fig.text(.07,.16,'Separate successful-answer means: A 25/14 = 1.786; B 29/13 = 2.231. The B budget block has no semantic score.',fontsize=10,color=SLATE)
    foot(fig,'AI-assisted provisional scores; familiar-topic questions; fixed A-before-B order. No significance, formal precision/recall, or component-causal claim.\n28 page Ask submissions → 27 generations. Cache/residency/output-length confound timing; latency is deliberately not plotted as an optimization gain.')
    save(fig,"06_exploratory_ab",title,"Runtime success, shared-success ordinal ratings and pair outcomes are separate; the block is not erased or assigned a semantic zero.",['Q323','Q333','Q324','Q334','Q332','Q342']+keys+['Q344','Q345'],{"success_A":nd('Q323'),"success_B":nd('Q333'),"common_pair_ratings":[nd('Q332'),nd('Q342')],"all_success_ratings":[nd('Q324'),nd('Q334')],"pair_outcomes":dict(zip(labs,vals))})

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    evolution();architecture();development();interventions();failure();ab()
    data={"schema":"pinakes-p3-figures-v1","source_csv":"docs/research-evidence/aggregate_results.csv",
          "source_csv_sha256":hashlib.sha256(CSV.read_bytes()).hexdigest(),
          "matplotlib_version":matplotlib.__version__,"font":"DejaVu Sans",
          "historical_measurements_only":True,"inference_or_benchmark_runs":0,"figures":MANIFEST}
    (OUT/"figure_manifest.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    print(f"Generated {len(MANIFEST)} figures × PNG/SVG/PDF; no RAG execution.")

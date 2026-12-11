import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import sys  # usage: python docs/phase2/make_architecture_diagram.py docs/phase2/architecture.png
ORANGE="#E8541E"; INK="#1F2328"; GREY="#5B6470"; SOFT="#F2F4F6"; GREEN="#1F7A5C"; BLUE="#2F6690"
fig,ax=plt.subplots(figsize=(16,8.6),dpi=150); ax.set_xlim(0,16); ax.set_ylim(0,8.6); ax.axis("off")
def box(x,y,w,h,title,sub="",fc="white",ec=INK,tc=INK,bold=True,fs=10.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=ec,lw=1.4))
    ax.text(x+w/2,y+h/2+(0.17 if sub else 0),title,ha="center",va="center",fontsize=fs,color=tc,weight="bold" if bold else "normal")
    if sub: ax.text(x+w/2,y+h/2-0.2,sub,ha="center",va="center",fontsize=8.3,color=GREY if tc==INK else tc)
def arrow(x1,y1,x2,y2,label="",color=INK,ls="-",lab_dy=0.14,rad=0.0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=13,color=color,lw=1.4,linestyle=ls,connectionstyle=f"arc3,rad={rad}"))
    if label: ax.text((x1+x2)/2,(y1+y2)/2+lab_dy,label,ha="center",va="bottom",fontsize=7.8,color=color,style="italic")
def lane(y,h,title,color):
    ax.add_patch(FancyBboxPatch((0.15,y),15.7,h,boxstyle="round,pad=0.0,rounding_size=0.15",fc=SOFT,ec="none"))
    ax.text(0.35,y+h-0.28,title,fontsize=11.5,weight="bold",color=color,va="center")
# lane A: offline build
lane(5.55,2.9,"A. BUILD  (offline, once per part type: phase2/fit_system.py  ·  ~20 s on a T4 GPU, ~74 s on a laptop CPU)",GREEN)
box(0.45,6.55,2.2,1.05,"Good parts","normal_fit (70% of train)",fc="white")
box(3.05,6.55,2.3,1.05,"Frozen WRN-50-2","ImageNet weights, layer2+3",fc="white")
box(5.75,6.55,2.6,1.05,"PatchCore memory bank","10% greedy coreset of patches",fc="#E3F2EC",ec=GREEN)
box(8.8,6.55,2.6,1.05,"Few-shot calibrator","logistic, 4 params; normal_calfit",fc="#FCE9E1",ec=ORANGE)
box(11.85,6.55,2.0,1.05,"Thresholds","conformal on normal_calthr",fc="#FCE9E1",ec=ORANGE)
box(14.2,6.55,1.5,1.05,"Artifacts","detector.pt\ncalibration.json",fc="white",bold=True,fs=9.5)
arrow(2.65,7.07,3.05,7.07); arrow(5.35,7.07,5.75,7.07); arrow(8.35,7.07,8.8,7.07); arrow(11.4,7.07,11.85,7.07); arrow(13.85,7.07,14.2,7.07)
box(8.8,5.72,2.6,0.6,"k = 10 labeled defects","sealed calibration pool (never test)",fc="white",ec=ORANGE,fs=9)
arrow(10.1,6.32,10.1,6.55,color=ORANGE)
ax.text(12.85,6.32,"REVIEW: 10% FPR   FAIL: 5% FPR",ha="center",fontsize=8,color=ORANGE)
# lane B: online inspection
lane(2.0,3.3,"B. INSPECT  (online, per image: phase2/system.py via Streamlit app or CLI  ·  ~40 ms GPU, ~150 ms CPU)",BLUE)
xs=[0.45,2.55,4.6,6.75,9.05,11.2,13.45]
items=[("Part image","upload / folder"),("Preprocess","resize 256, crop 224"),("Frozen WRN-50-2","28×28 patch features"),
       ("Nearest-neighbour","distance to memory bank"),("Anomaly map","→ 3 map statistics"),("Calibrator","score s = w·z + b"),("Decision","s vs τ_review, τ_fail")]
for x,(t,s) in zip(xs,items):
    fc="#E3F2EC" if t in("Nearest-neighbour",) else "#FCE9E1" if t in("Calibrator","Decision") else "white"
    ec=GREEN if fc=="#E3F2EC" else ORANGE if fc=="#FCE9E1" else INK
    box(x,3.55,1.85 if x<13 else 2.25,1.0,t,s,fc=fc,ec=ec,fs=9.8)
for a,b in zip(xs[:-1],xs[1:]): arrow(a+1.85,4.05,b,4.05)
# outputs
outs=[("PASS / REVIEW / FAIL","verdict"),("Heat map + defect box","explains where"),("Capture warning","brightness > 3 SD from calibration"),("Audit log","CSV: time, score, τ, version, latency")]
for i,(t,s) in enumerate(outs):
    box(4.0+i*2.95,2.2,2.7,0.9,t,s,fc="white",ec=BLUE,tc=INK,fs=9.5)
arrow(14.55,3.55,14.4,3.1,color=BLUE)
ax.text(15.0,3.25,"outputs",fontsize=8,color=BLUE,style="italic")
# artifacts feed online
arrow(14.95,6.55,14.95,4.55,color=GREEN,ls="--")
ax.text(15.05,5.3,"loads",fontsize=8,color=GREEN,style="italic")
# lane C: update loop
lane(0.15,1.6,"C. UPDATE  (when a new defect type appears: app tab 'Add new defect examples')",ORANGE)
box(3.3,0.35,3.4,0.85,"Engineer confirms 5–20 defects","uploads them with a note",fc="white",ec=ORANGE,fs=9.5)
box(7.3,0.35,3.6,0.85,"Refit calibrator + thresholds only","seconds; detector and memory bank unchanged",fc="#FCE9E1",ec=ORANGE,fs=9.5)
box(11.5,0.35,3.6,0.85,"New calibration.json version","old one kept for rollback",fc="white",ec=ORANGE,fs=9.5)
arrow(6.7,0.77,7.3,0.77,color=ORANGE); arrow(10.9,0.77,11.5,0.77,color=ORANGE)
# legend
ax.text(0.45,2.55,"green = Phase I detector\n(reproduced PatchCore)\norange = Phase I extension\n(few-shot calibration,\nfixed-FPR threshold)",fontsize=8,color=GREY,va="center")
plt.savefig(sys.argv[1],bbox_inches="tight",facecolor="white")

"""Figs 4, 5, 6 and S1 Fig of the PLOS ONE manuscript, drawn from the result JSONs. Usage: python figs_paper.py RESULTS_DIR OUT_DIR"""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=sys.argv[1]; OUT=sys.argv[2]; import os; os.makedirs(OUT,exist_ok=True)
J=lambda f: json.load(open(f"{R}/{f}"))
BLUE,VERM,GREEN,ORANGE,GREY="#0072B2","#D55E00","#009E73","#E69F00","#9a9a9a"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8})
def save(fig,name):
    name=os.path.join(OUT,name)
    fig.savefig(name+".png",dpi=200,bbox_inches="tight"); fig.savefig(name+".tif",dpi=400,bbox_inches="tight",pil_kwargs={"compression":"tiff_lzw"}); plt.close(fig)

# ---------- Fig 4 separability vs nulls
p4=J('P4_separability.json'); nr=p4['c_null_references']
fig,ax=plt.subplots(figsize=(6.6,2.9))
rows=[("SP drawing-only vs ParkD binarised, all images",p4['a_SPclean_draw_vs_ParkD_bin']['all'],VERM,"o"),
      ("SP drawing-only vs ParkD binarised, controls",p4['a_SPclean_draw_vs_ParkD_bin']['controls_only'],BLUE,"s"),
      ("HandPD vs NH-unique controls, drawing-only",p4['b_HandPD_HC_vs_NH_new_HC_draw'],GREEN,"^")]
labels=[]; y=5
for lab,dd,c,m in rows:
    lo,hi=dd['seed_pooled_CI']; pt=dd['seed_mean_pooled_oof_bacc']
    ax.errorbar(pt,y,xerr=[[pt-lo],[hi-pt]],fmt=m,color=c,ms=6,capsize=0,lw=1.6); labels.append((y,lab)); y-=1
rng=np.random.default_rng(0)
for lab,vals in [("Site-label permutation (200)",nr['site_permutation_SPclean_draw_vs_ParkD_bin']['values']),("ParkD random halves (10)",nr['ParkD_halves_bin']['per_split']),("SP random halves (10)",nr['SP_clean_halves_draw']['per_split'])]:
    v=np.array(vals); ax.scatter(v,y+rng.uniform(-0.18,0.18,len(v)),s=7,color=GREY,alpha=0.7,lw=0); labels.append((y,lab)); y-=1
ax.set_yticks([a for a,_ in labels]); ax.set_yticklabels([b for _,b in labels])
ax.axvline(0.5,color="#555",ls="--",lw=0.8); ax.set_xlim(0.35,1.02); ax.set_xlabel("Grouped separability (balanced accuracy)")
save(fig,"Fig4")

# ---------- Fig 5 guide region
p3=J('P3_seedpooled.json')['decomposition']; v=J('P7a_vit.json')['within']; p5=J('P5_guide_region.json')['arms']
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw={"width_ratios":[1,1.2]})
xs=np.arange(3); names=["Full image","Drawing-only","Template-only"]
for off,c,lab,src in [(-0.12,BLUE,"ResNet-18",[p3['rgb'],p3['draw'],p3['templ']]),(0.12,ORANGE,"ViT-B/16",[v['SP_clean_rgb'],v['SP_clean_draw'],v['SP_clean_templ']])]:
    for i,dd in enumerate(src):
        pt=dd['seed_mean_pooled_oof']['bacc']; lo,hi=dd['seed_pooled_CI']['bacc']
        a.errorbar(i+off,pt,yerr=[[pt-lo],[hi-pt]],fmt="o",color=c,ms=6,lw=1.6,label=lab if i==0 else None)
a.set_xticks(xs); a.set_xticklabels(names); a.set_ylim(0.70,1.0); a.set_ylabel("Within-SP balanced accuracy"); a.legend(frameon=False,loc="upper right"); a.text(-0.18,1.02,"A",transform=a.transAxes,fontweight="bold",fontsize=11)
arms=["A0","A1","A2","A3","A4"]; desc=["A0\nfull\n→ full","A1\nfull\n→ bin","A2\nbin\n→ bin","A3\ndrawing\n→ bin","A4\ntemplate\n→ bin"]
for i,k in enumerate(arms):
    pt=p5[k]['point']['bacc']; lo,hi=p5[k]['CI']['bacc']; b.errorbar(i,pt,yerr=[[pt-lo],[hi-pt]],fmt="o",color=GREEN,ms=6,lw=1.6)
b.axhline(0.5,color="#555",ls="--",lw=0.8); b.set_xticks(range(5)); b.set_xticklabels(desc,fontsize=8); b.set_ylim(0.3,0.8); b.set_ylabel("Balanced accuracy on ParkD"); b.text(-0.18,1.02,"B",transform=b.transAxes,fontweight="bold",fontsize=11)
fig.tight_layout(); save(fig,"Fig5")

# ---------- Fig 6 representations forest
P2=J('P2_transfer.json')['cells']; V=J('P7a_vit.json')['transfer']; FT=J('P7b_finetune.json')['directions']; H=J('P6_handcrafted.json')
dirs=[("SP→ParkD","SP_clean->ParkD",BLUE),("ParkD→SP","ParkD->SP_clean",VERM)]
models=["Frozen ResNet-18","Frozen ViT-B/16","Fine-tuned ResNet-18, base","Fine-tuned ResNet-18, augmented","Hand-crafted features"]
def det(model,key):
    if model=="Frozen ResNet-18": c=P2[key]
    elif model=="Frozen ViT-B/16": c=V["SP_clean->ParkD (A0)" if key=="SP_clean->ParkD" else key]
    else: c=H[key]
    return c['point'],c['CI']
fig,axs=plt.subplots(1,2,figsize=(7.4,3.4),sharey=True)
for mi,(metric,ax) in enumerate([("bacc",axs[0]),("auc",axs[1])]):
    for j,(lab,key,col) in enumerate(dirs):
        for i,m in enumerate(models):
            y=len(models)-1-i+(0.15 if j==0 else -0.15)
            if m.startswith("Fine-tuned"):
                arm="FT-base" if "base" in m else "FT-aug"; dd=FT[key][arm]; ens=dd['seed_averaged_scores']
                pt=ens['point'][metric]; lo,hi=ens['CI'][metric]
                ax.errorbar(pt,y,xerr=[[pt-lo],[hi-pt]],fmt="s",color=col,ms=5,lw=1.5,label=None)
                mu=dd['mean_bacc' if metric=="bacc" else 'mean_auc']; sd=dd['seed_SD_bacc' if metric=="bacc" else 'seed_SD_auc']
                ax.errorbar(mu,y+0.07*(1 if j==0 else -1),xerr=sd,fmt="D",mfc="white",color=col,ms=4,lw=0.9,ls="none",elinewidth=0.9,capsize=0)
            else:
                pt,ci=det(m,key); p=pt[metric]; lo,hi=ci[metric]
                ax.errorbar(p,y,xerr=[[p-lo],[hi-p]],fmt="o",color=col,ms=5,lw=1.5,label=lab if (i==0) else None)
    ax.axvline(0.5,color="#555",ls="--",lw=0.8); ax.set_xlim(0.2,1.0)
    ax.set_xlabel("Balanced accuracy" if metric=="bacc" else "AUROC")
    ax.text(-0.04 if mi else -0.62,1.02,"AB"[mi],transform=ax.transAxes,fontweight="bold",fontsize=11)
axs[0].set_yticks(range(len(models))); axs[0].set_yticklabels(models[::-1])
from matplotlib.lines import Line2D
h=[Line2D([],[],color=BLUE,marker="o",lw=1.5,label="SP → ParkD"),Line2D([],[],color=VERM,marker="o",lw=1.5,label="ParkD → SP"),
   Line2D([],[],color="#333",marker="s",lw=1.5,label="Ensemble of 10 seeds, 95% CI"),Line2D([],[],color="#333",marker="D",mfc="white",lw=0.9,label="Mean of 10 seeds ± seed SD")]
fig.legend(handles=h,loc="lower center",ncol=4,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.04))
fig.tight_layout(rect=(0,0.06,1,1)); save(fig,"Fig6")

# ---------- S1 Fig ladders
L=J('P8_h1_reanalysis.json')['a_within_ladder']
names={"F1_ink_neutral":"Ink to neutral grey","F2_resolution":"Resolution to 256 px","F3_blur":"Gaussian blur","F4_intensity":"Luminance to ParkD","F5_guide_suppress":"Guide suppression","COMB":"All combined","NC1_brightness":"Control: brightness","NC2_rotation":"Control: rotation"}
fig,axs=plt.subplots(2,4,figsize=(7.6,3.9),sharex=True,sharey=True)
for ax,(k,lab) in zip(axs.ravel(),names.items()):
    dd=L[k]; c=GREY if k.startswith("NC") else BLUE
    ax.plot(dd['sep'],dd['delta_bacc_seed0'],"-o",color=c,ms=3.5,lw=1.2)
    ax.set_title(f"{lab}\nρ = {dd['rho']:.2f}",fontsize=8); ax.axhline(0,color="#bbb",lw=0.6)
for ax in axs[1]: ax.set_xlabel("Separability")
for ax in axs[:,0]: ax.set_ylabel("Δ balanced accuracy")
fig.tight_layout(); save(fig,"S1_Fig")
print("done")


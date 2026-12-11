"""Fused evaluation of direct reconstruction, latent cycles and one-way translation."""
import csv
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

import allfold as base
import archs4_centering as ac
import cohorts
from panel_utils import locate_frozen, centroids, tissue_rank


def load_legs(args, domains):
    import torch
    import evaluate_translation as et
    root = args.root / "models"
    ck = torch.load(root/f"fold_{args.fold}_normal.pt", map_location="cpu", weights_only=False)
    rev = torch.load(root/f"fold_{args.fold}_normal_m2h.pt", map_location="cpu", weights_only=False)
    config = ck["args"]
    ac.check(config == rev["args"] and config.get("fold") == args.fold and "ensemble_id" not in config,
             "Unexpected checkpoint identity")
    eh, em, dh, dm, forward = et.build_models(config, *(len(domains[s]["genes"]) for s in ac.SPECIES), "cpu")
    reverse = et.Flow(config["latent_dim"], config["latent_dim"]//2, dtype=torch.float)
    modules = [(eh,"encoder_human"),(em,"encoder_mouse"),(dh,"decoder_human"),(dm,"decoder_mouse"),
               (forward,"flow_h2m"),(reverse,"flow_m2h")]
    for model, key in modules:
        model.load_state_dict((rev if key=="flow_m2h" else ck)[key])
        model.eval().to(args.device)
    return {"human":(eh,dh,forward,reverse,dm),"mouse":(em,dm,reverse,forward,dh)}


class Moments:
    def __init__(self,width):
        self.n = 0
        self.sums = np.zeros((4,width),dtype=np.float64)

    def add(self,x,mu,var):
        ac.check(np.isfinite(mu).all() and np.isfinite(var).all() and var.min()>=0,
                 "Invalid Gaussian decoder output")
        for acc,v in zip(self.sums,(x,np.square(x,dtype=np.float64),mu,var)):
            acc += v.sum(axis=0,dtype=np.float64)
        self.n += len(x)

    def metrics(self):
        x,x2,mu,var = self.sums/self.n
        values = {"n":self.n}
        for name,obs,pred in (("mu",x,mu),("var",np.maximum(x2-x*x,0),var)):
            values["pearson_"+name] = ac.correlations(obs[None],pred[None])[0]
            den = np.sum((obs-obs.mean())**2)
            values["r2_"+name] = 1-np.sum((obs-pred)**2)/den if den else np.nan
        return values


def reconstructed_centers(refs, data, legs, device):
    import torch
    eh,dh,*_ = legs["human"]
    out = {}
    for tissue, panel in refs.groupby("tissue_hint"):
        study_means = []
        for _,group in panel.groupby("linked_group"):
            mat = data["test" if group.role.iloc[0]=="external_liver_related" else "matrix"]
            chunks = []
            for start in range(0,len(group),128):
                x = mat[group.position.iloc[start:start+128].to_numpy()]
                mu,_ = dh(eh(torch.from_numpy(x).to(device)))
                chunks.append(mu.cpu().numpy()[:,data["cols"]])
            study_means.append(pd.DataFrame(np.vstack(chunks),dtype=np.float64).groupby(group.unit.to_numpy()).mean().mean().to_numpy())
        out[tissue] = np.mean(study_means,axis=0)
    return out


class Evaluation:
    def __init__(self,args,domains,means,legs,panel,atlas):
        self.args,self.domains,self.means,self.legs = args,domains,means,legs
        self.moments,self.special = {},[]
        self.anchors,self.axis,self.sex_axis = cohorts.readouts(panel,domains)
        refs = panel[panel.purpose.str.endswith("_reference")]
        self.centers = centroids(refs,domains["human"])
        self.ae_centers = reconstructed_centers(refs,domains["human"],legs,args.device)
        queries = panel[~panel.purpose.str.endswith("_reference")].copy()
        queries["cohort"] = "liver"
        atlas = atlas[atlas.validation_fold.isin([-1,args.fold])].copy()
        atlas["species"],atlas["sex"] = "mouse","unknown"
        atlas["purpose"] = np.where(atlas.tissue_hint.eq("liver"),"atlas_liver","atlas_non_liver")
        atlas["cohort"] = np.where(atlas.validation_fold.eq(-1),"liver","cv")
        atlas["in_model_training"] = False
        frame = pd.concat([queries,atlas],ignore_index=True)
        self.targets = {(c,s):g.set_index("gsm") for (c,s),g in frame.groupby(["cohort","species"])}
        self.expected = set(frame.gsm)
        ac.check(frame.gsm.is_unique,"Duplicated query GSM")
        self.seen = set()

    def profiles(self,meta,source,x,recon,cycle,translation):
        target = "human" if source=="mouse" else "mouse"
        for path,host,v in (("observed",source,x),("reconstruction",source,recon),("cycle",source,cycle),
                            ("translation",target,translation)):
            cols = self.domains[host]["cols"]
            matched = v[:,cols]
            d = meta[["unit","linked_group","tissue_hint","purpose","sex","in_model_training"]].reset_index().copy()
            d["source"],d["path"],d["output_species"] = source,path,host
            d["species_fit_study"] = d.linked_group.isin(cohorts.MOUSE_FIT)
            d["mouse_identity"] = (matched-self.anchors["human"]) @ self.axis
            d["human_sex_score"] = (matched-self.anchors["human"]) @ self.sex_axis
            if host=="human":
                hm = self.means["human"][cols]
                scores = tissue_rank(matched,self.centers,hm)
                d = pd.concat([d,pd.DataFrame(scores)],axis=1)
                sensitivity = tissue_rank(matched,self.ae_centers,hm)
                d["ae_reference_liver_rank"] = sensitivity["liver_midrank"]
                d["ae_reference_liver_cosine"] = sensitivity["cosine_liver"]
            if path=="translation" and source=="mouse":
                observed = x[:,self.domains["mouse"]["cols"]]
                mm = self.means["mouse"][self.domains["mouse"]["cols"]]
                fixed = np.broadcast_to(self.centers["liver"],observed.shape)
                d["fixed_raw"] = ac.correlations(observed,fixed)
                d["fixed_centered"] = ac.correlations(observed-mm,fixed-hm)
                d["model_centered"] = ac.correlations(observed-mm,matched-hm)
            self.special.append(d)

    def predict(self,direction,pos,x):
        import torch
        from evaluate_translation import flow_step_n
        src,_ = ac.DIRECTIONS[direction]
        domain,mean = self.domains[src],self.means[src]
        ids = domain["queries"][pos]
        enc,dec,outward,back,target_dec = self.legs[src]
        z = enc(torch.from_numpy(x).to(self.args.device))
        translated = flow_step_n(outward,z)
        mu_t,_ = target_dec(translated)
        pred = mu_t.cpu().numpy()
        targets = self.targets.get((self.args.cohort,src))
        mask = np.array([gsm in targets.index for gsm in ids]) if targets is not None else np.zeros(len(x),bool)
        selected = {}
        cols = domain["cols"]
        for path,latent in (("reconstruction",z),("cycle",flow_step_n(back,translated))):
            mu,var = (v.cpu().numpy() for v in dec(latent))
            key = (self.args.cohort,src,path)
            if key not in self.moments:
                self.moments[key] = Moments(x.shape[1])
            self.moments[key].add(x,mu,var)
            if mask.any():
                selected[path] = mu[mask]
                if self.args.cohort=="liver":
                    liver = mask.copy()
                    liver[mask] = targets.loc[ids[mask],"purpose"].isin(["real_human_liver_control","mouse_liver_query"])
                    if liver.any():
                        k=("curated_liver",src,path)
                        if k not in self.moments:
                            self.moments[k]=Moments(x.shape[1])
                        self.moments[k].add(x[liver],mu[liver],var[liver])
            raw = ac.correlations(mu,x)
            centered = ac.correlations(mu-mean,x-mean)
            mapped = ac.correlations(mu[:,cols]-mean[cols],x[:,cols]-mean[cols])
            self.writer.writerows(zip(ids,[src]*len(x),[path]*len(x),raw,centered,mapped))
        if mask.any():
            subids = ids[mask]
            self.seen.update(subids)
            self.profiles(targets.loc[subids],src,x[mask],selected["reconstruction"],selected["cycle"],pred[mask])
        return pred


def evaluate(args):
    import torch
    import gzip
    args.device,args.batch,args.limit,args.decoded_dir = "cuda",128,0,None
    args.archived_map = Path(__file__).with_name("reference") / "orthologue_gene_map.csv"
    ac.check(torch.cuda.is_available(),"CUDA unavailable")
    means = {s:np.load(args.run/f"{s}_means.npy")[args.fold] for s in ac.SPECIES}
    args.cohort = "liver"
    liver = ac.inputs(args)
    if liver[-1]:raise FileNotFoundError(liver[-1])
    panel = locate_frozen(cohorts.fixed_panel(),liver[0],args.fold)
    panel["sex"] = [cohorts.specimen_sex(r) for r in panel.itertuples()]
    out = args.run/f"fold{args.fold}"
    out.mkdir(exist_ok=False)
    panel.groupby(["purpose","linked_group"]).in_model_training.agg(["size","sum"]).to_csv(out/"panel_exposure.csv")
    metrics = []
    with torch.inference_mode():
        ev = Evaluation(args,liver[0],means,load_legs(args,liver[0]),panel,pd.read_csv(args.run/"atlas.csv",dtype={"unit":str}))
        for cohort in ("liver","cv"):
            args.cohort,args.out = cohort,out/cohort
            domains,archives,pairs,missing = liver if cohort=="liver" else ac.inputs(args)
            if missing:raise FileNotFoundError(missing)
            ev.domains = domains
            start = monotonic()
            with gzip.open(out/f"{cohort}_home.csv.gz","wt",newline="",compresslevel=2) as stream:
                ev.writer = csv.writer(stream)
                ev.writer.writerow(["gsm","species","path","raw_native","centered_native","centered_matched"])
                ac.score(args,domains,archives,pairs,predict=ev.predict,training_means=means)
            data = pd.read_csv(args.out/"scores.csv")
            for dr,(src,_) in ac.DIRECTIONS.items():
                g = data[data.direction==dr]
                ids = domains[src]["queries"]
                ac.check(np.array_equal(g.sample_id.values,ids) and g.sample_id.is_unique,"Missing translation rows")
                metrics.append(dict(fold=args.fold,cohort=cohort,direction=dr,n=len(g),
                                    raw_mean=g.pearson_raw.mean(),centered_mean=g.pearson_centered.mean(),
                                    raw_valid=g.pearson_raw.count(),centered_valid=g.pearson_centered.count(),
                                    max_raw_error=(g.pearson_raw.fillna(0)-g.archived_raw).abs().max(),
                                    ordered_queries_sha256=base.axis_digest(ids),gpu=torch.cuda.get_device_name(0),
                                    elapsed_both_directions_seconds=monotonic()-start))
    ac.check(ev.seen==ev.expected,"Some panel queries were not evaluated")
    for row in metrics:
        source,_ = ac.DIRECTIONS[row["direction"]]
        for path in ("reconstruction","cycle"):
            ac.check(ev.moments[(row["cohort"],source,path)].n == row["n"], "Incomplete home metrics")
    for species,purpose in (("human","real_human_liver_control"),("mouse","mouse_liver_query")):
        for path in ("reconstruction","cycle"):
            ac.check(ev.moments[("curated_liver",species,path)].n == panel.purpose.eq(purpose).sum(),
                     "Incomplete curated Gaussian summary")
    profiles = pd.concat(ev.special,ignore_index=True)
    ac.check(len(profiles)==4*len(ev.expected) and not profiles.duplicated(["gsm","path"]).any(),"Incomplete panel paths")
    profiles.to_csv(out/"profiles.csv",index=False)
    pd.DataFrame([dict(cohort=c,species=s,path=p,**v.metrics()) for (c,s,p),v in ev.moments.items()]).to_csv(out/"gaussian.csv",index=False)
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)

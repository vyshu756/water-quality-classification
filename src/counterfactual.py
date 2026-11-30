import numpy as np
from .config import FEATURES, CLASSES

def counterfactual(service, values, target_class=None, max_changes=3):
    base=np.asarray(values,dtype=float).reshape(1,-1); original=service.predict(base[0]); target=target_class or (CLASSES[max(0,CLASSES.index(original["predicted_class"])-1)])
    if target not in CLASSES: raise ValueError(f"target_class must be one of {CLASSES}")
    if original["predicted_class"]==target:
        return {"scenario_label":"Model-derived decision-boundary scenario; not a causal treatment prediction.","current_class":target,"target_class":target,
                "suggestion":{"values":base[0].tolist(),"changed_parameters":[],"predicted_class":target,"distance_cost":0.0,"plausible":True},"found":True,"constraint":"No change required; temperature is held fixed."}
    ranges=service.ranges; best=None
    # Search observed quantiles, respecting raw units and limiting the number of changed values.
    candidates=[]
    for i,f in enumerate(FEATURES):
        lo,hi=ranges[f]; candidates.append((i,np.unique(np.quantile(service.reference_raw[:,i],[.05,.25,.5,.75,.95]).round(6))))
    import itertools
    for k in range(1,max_changes+1):
        for chosen in itertools.combinations(range(8),k):
            if 0 in chosen: continue  # Temperature is contextual here, not a suggested intervention.
            option_lists=[dict(candidates)[i] for i in chosen]
            for vals in itertools.product(*option_lists):
                proposal=base.copy()
                for i,val in zip(chosen,vals): proposal[0,i]=val
                pred=service.predict(proposal[0])
                if pred["predicted_class"]==target and pred["in_distribution"]:
                    cost=float(np.linalg.norm((proposal-base)/(np.ptp(service.reference_raw,axis=0)+1e-9)))
                    if best is None or cost<best["distance_cost"]: best={"values":proposal[0].tolist(),"changed_parameters":[FEATURES[i] for i in chosen],"predicted_class":pred["predicted_class"],"distance_cost":cost,"plausible":True}
            if best: break
        if best: break
    return {"scenario_label":"Model-derived decision-boundary scenario; not a causal treatment prediction.","current_class":original["predicted_class"],"target_class":target,
            "suggestion":best,"found":best is not None,"constraint":"Temperature is fixed; only observed-range quantiles for other parameters and in-distribution scenarios with at most max_changes parameters were accepted."}

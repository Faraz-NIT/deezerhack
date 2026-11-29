"""Compare the four historical ranks when keeping only originally feasible masks."""

import json
import numpy as np

from measure import HERE, ROOT, MIX, digest, measurements, read_panels, three, weighted_mean


def main():
    src=HERE/"mask_assignment.npz"
    with np.load(src) as z:
        aliases,fallback,requested=z["aliases"],z["fallback"],z["requested"]
    with np.load(ROOT/"dz/proc/holdout.npz") as z:
        h=dict(z)
    assert np.array_equal(aliases,h["pl"])
    assert np.array_equal(fallback,requested!=h["scenario"])
    result={"mask_assignment_sha256":digest(src),"target_scenario_weights":MIX.tolist(),
            "comparison":"Standardize the six assigned scenarios to their official proportions after dropping playlists for which the originally drawn scenario was infeasible, then compare to the same metrics before dropping them.",
            "panels":{}}
    for role in ("fixed","reserve"):
        rows,names,ranks,_=read_panels(role)
        if len(names)!=4:
            raise ValueError("All four release models are required")
        values,hidden=measurements(rows,ranks,h)
        actual=h["scenario"][rows]
        keep=~fallback[rows]
        assert np.array_equal(actual[keep],requested[rows][keep])
        outputs={}
        for label,g in (("all",np.ones(len(rows),bool)),("originally_feasible",keep)):
            mean=three(weighted_mean(values[g],actual[g]))
            outputs[label]={n:v.tolist() for n,v in zip(names,mean)}
            outputs[label]["mean_hidden"]=float(weighted_mean(hidden[g],actual[g]))
            outputs[label]["counts_by_actual_scenario"]=np.bincount(actual[g],minlength=6).tolist()
        result["panels"][role]={"total":len(rows),"excluded":int((~keep).sum()),
            "excluded_as_drawn":np.bincount(requested[rows][~keep],minlength=6).tolist(),
            "excluded_as_applied":np.bincount(actual[~keep],minlength=6).tolist(),
            "metrics_order":["ndcg","recall","harmonic"],**outputs}
    (HERE/"mask_feasibility.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result["panels"]))


if __name__=="__main__":
    main()

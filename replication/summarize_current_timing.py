"""Summarize all declared repetitions, without selecting favorable runs."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics
from atomic_io import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--partial",action="store_true")
    a=p.parse_args();root=a.out.resolve()
    protocol=json.loads((root/"PROTOCOL.json").read_text(encoding="utf-8"))
    rows=[];missing=[]
    for task in protocol["tasks"]:
        path=root/"runs"/task["id"]/"ACCEPTED.json"
        if path.exists():rows.append(json.loads(path.read_text(encoding="utf-8")))
        else:missing.append(task["id"])
    if missing and not a.partial:raise RuntimeError(f"{len(missing)} declared tasks not yet accepted")
    groups=[]
    for case in protocol["cases"]:
        for config,settings in protocol["configs"].items():
            group=[x for x in rows if x["case"]==case and x["config"]==config]
            if not group:continue
            values=[x["workflow_sec"] for x in group]
            groups.append(dict(case=case,config=config,software=settings["software"],
                N=group[0]["N"],L=group[0]["L"],M=group[0]["M"],K=2,starts=group[0]["starts"],
                repetitions=len(group),median_sec=statistics.median(values),
                min_sec=min(values),max_sec=max(values),
                sampled_peak_RSS_GiB=max(x["process_tree_peak_RSS_GiB"] for x in group),
                min_BIC=min(x["BIC"] for x in group),max_BIC=max(x["BIC"] for x in group),
                min_ARI_vs_saved_reference=min(x["ARI_vs_reference"] for x in group)))
    for row in groups:
        refs={x["config"]:x["median_sec"] for x in groups if x["case"]==row["case"]}
        row["Rserial_over_config"]=refs.get("r_serial",float("nan"))/row["median_sec"]
        row["Rcl8_over_config"]=refs.get("r_cl8",float("nan"))/row["median_sec"]
    label="PARTIAL" if missing else "FINAL"
    for name,data in [(label+"_ALL_RUNS.csv",rows),(label+"_MEDIANS.csv",groups)]:
        if data:
            with (root/name).open("w",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    quality=[]
    for case in protocol["cases"]:
        rr=[x for x in rows if x["case"]==case and x["software"]=="R"]
        ff=[x for x in rows if x["case"]==case and x["software"]=="FastLCMM"]
        quality.append(dict(case=case,accepted_R=len(rr),accepted_Fast=len(ff),
            all_converged=all(x["conv"]==1 for x in rr+ff) if rr+ff else None,
            minimum_reference_ARI=min([x["ARI_vs_reference"] for x in rr+ff],default=None),
            max_current_Fast_R_BIC_difference=max([abs(x["BIC"]-y["BIC"]) for x in rr for y in ff],default=None)))
    record=dict(state="partial" if missing else "completed",accepted=len(rows),declared=len(protocol['tasks']),missing=missing,
                statistics="Median of all three declared full workflow repetitions per configuration; no trimming",
                scope=protocol["timing"],quality=quality,
                protocol_sha256=hashlib.sha256((root/"PROTOCOL.json").read_bytes()).hexdigest(),
                all_three_repetitions_complete=not missing and all(x["repetitions"]==3 for x in groups))
    atomic_json(root/(label+"_SUMMARY.json"),record)
    print(json.dumps(record,ensure_ascii=False))

if __name__=="__main__":main()

"""Read completed public thread experiments, compare all repeats, never fit."""
from pathlib import Path
import argparse,csv,json,statistics
from common import ROOT,load,sha,write
from run_thread_baseline import evaluate
from run_current_timing import ari,labels

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();protocol=load(out/'PROTOCOL.json')
    for name,h in protocol['engine_sha256'].items():assert sha(ROOT/name)==h
    for name,h in protocol['helper_sha256'].items():assert sha(name)==h
    records=[]
    for task in protocol['tasks']:
        row=evaluate(out,task);assert row==load(out/'runs'/task['id']/'ACCEPTED.json');records.append(row)
    assert len(records)==15
    # Verify saved tensors independently of each worker's reported flag.
    import torch
    torch.set_num_threads(1)
    original={i:torch.load(Path(protocol['starts'])/f'initial_{i}.pt',map_location='cpu',weights_only=False) for i in range(1,6)}
    tensor_checks=0
    for row in records:
        folder=out/'runs'/row['id']/'native'
        for i in range(1,6):
            state=torch.load(folder/'starts'/f'initial_{i}.pt',map_location='cpu',weights_only=False)
            assert set(state)==set(original[i])
            for name,v in state.items():assert torch.equal(v,original[i][name]);tensor_checks+=1
        assert len(list((folder/'starts').glob('finished_*.pt')))==5
    pairs=[]
    for i,left in enumerate(records):
        ll=labels(out/'runs'/left['id']/'native/postprob.csv')
        for right in records[i+1:]:
            score=ari(ll,labels(out/'runs'/right['id']/'native/postprob.csv'))
            delta=abs(left['BIC']-right['BIC']);assert score==1 and delta<.001
            pairs.append(dict(left=left['id'],right=right['id'],ARI=score,absolute_BIC_difference=delta))
    groups=[]
    for name,config in protocol['configs'].items():
        rr=[x for x in records if x['config']==name];assert sorted(x['repeat'] for x in rr)==[1,2,3]
        values=[x['search_sec'] for x in rr]
        groups.append(dict(config=name,device=config['device'],threads=config['threads'],repetitions=3,
            median_sec=statistics.median(values),min_sec=min(values),max_sec=max(values),
            max_RSS_GiB=max(x['sampled_peak_RSS_GiB'] for x in rr),
            max_raw_score=max(x['max_abs_raw_score'] for x in rr)))
    cpus=[x for x in groups if x['device']=='cpu'];best=min(cpus,key=lambda x:x['median_sec'])
    gpu=next(x for x in groups if x['device']=='cuda')
    for row in groups:row['time_over_gpu']=row['median_sec']/gpu['median_sec']
    for filename,data in [('ALL_RUNS.csv',records),('MEDIANS.csv',groups)]:
        with (out/filename).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary=dict(state='completed',all_checks_pass=True,accepted=15,repetitions_per_config=3,
        best_tested_CPU=best,best_tested_CPU_over_GPU=best['median_sec']/gpu['median_sec'],
        GPU=gpu,max_pairwise_BIC_difference=max(x['absolute_BIC_difference'] for x in pairs),
        min_pairwise_ARI=min(x['ARI'] for x in pairs),pairwise_comparisons=pairs,
        independently_checked_state_tensors=tensor_checks,all_model_sources_unchanged=True,
        protocol_sha256=sha(out/'PROTOCOL.json'),summarization_model_fits=0,R_jobs=0)
    write(out/'FINAL_AUDIT.json',summary)
    lines=['# \u5927\u89c4\u6a21\u516c\u5f00\u8f93\u5165\u7684CPU\u7ebf\u7a0b\u4e0eGPU\u5bf9\u7167\uff082026-11-24\uff09','','## \u7ed3\u679c','','\u8f93\u5165\u4e3a6,000\u4e2a\u5206\u6790\u5355\u4f4d\u3001240,000\u884c\u30014\u6307\u6807\uff0cK=2\u3002\u6240\u6709\u914d\u7f6e\u5171\u4eab\u540c\u4e00\u5df2\u6536\u655bK=1\uff0c\u9010\u5143\u7d20\u91cd\u653e\u6b64\u524d\u4fdd\u5b58\u7684\u76f8\u540c\u4e94\u4e2a\u8d77\u70b9\uff0crep=5\u3001maxiter=50\u3001float64\u3002CPU\u5185\u8fd0\u7b97\u7ebf\u7a0b\u4e3a1\u30014\u30018\u300116\uff1bGPU\u5bbf\u4e3bCPU16\u7ebf\u7a0b\uff0c\u6240\u6709\u65b0\u914d\u7f6einterop=1\u3002\u6bcf\u914d\u7f6e\u4e09\u6b21\uff0c\u987a\u5e8f\u8f6e\u6362\uff1b\u65e7\u5355\u6b21\u7ed3\u679c\u4e0d\u4f5c\u4e3a\u65b0\u91cd\u590d\u3002','',
        '| \u914d\u7f6e | \u4e2d\u4f4d\u79d2 | \u6700\u5c0f\u79d2 | \u6700\u5927\u79d2 | RSS GiB |','|---|---:|---:|---:|---:|']
    for row in groups:lines.append(f"| {row['config']} | {row['median_sec']:.3f} | {row['min_sec']:.3f} | {row['max_sec']:.3f} | {row['max_RSS_GiB']:.3f} |")
    ratio=summary['best_tested_CPU_over_GPU']
    lines+=['',f"\u6240\u6d4bCPU\u914d\u7f6e\u4e2d\u6700\u5feb\u7684\u662f{best['config']}\uff0c\u4e2d\u4f4d{best['median_sec']:.3f}\u79d2\uff1bGPU\u4e2d\u4f4d{gpu['median_sec']:.3f}\u79d2\u3002CPU/GPU\u65f6\u95f4\u6bd4\u4e3a{ratio:.6f}\u3002\u8be5\u6bd4\u5927\u4e8e1\u8868\u793aGPU\u66f4\u5feb\uff0c\u5c0f\u4e8e1\u8868\u793a\u6240\u6d4b\u6700\u5febCPU\u66f4\u5feb\u3002\u8fd9\u91cc\u53ea\u79f0\u6240\u6d4b\u914d\u7f6e\uff0c\u4e0d\u58f0\u79f0\u904d\u5386\u6240\u6709\u53ef\u80fdCPU\u8bbe\u7f6e\u3002",'',
        f"\u5168\u90e815\u9879\u6700\u7ec8\u6536\u655b\uff0c\u72ec\u7acb\u539f\u59cb\u884c\u4f3c\u7136\u3001\u603bscore\u3001\u4fe1\u606f\u77e9\u9635\u53ca\u540e\u9a8c\u590d\u7b97\u901a\u8fc7\uff1b105\u9879\u4e24\u4e24\u5206\u7c7b\u6bd4\u8f83ARI\u5747\u4e3a1\uff0c\u6700\u5927BIC\u5dee{summary['max_pairwise_BIC_difference']:.12g}\u3002\u9010\u9879\u4fdd\u5b58\u7684\u5b9e\u9645\u8d77\u70b9\u7ecf\u72ec\u7acb\u5f20\u91cf\u6bd4\u8f83\u4e00\u81f4\uff08{tensor_checks}\u9879\u5f20\u91cf\u68c0\u67e5\uff09\u3002\u6a21\u578b\u5f15\u64ce20\u4e2a\u6e90\u7801\u6a21\u5757\u53ca\u51bb\u7ed3\u8f85\u52a9\u7a0b\u5e8f\u672a\u53d8\u3002",'',
        '## \u8ba1\u65f6\u8303\u56f4\u4e0e\u65e7\u8bb0\u5f55','',protocol['timing'], '',
        '\u672c\u8f6e\u8ba1\u65f6\u6392\u9664\u5171\u4eabK=1\u3001\u8f93\u5165\u51c6\u5907\u3001\u6700\u7ec8\u6a21\u578b/\u540e\u9a8c\u5bfc\u51fa\u548c\u5355\u72ec\u590d\u7b97\uff1b\u5305\u542bK=2\u539f\u751fAPI\u8c03\u7528\u53ca\u9010\u8d77\u70b9\u91cd\u653e\u3001\u72b6\u6001\u4fdd\u5b58\u3002GPU\u6309\u539f\u8bbe\u5907\u5b9e\u9a8c\u5728\u641c\u7d22\u524d\u540e\u540c\u6b65\uff0c\u8bbe\u5907\u51c6\u5907\u5728\u641c\u7d22\u8ba1\u65f6\u524d\u5b8c\u6210\u3002\u56e0\u6b64\u8be5\u8ba1\u65f6\u5c5e\u4e8e\u4e94\u8d77\u70b9\u641c\u7d22\uff0c\u4e0d\u662fK=1\u20135\u6574\u94fe\uff0c\u4e5f\u4e0d\u540c\u4e8e45\u9879\u77e9\u9635\u7684\u6bcf\u6b21\u72ec\u7acbK=1\u5b8c\u6574\u6d41\u7a0b\u3002', '',
        '\u6b64\u524d\u540c\u7248\u672cCPU16/GPU\u5355\u5bf9\u4e3a126.453012/65.128999\u79d2\uff081.941578\uff09\uff0c\u8be5\u5bf9\u5355\u6b21\u8bb0\u5f55\u5355\u5217\u4fdd\u7559\u3002\u65e7\u8bb0\u5f55\u672a\u663e\u5f0f\u8bb0\u5f55interop\uff0c\u4e0d\u80fd\u5c06\u5176\u4e0e\u672c\u8f6e\u4e09\u91cd\u590d\u6df7\u4e3a\u540c\u7ec4\uff1b\u672c\u8f6e\u91cd\u65b0\u6d4bCPU16\u548cGPU\u7528\u4e8e\u540c\u6279\u6bd4\u8f83\u3002', '',
        '\u672c\u8f6e\u672a\u91cd\u8dd1R\uff0c\u672a\u5b9e\u73b0GPU\u4f18\u5316\uff0c\u4e5f\u672a\u8dd1\u5b8c\u6574CPU K=1\u20135\u94fe\u3002\u4e0d\u5f97\u628a\u4e94\u8d77\u70b9K=2\u65f6\u95f4\u6216\u5355\u4e2a\u8bbe\u5907\u65f6\u95f4\u6bd4\u76f4\u63a5\u5916\u63a8\u4e3a\u6574\u94fe\u5b9e\u6d4b\u3002\u539f\u59cb\u5355\u6b21\u503c\u89c1ALL_RUNS.csv\uff0c\u6c47\u603b\u89c1MEDIANS.csv\uff0c\u9010\u8d77\u70b9\u72b6\u6001/\u65e5\u5fd7\u89c1runs\u76ee\u5f55\uff0c\u539f\u6570\u636e\u53ca\u4e94\u8d77\u70b9\u6765\u6e90\u89c1PROTOCOL.json\u3002','']
    (out/'REPORT_\u4e2d\u6587.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='pairwise_comparisons'},ensure_ascii=False))

if __name__=='__main__':main()

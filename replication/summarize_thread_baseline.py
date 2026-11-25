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
    lines=['# 大规模公开输入的CPU线程与GPU对照（2026-11-24）','','## 结果','','输入为6,000个分析单位、240,000行、4指标，K=2。所有配置共享同一已收敛K=1，逐元素重放此前保存的相同五个起点，rep=5、maxiter=50、float64。CPU内运算线程为1、4、8、16；GPU宿主CPU16线程，所有新配置interop=1。每配置三次，顺序轮换；旧单次结果不作为新重复。','',
        '| 配置 | 中位秒 | 最小秒 | 最大秒 | RSS GiB |','|---|---:|---:|---:|---:|']
    for row in groups:lines.append(f"| {row['config']} | {row['median_sec']:.3f} | {row['min_sec']:.3f} | {row['max_sec']:.3f} | {row['max_RSS_GiB']:.3f} |")
    ratio=summary['best_tested_CPU_over_GPU']
    lines+=['',f"所测CPU配置中最快的是{best['config']}，中位{best['median_sec']:.3f}秒；GPU中位{gpu['median_sec']:.3f}秒。CPU/GPU时间比为{ratio:.6f}。该比大于1表示GPU更快，小于1表示所测最快CPU更快。这里只称所测配置，不声称遍历所有可能CPU设置。",'',
        f"全部15项最终收敛，独立原始行似然、总score、信息矩阵及后验复算通过；105项两两分类比较ARI均为1，最大BIC差{summary['max_pairwise_BIC_difference']:.12g}。逐项保存的实际起点经独立张量比较一致（{tensor_checks}项张量检查）。模型引擎20个源码模块及冻结辅助程序未变。",'',
        '## 计时范围与旧记录','',protocol['timing'], '',
        '本轮计时排除共享K=1、输入准备、最终模型/后验导出和单独复算；包含K=2原生API调用及逐起点重放、状态保存。GPU按原设备实验在搜索前后同步，设备准备在搜索计时前完成。因此该计时属于五起点搜索，不是K=1–5整链，也不同于45项矩阵的每次独立K=1完整流程。', '',
        '此前同版本CPU16/GPU单对为126.453012/65.128999秒（1.941578），该对单次记录单列保留。旧记录未显式记录interop，不能将其与本轮三重复混为同组；本轮重新测CPU16和GPU用于同批比较。', '',
        '本轮未重跑R，未实现GPU优化，也未跑完整CPU K=1–5链。不得把五起点K=2时间或单个设备时间比直接外推为整链实测。原始单次值见ALL_RUNS.csv，汇总见MEDIANS.csv，逐起点状态/日志见runs目录，原数据及五起点来源见PROTOCOL.json。','']
    (out/'REPORT_中文.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='pairwise_comparisons'},ensure_ascii=False))

if __name__=='__main__':main()

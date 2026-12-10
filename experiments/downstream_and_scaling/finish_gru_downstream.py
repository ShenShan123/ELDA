"""Run independent checks and reconcile completed evidence into existing docs."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from audit_frozen import HERE,read,write,sha
from activity_labels import now

OUT=HERE/'run_20261028_gru_downstream'


def load_csv(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def run():
    assert read(OUT/'STATUS.json')['stage']=='complete'
    assert read(OUT/'independent_audit.json')['passed']
    assert sha(HERE/'audit_gru_downstream.py')==read(OUT/'supplemental_audit_plan.json')['script_sha256']
    for script,args in (('audit_gru_downstream.py',[]),('gru_downstream_extra_cohort.py',['run'])):
        write(OUT/'delivery_STATUS.json',{'stage':script,'updated_utc':now()})
        with (OUT/(script+'.log')).open('w') as f:
            subprocess.run([sys.executable,str(HERE/script),*args],cwd=str(HERE),stdout=f,stderr=subprocess.STDOUT,check=True)
    assert read(OUT/'supplemental_independent_audit.json')['passed']
    assert read(OUT/'additional_activity_cohort/audit.json')['passed']
    selected=[r for r in load_csv(OUT/'summary.csv') if r['selected_on_validation']=='True']
    indexed={(r['task'],r['method']):r for r in selected}
    def display(task,method):
        row=indexed[task,method];scale=100 if task=='activity' else 1
        return f"{float(row['MAE_mean'])*scale:.3f} ± {float(row['predictor_seed_SD_of_pool_means'])*scale:.3f}"
    lines=['\n**完成结果（2026-10-28）。** 全部162次正式fit、两个原数据重放、2304个电路两项标注及独立核查均完成。所有模型/比例先于本轮测试计分冻结；原生成器和旧结果不变。执行并发从8调至16，已完成模型复用，OpenROAD宿主Python环境冲突的日志与干净环境恢复记录保留，未按效果重训或换seed。\n',
           '| 方法 | 时序MAE（ps） | 切换活动MAE（百分点） | 验证所选增强比例：时序/活动 |',
           '|---|---:|---:|---:|']
    for method in ('Real_only','Frequency','GRU_SD','ELDA'):
        ratios='/'.join(f"{float(indexed[t,method]['augmentation_percent']):g}%" for t in ('timing','activity'))
        lines.append(f"| {method} | {display('timing',method)} | {display('activity',method)} | {ratios} |")
    lines += ['\n上表先平均三个池，再报告三个预测器seed的均值±SD；不是把九次fit当作九个独立训练seed。池间SD、逐池/逐seed和全部比例见`summary.csv`、`per_pool.csv`、`per_seed.csv`。三个GRU训练seed与ELDA/Frequency三个重叠子池的来源不同，pool重抽为描述性敏感性分析。\n',
              '| 任务 | 差值（前者−后者） | MAE点差 | pool＋family 95%区间 | 四主要对比98.75%区间 |',
              '|---|---|---:|---:|---:|']
    contrasts=load_csv(OUT/'paired_comparisons.csv')
    for r in contrasts:
        scale=100 if r['task']=='activity' else 1
        point=float(r['point_difference'])*scale
        ci=f"[{float(r['pool_family_CI95_low'])*scale:.3f}, {float(r['pool_family_CI95_high'])*scale:.3f}]"
        adjusted=f"[{float(r['pool_family_CI98p75_low'])*scale:.3f}, {float(r['pool_family_CI98p75_high'])*scale:.3f}]" if r['primary']=='True' else '—'
        lines.append(f"| {r['task']} | {r['contrast']} | {point:.3f} | {ci} | {adjusted} |")
    lines.append('\n时序差值单位ps，活动差值单位百分点；负值支持前者误差更低。98.75%仅作为事前固定四个主要对比的Bonferroni区间；不校正此前任务/实验选择或历史测试使用。不能将区间跨零解释为等效，或将固定种子条件区间解释为完整架构不确定性。\n')
    extra=load_csv(OUT/'additional_activity_cohort/summary.csv')
    lines += ['**已有额外真实分区。** 不新增fit或选比例，在既有256个额外分区、21个家族（19与原测试家族重合）上评估活动；ELDA/GRU/Frequency/real-only的MAE百分点分别为'+
              '/'.join(f"{next(float(r['MAE_percentage_points']) for r in extra if r['method']==m):.3f}" for m in ('ELDA','GRU_SD','Frequency','Real_only'))+
              '。这是已知队列的补充检查，不称全新独立确认；区间和逐预测均保留。\n',
              '**交付。** `summary.csv`、`per_pool.csv`、`per_seed.csv`、`paired_comparisons.csv`、全部`test_predictions.csv`、`pool_coverage.csv`、`additional_activity_cohort/`、`gru_downstream.pdf/.png`及`DELIVERY_REVIEW.json`。原始标签、仿真快照、STA日志、162模型和验证轨迹完整保留。原生可实现、分布统计和下游用途分别解释；不能从此推出指定功能正确或容量匹配的架构因果优势。\n']
    text='\n'.join(lines)
    path=HERE/'ELDA_DOWNSTREAM_PLAN.md';old=path.read_text();assert '### 10.23 ' in old
    if '**完成结果（2026-10-28）。** 全部162次正式fit' not in old:
        old=old.replace('### 10.23 GRU-SD增强的时序与切换活动对照（2026-10-28，已冻结并启动）','### 10.23 GRU-SD增强的时序与切换活动对照（2026-10-28，已完成）')
        path.write_text(old+text)
    path=HERE/'ELDA_REBUTTAL_AUDIT.md';old=path.read_text()
    marker='**统一25池对照完成。**'
    if marker not in old:
        path.write_text(old+'\n'+marker+' 全部162次fit与独立核验通过。时序MAE(ps)：ELDA '+display('timing','ELDA')+'、GRU '+display('timing','GRU_SD')+'、Frequency '+display('timing','Frequency')+'；活动MAE(百分点)：ELDA '+display('activity','ELDA')+'、GRU '+display('activity','GRU_SD')+'、Frequency '+display('activity','Frequency')+'。此为验证选比后的共同25候选池新对照，不能与原不同候选池主表混用。全部四个主要对比及保守区间、额外分区检查与边界见方案10.23和`run_20261028_gru_downstream/paired_comparisons.csv`；保留不利结果，不自动概括ELDA对GRU均占优。\n')
    path=HERE/'README.md';old=path.read_text()
    start=old.index('**2026-10-28：GRU-SD时序与切换活动增强对照已启动。**') if '**2026-10-28：GRU-SD时序与切换活动增强对照已启动。**' in old else -1
    if start>=0:
        end=old.index('\n\n',start)
        paragraph='**2026-10-28：GRU-SD时序与切换活动增强对照已完成。** 统一25个可用组件、三个池、R64、256增强电路、同预测器5000更新和三个种子，同等25/50/75%验证搜索，全部162次fit与独立核验通过。时序MAE(ps)：ELDA '+display('timing','ELDA')+'、GRU '+display('timing','GRU_SD')+'、Frequency '+display('timing','Frequency')+'；活动MAE(百分点)：ELDA '+display('activity','ELDA')+'、GRU '+display('activity','GRU_SD')+'、Frequency '+display('activity','Frequency')+'。原生成器不重训/采样；新测试前冻结全部验证选择，原不利结果保留。见[全部比例](run_20261028_gru_downstream/summary.csv)、[逐池](run_20261028_gru_downstream/per_pool.csv)、[差值区间](run_20261028_gru_downstream/paired_comparisons.csv)、[额外分区检查](run_20261028_gru_downstream/additional_activity_cohort/summary.csv)、[图](run_20261028_gru_downstream/gru_downstream.pdf)及方案10.23。'
        path.write_text(old[:start]+paragraph+old[end:])
    write(OUT/'DELIVERY_REVIEW.json',{'created_utc':now(),'computations_complete':True,'formal_fits':162,'original_data_parity_replays':2,
          'both_label_tasks_successful':2304,'source_and_primary_audit_passed':read(OUT/'independent_audit.json')['passed'],
          'supplemental_independent_audit_passed':read(OUT/'supplemental_independent_audit.json')['passed'],
          'extra_existing_cohort_audit_passed':read(OUT/'additional_activity_cohort/audit.json')['passed'],
          'all_outcomes_retained':True,'protocol_sha256':sha(OUT/'frozen_protocol.json'),'figure_visually_reviewed':False,
          'documentation_updated':['ELDA_DOWNSTREAM_PLAN.md10.23','ELDA_REBUTTAL_AUDIT.md20','README.mdlatest'],
          'scope':'Common25 eligible pools and predictor budget; conditional on historical checkpoint/training versions, selected ratios and3pools; no prescribed function or capacity-matched causality claim'})
    write(OUT/'delivery_STATUS.json',{'stage':'complete_pending_visual_review','updated_utc':now()})


if __name__=='__main__':run()

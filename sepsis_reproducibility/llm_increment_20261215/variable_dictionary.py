"""Build human-readable variable definitions from aggregate files only."""
import csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
R=D/'results'
def load(p):return json.loads(p.read_text())
o=load(D/'previous/results/organs.json')
a=load(R/'selection.json')
f=a['full_mimic_fit']['features']
names=dict(zip('map sbp dbp hr rr spo2 temp_c fio2 peep peak_insp plateau tidal_set rr_set minute_vol gcs_eye gcs_motor gcs_verbal urine_ml lactate arterial_ph pao2 paco2 bun anion_gap inr platelets creatinine bilirubin albumin wbc ast hco3 hemoglobin base_excess sodium potassium glucose ptt alt sf pf'.split(),
'平均动脉压 收缩压 舒张压 心率 呼吸频率 脉搏血氧饱和度 体温 吸入氧浓度 呼气末正压 吸气峰压 平台压 设定潮气量 设定呼吸频率 分钟通气量 GCS睁眼 GCS运动 GCS言语 尿量 乳酸 动脉血pH 动脉氧分压 动脉二氧化碳分压 尿素氮 阴离子间隙 国际标准化比值 血小板计数 肌酐 总胆红素 白蛋白 白细胞计数 天冬氨酸氨基转移酶 碳酸氢根 血红蛋白 碱剩余 血钠 血钾 血糖 活化部分凝血活酶时间 丙氨酸氨基转移酶 SpO₂/FiO₂ PaO₂/FiO₂'.split(),strict=True))
meta=o['measurements']
def translate(k,u):
    if k=='age':return ('年龄','入ICU时年龄','MIMIC 最高记为90岁。Amsterdam 用年龄段中点，80岁及以上记85岁。','岁','')
    if k.startswith(('pressor_','bolus_','abx_')):
        kind,t=k.split('_',1)
        group={'pressor':'升压药','bolus':'快速补液','abx':'静脉抗感染药'}[kind]
        items={'first_h':('首次记录时间','窗内首次符合条件的开始时刻距疑似感染起点的小时数。','小时'),
               'agents_n':('药物种类数','按不同药品编码计数，不要求同时使用。','种'),
               'chart_hours_n':('有给药记录的小时数','有开始或调速记录的不同小时格数，不能解释为实际持续时间。','小时格'),
               'ne_log10_median':('去甲肾上腺素速率','去重后取正值速率的中位数，再取常用对数。Amsterdam 无可比剂量。','log10(μg/kg/min)'),
               'starts_n':('补液启动次数','不同启动时刻的数量。MIMIC 用补液标签，Amsterdam 用短时晶体液记录代理。','次'),
               'items_n':('抗感染药编码数','按不同药物条目计数，不按给药次数计。','种')}
        if t in items:return (group,*items[t],'')
        for prefix,why in {'baseline_':'给药前2小时内中位数','delta_pre_':'给药后4至8小时中位数减给药前2小时中位数','delta_early_':'给药后4至8小时中位数减给药后0至2小时中位数','delta_':'给药后0.5至2.5小时中位数减给药前2小时中位数'}.items():
            if t.startswith(prefix):
                x=t[len(prefix):]
                return (group,names[x],why+'。以首次合格记录为零点，后窗必须完整，缺少任一端不计算变化。',meta[x]['unit'],'')
        raise ValueError(k)
    if not k.startswith('mv_'):
        x=k.rsplit('_',2)[0]
        why='末6小时有至少2个有效小时，取小时中位数的中位数。' if 'median' in k else '首24小时内小时中位数的'+('最低值。' if '_min_' in k else '最高值。')
        group='生命体征摘要'
    else:
        x,t=k[3:].rsplit('_',1)
        group='器官相关指标'
        lab='dictionary_only' in meta[x]
        per='每半窗至少2个有效小时。' if x in ['map','sbp','dbp','hr','rr','spo2'] else '每半窗至少1个有效小时。'
        why={'last':'首24小时内最后一个有记录小时的中位数。','late':'后12小时的小时中位数再取中位数。'+per.replace('每半窗','后半窗'),
            'delta':('后12小时末次减前12小时末次，均取最后一个有效小时的中位数。' if lab else '后12小时中位数减前12小时中位数，先按小时汇总。'+per),
            'min':'首24小时内小时中位数的最低值。','max':'首24小时内小时中位数的最高值。','total':''}[t]
        if x=='urine_ml':
            why={'total':'两半窗总量之和，两边各需至少4个记录小时。','late':'后12小时记录总量，至少4个记录小时。','delta':'后12小时总量减前12小时总量，各需至少4个记录小时。'}[t]
        if x in ['sf','pf']:why+=('SpO₂≤97%时计算。' if x=='sf' else '')+'FiO₂ 用同一时刻或之前60分钟内最近记录。'
        if x=='gcs_verbal':why+='插管无法评估时保留缺失。'
    qc=meta[x].get('qc_inclusive')
    return group,names[x],why,u,(' 至 '.join(map(str,qc)) if qc else '按构成项筛查')
def tables():
    with (R/'feature_coverage.csv').open(encoding='utf-8-sig') as f0:records=list(csv.reader(f0))[1:]
    rows=[]
    for k,_,u,ams,mc,ac,am in records:
        info=f[k]
        assert int(mc)==info['n']
        group,name,how,unit,qc=translate(k,u)
        counts=sum(x['features'][k]['retained'] for x in a['outer_folds']['2407'])
        rows.append([group,name,k,how,unit,qc,int(mc),int(ac),ams,info['outside_mode'],counts,'是' if info['missing_indicator'] else '否'])
    binary=load(R/'sites.json')['feature_counts']|{k:v for k,v in load(R/'response_text.json')['counts'].items() if k.startswith('rx_')}
    z='呼吸道 泌尿道 腹腔或消化道 皮肤及软组织 血管内或导管相关 中枢神经系统 提及部位 有否定语句 既往病史 同一类别有冲突 有入选部位线索 有肯定表述 有疑似表述 有被规则排除的语句 革兰阳性球菌 革兰阴性杆菌 艰难梭菌 真菌 病毒 其他预设类别 提及病原体 有否定语句 既往病史 同类证据冲突 有阳性表述被选中 筛查或定植等非致病线索 待回报或不确定推测 含义不明确 出现改善 出现升级或恶化 出现反应欠佳 出现持续需求 出现混合表述 最近一次改善 最近一次升级或恶化 最近一次反应欠佳 最近一次持续需求 最近一次混合表述 涉及升压药 涉及补液 涉及呼吸支持 涉及抗感染或感染源控制 最近线索在后12小时 同类先恶化后改善 同类先改善后恶化 同类多次恶化或反应欠佳'
    labels=[[{'source':'感染部位','pathogen':'病原体','rx':'治疗反应'}[k.split('_')[0]],n,k,count,1655] for (k,count),n in zip(binary.items(),z.split(),strict=True)]
    assert len(rows)==137 and len(labels)==46
    for file,header,values in [('structured_zh.csv','模块 指标 代码字段 计算方法 单位 原始值筛查范围含端点 MIMIC可得人数共3909 Amsterdam可得人数共792 Amsterdam对应来源 MIMIC非众数人数 主分析保留折数共5折 全样本另加缺失标志',rows),('rules_zh.csv','任务 文本规则 代码字段 满足规则人数 有合格病程人数',labels)]:
        with (R/file).open('w',encoding='utf-8-sig',newline='') as out:
            w=csv.writer(out,lineterminator='\n')
            w.writerow(header.split())
            w.writerows(values)
    return rows,labels
if __name__=='__main__':tables()

from pathlib import Path
import csv,json,html,math
root=Path(__file__).resolve().parent/'results'
out=Path(__file__).resolve().parent/'report.zh.html'
out.parent.mkdir(exist_ok=True,parents=True)
j=lambda k:json.loads((root/(k+'.json')).read_text())
rows=lambda k:list(csv.reader((root/(k+'.csv')).read_text(encoding='utf-8-sig').splitlines()))[1:]
d,sh,t,perf=j('diagnostics'),j('grouped_shap'),j('synthetic_trace'),j('performance')['2407']
s,r,v=map(rows,['structured_zh','rules_zh','vif'])
assert len(s)==137 and len(r)==46 and len(v)==249
esc=lambda x:html.escape(str(x))
def table(labels,rr,search=False):
 return '<div class="over"><table'+(' class="search"' if search else '')+'><thead><tr>'+''.join('<th>'+k+'</th>' for k in labels.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(k)+'</td>' for k in a)+'</tr>' for a in rr)+'</tbody></table></div>'
def fold(label,body):
 return '<details><summary>'+label+'</summary>'+body+'</details>'
def pct(n):return f'{n:.1%}'
def vf(n):return '—' if not n else ('∞' if n.lower()=='inf' else f'{float(n):.2f}')
o=['''<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>疑似感染后 24 小时的死亡风险排序｜方法和性能</title><style>
*{box-sizing:border-box}body{color:#172f42;margin:0 auto;max-width:1060px;padding:4vw 3vw 64px;font:16px/1.75 "PingFang SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}header{border-top:6px solid #133b54;padding:20px 0 0}h1{font:700 clamp(29px,4vw,46px)/1.35 "Songti SC",serif;margin:14px 0}h2{font-size:25px;line-height:1.4;margin:45px 0 16px;border-top:1px solid #bdcdd4;padding-top:14px}h3{margin:22px 0 6px}a,summary,b{color:#056965}p{margin:.7em 0}small,.note,code{color:#476176;font-size:.88em}code{overflow-wrap:anywhere;line-height:1.22}nav{display:flex;flex-wrap:wrap;gap:10px 21px;padding-top:12px}a{text-underline-offset:5px}aside{border-left:4px solid #0b8279;padding:13px 20px;background:#eef6f5;margin:15px 0}summary{padding:10px 0;cursor:pointer;font-weight:bold}details{border-bottom:1px solid #dce6eb}table{width:100%;font-size:14px;line-height:1.55;border-collapse:collapse;text-align:left}th,td{padding:8px;border-bottom:1px solid #d9e3e6;vertical-align:top}th{color:#113f59;background:#e9f1f4;white-space:nowrap}tbody tr:nth-child(even){background:#f6f9fb}tr:hover{background:#e7f4f1}td:first-child{min-width:85px}.over{overflow:auto;margin-bottom:11px}.search{min-width:700px}.search td:first-child{width:22%}.search td{overflow-wrap:anywhere}input,button{font:inherit;padding:6px 10px;background:white;color:#17586b;border:1px solid #9bb3c0;border-radius:4px}button{cursor:pointer}input{max-width:100%;width:320px}#tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0}i{display:inline-block;background:#157975;height:12px}i.alt{background:#b56d32}i.pred{background:#7496ae}td.bar{width:46%}ul,ol{padding-left:1.5em}li{margin-bottom:5px}
@page{size:A4;margin:15mm 13mm}@media print{*{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{font-size:10pt;max-width:none;padding:0}h1{font-size:22pt}h2{font-size:16pt;margin-top:18pt}h2,h3,summary{break-after:avoid}tr,aside{break-inside:avoid}nav,#tools,button{display:none}table{font-size:8.5pt}td,th{padding:4px;white-space:normal}.over{overflow:visible}.search{min-width:0}details{display:block}thead{display:table-header-group}#dict{break-before:page}}
</style><header><small>SEPSIS-LLM　 /　 临床研究方法与结果　 /　 2026.12.15</small>
<h1>疑似感染后 24 小时，哪些患者应优先复核？</h1>
<p>以随后 7 天院内死亡为结局，比较同等复核工作量下的结构化模型与病程文本联合模型。</p>
<aside><strong>判断　</strong>联合模型在 MIMIC-III 内部交叉验证中能较好地区分风险。固定复核 781 人时，名单覆盖 291 例死亡，漏掉 154 例。增加病程分析后仅净增 1 例，尚无稳定增益证据。当前可作为外部验证候选，临床应用仍需验证校准、真实工作量和患者获益。</aside>
<nav><a href="#study">研究人群</a><a href="#model">模型生成</a><a href="#demo">合成病例</a><a href="#performance">性能与校准</a><a href="#col">相关性与 VIF</a><a href="#shap">分组 SHAP</a><a href="#ams">跨库评估</a><a href="#dict">指标检索</a><button onclick="window.print()">打印完整报告</button></nav></header>
<h2 id="study">01　何时评分，纳入谁，如何定义死亡？</h2>
<p>研究对象为入住 ICU 的疑似感染成人。疑似感染采用诊疗行为配对确定，入组不要求病原学阳性、SOFA 升高或确诊脓毒症。研究以患者为单位，在一个时间点评分一次。</p>
''']
add=o.append
add(table('MIMIC-III 筛选步骤|剩余数量|筛选条件',[
('原始 ICU 入科','61,532','保留 MetaVision 系统记录后有 23,620 次。'),
('成人及时间完整','23,593','年龄达到 18 岁，时间和结局字段可用。'),
('首次给药','14,534','ICU 内首次有效静脉抗感染用药。'),
('配对培养','5,228','同次 ICU 内，血培养采样位于给药前 72 小时至给药后 24 小时。取首个合格采样，与给药两者中较早的时间记作 0 小时。'),
('事件均可见','5,084','给药、给药登记及采样均早于第 24 小时，配对间隔实际小于 24 小时，采样时间代表采样行为已可见。'),
('到达评分点','4,466','第 24 小时仍存活且未转出 ICU。'),
('每人首次合格','3,909 人','后续 7 天记录 445 例院内死亡，发生率 11.38%。')]))
add('''<p>模型只使用从第 0 小时起、早于第 24 小时的资料。结局窗为 <b>(24, 192] 小时</b>。1,317 人在结局窗结束前存活出院，计为未发生院内死亡。出院后死亡不在该结局范围内。</p>
<p class="note">首剂完成状态用于回顾性核查，1 人的首剂结束恰在评分点。检验更新时间也可能与临床可见时间不同，前瞻性验证时需复核。第 24 小时前死亡者不属于目标人群。</p>
<h2 id="model">02　从临床记录到复核名单</h2>
<h3>第一步　构建 137 项结构化输入</h3>
<p>年龄 1 项，生命体征摘要 10 项，41 类器官相关指标衍生 102 项特征，升压药、快速补液及静脉抗感染药分别 8、6、10 项。相同测量可以同时产生末段值、极值与变化量。器官功能演变由这些连续变量表示，模型未计算 SOFA 或 SOFA-2 总分。药后变化只描述记录中的时间关系。</p>
<p>在每个训练折内排除有效值不足 20 人或非众数值不足 10 人的字段。主分析中 137 项均通过五个外层训练折。此步骤检查数据量及变化程度，对高相关变量的处理另见第 05 节。<a href="#dict">逐项查看单位、时窗、筛查范围和去留</a>。</p>
<h3>第二步　拟合结构化风险</h3>
<p>按患者分层五折交叉验证，主划分种子为 2407。每轮以四折拟合、剩余一折评分。将各折的预测合并，每人仅保留一次折外预测。模型的三个概率按下表固定加权。</p>''')
add(table('组成|权重|实现与缺失处理',[
('直方图梯度提升树','45%','135 轮，模型直接处理缺失值。'),
('岭惩罚逻辑回归','30%','C = 0.004。按训练集第 1 和第 99 百分位截尾，中位数填补，增加缺失标志并标准化。'),
('极端随机树','25%','240 棵树。沿用截尾、填补与缺失标志处理，省去标准化。')]))
add('''<p>缺失和有值各至少 20 人时增加缺失标志。全样本共有 112 个此类标志，扩展后共 249 列。插补参数及标志选择均来自当前训练集。</p>
<h3>第三步　用规则与本地语言模型读取病程</h3>
<p>护理、医师、呼吸治疗和会诊记录须在评分前已记录并入库。共 1,655 人有合格病程 20,149 条。先按任务匹配文本并识别否定、既往史、定植、结果待报或治疗方向，再把筛选片段交给本地冻结的 DeepSeek-R1-Distill-Qwen-1.5B 做语义编码。</p>''')
add(table('任务|二元规则|有效向量人数 / 1,655|解释',[
('感染部位','14','1,313','保留至多两条部位证据，区分疑似、肯定及冲突表述。'),
('病原体','14','466','保留至多两条病原体证据，区分筛查、定植和待回报。'),
('治疗反应','18','1,502','保留至多三条片段，表示改善、持续、升级或混合变化。')]))
add('''<p>各任务可重叠。1,610 人至少有一个向量，392 人三项俱全。编码前过滤提及死亡、临终照护、出院或预后等的片段。每个任务均值池化为 1,536 维向量，按训练数据中心化并归一至单位长度，缺失语义任务置零。规则也按任务分组，用训练均值中心化，再逐人归一。规则命中次数和编码覆盖度都不能当作临床诊断准确率。</p>
<h3>第四步　学习病程对风险的修正</h3>
<p>在每个外层训练集中再作三折交叉验证，取得训练患者的折外结构化预测，避免拿拟合自己的分数学习修正。只用其中有病程者，固定结构化预测的对数优势，拟合带 L2 惩罚的附加逻辑回归，惩罚参数为 16，不另加截距。输入合计 46 个规则标志与 4,608 维语义向量。DeepSeek 负责文本表征，死亡风险由监督学习模型计算。</p>
<aside>联合风险 = logistic〔logit（结构化风险）＋规则修正＋语义修正〕<br>其中 logit(p) = ln[p / (1 − p)]，logistic(z) = 1 / (1 + e<sup>−z</sup>)。</aside>
<p>无合格病程的 2,254 人保留结构化概率。有病程但没有有效向量时仍可有规则修正。最终对全部折外概率从高到低排序，取人数的五分之一向下取整，共 781 个名额。若边界同分则均分剩余权重，主分析边界无并列。固定名额用于比较工作量，个体概率本身不能决定是否入选。</p>
<h2 id="demo">03　用一个合成病例核对计算</h2><p>虚构患者 65 岁，137 项中填写 36 项。下表两列时间均相对于疑似感染零点。末条记录在第 25 小时才入库，评分时不可用。</p>''')
add(table('记录时间|入库时间|合成英文病程|处理',[[a,b,esc(c),'可供筛选' if b<24 else '排除'] for a,b,c in t['notes']]))
add(fold('查看全部合成输入与编码片段',table('结构化字段|合成值',t['values'].items())+''.join('<p>'+esc(z).replace('\n','<br>')+'</p>' for z in t['actual_input_text'])+'触发规则<br><code>'+esc(' · '.join(t['rule_flags_set']))+'</code>'))
a=t['log_odds_adjustments']
add(table('任务|规则修正|向量修正',[[label,f"{a['rule_'+k]:+.4f}",f"{a['vector_'+k]:+.4f}"] for k,label in [('source','部位'),('pathogen','病原体'),('response','治疗反应')]]))
add(f'''<p>三个模型分别输出 {'、'.join(f'{x:.2%}' for x in t['component_probs'])}。加权后为 {t['structured']:.2%}。在对数优势尺度上，规则合计 +0.4163，语义合计 −0.1689。反变换后联合风险为 <b>{t['combined']:.2%}</b>。本例没有真实结局，仅用于复查运算。它无法模拟改变某种治疗后的因果效果。</p>''')
add('''<h2 id="performance">04　排序效果、死亡覆盖和概率校准</h2>
<p>3,909 人中发生 445 例院内死亡。所有方法使用相同的 781 个名额。覆盖率回答“死亡病例中有多少人进入名单”，阳性预测值回答“名单中有多少人随后死亡”。</p>''')
def result(x):
 return [f"{x['auroc']:.4f}",f"{x['ap']:.4f}",f"{x['brier']:.4f}",f"{x['TP'] if 'TP' in x else int(x['captured'])} / 445",int(x['missed']),pct(x['ppv'])]
add(table('模型|AUROC|平均精确率|Brier|死亡覆盖|漏掉|阳性预测值',[[label]+result(perf['groups']['all'][key]) for key,label in zip(['structured','rules','words','semantic','full','shuffled','without_source','without_pathogen','without_response'],['纯结构化','加文本规则','加规则与词频','仅加语义向量','<b>规则与语义联合</b>','打乱语义向量','去掉部位语义','去掉病原体语义','去掉治疗反应语义'])]))
add('''<p>联合模型 AUROC 为 0.8507（95% 区间 0.8309~0.8688），相对纯结构化模型变化 −0.0004（−0.0030~+0.0025）。加入文本后 34 人进入名单，另有 34 人离开，其中死亡分别为 5 例和 4 例。<b>净增 1 例，区间约 −5 至 +8 例。</b>四种划分的净变化分别为 +1、+2、+1 和 −2。配对重抽样 1,000 次并重新排序，未重新训练，区间未涵盖全部开发不确定性。</p>
<p>去掉单项语义向量时保留全部规则。主分析中，有病程者的复核人数从 312 变为 311 人，覆盖由 112/175 变为 113/175。无病程者的复核人数从 469 变为 470 人，均覆盖 178/270。另锁定有病程者的 312 个名额，仅在这 1,655 人内部重新排序，净增仍为 1 例。只加语义向量与结构化基线覆盖相同。尚无法把联合模型的净增归因于语言模型。</p>''')
add(table('联合模型|7 天院内死亡|无该结局|合计',[['入选复核','291','490','781'],['未入选','154','2,974','3,128'],['合计','445','3,464','3,909']]))
add('''<p>敏感度 291/445（65.4%），阳性预测值 291/781（37.3%），特异度 2,974/3,464（85.9%），阴性预测值 2,974/3,128（95.1%）。每覆盖一例死亡平均需要复核 2.68 人。490 名未发生该结局者仍可能有其他复核需要。</p>
<p>准确率为 3,265/3,909（83.5%），平衡准确率 75.6%。若全部判为无事件，准确率达 88.6%，死亡覆盖为零。因此应同时看覆盖率、工作量和校准。固定名单无法直接估算决策曲线净获益，也无法推算避免了多少死亡。</p>
<h3>联合模型的校准</h3>
<p>平均预测 11.14%，实际 11.38%。用结局对预测的 logit 作逻辑回归，联合估计截距 0.401 和斜率 1.229，理想值分别为 0 和 1。最高十分位平均预测 43.3%，实际 48.2%。总体均值接近，部分高风险组仍有低估。Brier 分数为概率误差平方的平均值，越低越好。恒用全体发生率预测时为 0.1009。</p>
<p class="note">按预测风险从低到高等分。浅蓝条表示预测，深绿条表示观察值。横轴 0 至 50%。</p>''')
def bar(value,cls=''):
 return f'<i class="{cls}" style="width:{value*200:.3f}%"></i>'
add(table('十分位|死亡 / 人数|预测|观察|预测与观察',[[i,f"{x['events']} / {x['n']}",pct(x['predicted']),pct(x['observed']),bar(x['predicted'],'pred')+'<br>'+bar(x['observed'])]for i,x in enumerate(d['combined']['calibration_bins'],1)]).replace('<td><i','<td class="bar"><i'))
add('''<h2 id="col">05　哪些输入重复，删掉以后怎样？</h2>
<p>原模型保留了高度相关的输入。例如乳酸末值和峰值在 2,481 人中 Spearman ρ 约为 0.846。描述性筛查时，每对字段至少 30 人同时有值，MIMIC-III 中 44 对满足 |ρ| ≥ 0.80。相关对可共享字段，44 对并不代表要删除 44 项。</p>
<p>事后精简分析改用共同有效人数至少 100 的标准。在每个训练集内按有值人数从多到少排序，同数按原字段顺序。若与已保留列的 |ρ| ≥ 0.80，舍弃当前列并记录相关性最强的参照列。外层五折分别保留 102、101、102、101、101 项，内层同样重新筛选。全样本拟合保留 101 项。<a href="#dict">检索逐项去留依据</a>。</p>''')
add(table('MIMIC-III 全样本|列数|矩阵秩|VIF ≥ 5|VIF ≥ 10|无穷大|最大有限值',[[name]+[d[k][t] for t in ['n','rank','ge5','ge10','infinite']]+[vf(str(d[k]['max_finite']))] for k,name in zip(['original_vif','selected_vif','full_design_vif','reduced_design_vif'],['原始输入','精简输入','原始含缺失标志','精简含缺失标志'])]))
add('''<p>VIF = 1 / (1 − R²)，反映每列由其余列线性解释的程度。基于插补、截尾与标准化后的设计矩阵计算，达到阈值的数量含无穷大。缺失标志之间仍存在精确线性依赖，个别系数难作独立解释。VIF 只诊断线性冗余，无法衡量树模型或语义向量的临床价值。</p>''')
add(table('同一主划分|AUROC|平均精确率|Brier|死亡覆盖|漏掉|阳性预测值',[[name]+result(d[k]) for k,name in zip(['original','pruned','combined','pruned_combined'],['原结构化','精简结构化','原联合','精简联合'])]))
add('''<p>精简结构化模型的 AUROC 略升，但覆盖减少 2 例。精简联合模型少覆盖 3 例。保留原模型作为主比较，精简结果作为敏感性分析。预先确定精简规则并在新队列验证后，才能判断简化是否值得。</p>
<h2 id="shap">06　模型主要依赖哪些信息？</h2>
<p>在原联合模型的 3,909 个折外预测上计算分组贡献。每折随机抽取 32 名训练患者作为背景，每位待解释者对每个背景使用随机顺序及反序，共 64 条路径。相关输入按临床主题成组替换，每次重新处理缺失和计算预测。结构化部分为近似的干预式分组 SHAP。文本的六个加性项相对于无病程直接计算。</p>
<p class="note">按平均绝对贡献排序。绿色为结构化，棕色为文本。横轴 0 到 0.50，单位为对数优势，不能解释为死亡概率增加的百分点。</p>''')
labels='年龄 循环与血压 氧合与呼吸 体温及白细胞 意识与GCS 肾功能及尿量 乳酸 酸碱平衡 血液及凝血 肝功能及白蛋白 代谢 升压药 快速补液 抗感染药 部位规则 病原体规则 治疗反应规则 部位语义 病原体语义 治疗反应语义'.split()
names=dict(zip(sh['dimensions'],labels))
members={f:names[k] for k,fs in sh['structured_groups'].items() for f in fs}
add(table('信息组|维度|全体平均绝对贡献|贡献大小',[[names[k],sh['dimensions'][k],f"{z['mean_abs']:.4f}",bar(z['mean_abs'],'' if k in sh['structured_groups'] else 'alt')]for k,z in sorted(sh['all_patients'].items(),key=lambda v:-v[1]['mean_abs'])]).replace('<td><i','<td class="bar"><i'))
add('''<p>在 1,655 名有病程者中，先逐人合并三项再计算平均绝对贡献，规则为 0.1615，语义为 0.0861。分组值与背景合计还原预测的最大误差为 1.33 × 10⁻¹⁵。分组大小、背景选择和不常见的变量组合会影响排序。解释模型使用了哪些信息，并不能说明治疗因果效应或增加某项输入必能改善预测。</p>
<h2 id="ams">07　AmsterdamUMCdb 能验证什么？</h2>
<p>23,106 次入科中，16,451 次为时间有效的成人纯 ICU 入科。13,999 次有注射抗感染记录，过滤预防性用药等后 5,492 次合格。988 次可配对血培养申请，880 次两事件早于评分，811 次在第 24 小时仍在科，最终每人首次合格共 792 人。此处采用申请时间，未确认实际采样。用年龄段中点，80 岁以上组取 85 岁。</p>
<p>用全体 MIMIC-III 患者拟合并冻结后迁移。137 项中 133 项有记录，缺少三项 INR 特征和去甲肾上腺素速率。缺乏适配的临床病程，全部回到结构化评分。随访采用随后 7 天 ICU 以死亡状态出科这一代理结局，转出后的院内死亡不能完整获取。</p>''')
add(table('Amsterdam 代理结局|AUROC|复核|覆盖|漏掉|阳性预测值',[[n,f"{d[k]['auroc']:.4f}",'158 / 792','72 / 130','58','72 / 158'] for k,n in [('ams_proxy','原结构化'),('pruned_ams','精简结构化')]]))
add('''<p>原结构化模型的覆盖率为 55.4%，阳性预测值 45.6%。平均预测 13.4%，观察到 16.4% 的代理结局。去除日期缺失或死亡日期不晚于评分日期的 26 人后，重新排序复核 153/766 人，覆盖 57/104 例。该排除依赖结局，可能引入偏倚。去除三项乳酸特征后在 MIMIC-III 重训，在原 792 人中同样复核 158 人，覆盖从 72 降至 63，提示乳酸值得进一步验证。</p>
<aside><b>下一步请延世团队复核</b>　先核对本地采样、给药、入库和院内死亡时钟，固定模型与复核比例。用双人盲审评估本地语言中感染部位、病原体、治疗反应的提取正确性。分别报告无病程与有病程组，再配对比较两模型在相同名额下新增、移出和遗漏死亡人数，同时报告校准及临床复核耗时。先在院内静默运行，仅共享汇总结果。</aside>
<p class="note">两库均有既往探索。上述结果无法替代未参与开发的同结局外部验证。旧版 AUROC 0.724 与 521 个复核名额属于不同研究，不与本轮结果合并。</p>''')
add('''<h2 id="dict">08　逐项检索输入、缺失标志和文本规则</h2><p>以下为全样本描述。原模型全部 137 项在主划分 5 折均保留。精简列给出全样本去留、触发删除的参照列及共同有值人数，另标注五折中实际保留次数。P 表示 MIMIC-III 3,909 人，A 表示 Amsterdam 792 人。范围为数据清洗界限，含两端，不能用于诊断。</p>
<div id="tools"><input type="search" id="q" aria-label="检索词典" placeholder="输入乳酸、GCS、病原体或剔除"><button id="clear">清空</button><button id="open">展开全部</button><button id="close">全部收起</button><small id="counter" role="status"></small></div><div id="lex">''')
vmap={f:vf(o)+' → '+vf(z) for f,o,z,_,_ in v}
for key in dict.fromkeys(a[0] for a in s):
 sub=[a for a in s if a[0]==key]
 rr=[]
 for module,field,f,method,unit,limit,m,ams,src,nmod,nfold,flag in sub:
  de=d['deleted'].get(f)
  desc='保留' if not de else f'''<b>剔除</b><br><code>{de['with_field']}</code><br>ρ = {de['rho']:.3f}，n = {de['n']}'''
  desc+=f"<br>五折留 {sum(f not in zz for zz in d['fold_exclusions'])} 次"
  rr.append([f'{esc(field)}<br><code>{f}</code><br><small>{members[f]}</small>',esc(method)+'<br><small>'+esc(unit)+' '+esc(limit)+'</small>',f'P {m}<br>A {ams}<br>缺失标志 {flag}',vmap[f],desc])
 add(fold(f'{key}　{len(set(z[1] for z in sub))} 类 · {len(sub)} 项',table('名称及分组|计算方法、单位和范围|有值人数|VIF 原 → 精简|精简处理',rr,True)))
for key in dict.fromkeys(a[0] for a in r):
 sub=[a for a in r if a[0]==key]
 add(fold(f'文本规则　{key} · {len(sub)} 项',table('任务|标志含义|代码|命中 / 有病程|比例',[[k,m,'<code>'+f+'</code>',n+' / '+b,pct(int(n)/int(b))]for k,m,f,n,b in sub],True)))
add(fold('加入缺失标志后的设计矩阵　249 列 VIF',table('代码字段|原设计|精简设计',[['<code>'+f+'</code>',vf(a),vf(b)] for f,_,_,a,b in v],True)))
add('''</div><p class="note">“—”表示该列未纳入相应设计。词典检索包括设计矩阵中重复列出的字段。规则可同时命中，人数不能相加。</p>
<footer><hr><small>研究记录　MIMIC-III MetaVision 与 AmsterdamUMCdb　｜　数据依据为同版研究包的结构化与文本词典、performance、diagnostics、vif、grouped_shap、synthetic_trace 与跨库结果。文中仅展示汇总值及虚构示例。仅供科研讨论。</small></footer>
<script>
const el=id=>document.getElementById(id),ds=[...document.querySelectorAll('details')],dd=[...document.querySelectorAll('#lex details')],q=el('q');
function filter(){
const word=q.value.trim().toLowerCase(); let n=0;
dd.forEach(d=>{
let any=false,hit=d.querySelector('summary').textContent.toLowerCase().includes(word);
d.querySelectorAll('tbody tr').forEach(tr=>{tr.hidden=!hit&&!tr.textContent.toLowerCase().includes(word);if(!tr.hidden){any=true;n++}});
d.hidden=!any;d.open=any&&!!word});
el('counter').textContent=word?'找到 '+n+' 行':'';
}
q.oninput=filter;el('clear').onclick=()=>{q.value='';filter()};el('open').onclick=()=>dd.forEach(d=>d.open=true);el('close').onclick=()=>dd.forEach(d=>d.open=false);
let prev='',opened=[];window.addEventListener('beforeprint',()=>{prev=q.value;opened=ds.map(d=>d.open);q.value='';filter();ds.forEach(d=>d.open=true)});
window.addEventListener('afterprint',()=>{q.value=prev;filter();ds.forEach((d,i)=>d.open=opened[i])});
</script></html>''')
panel=(root.parent/'curve_panel.html').read_text().replace('/*CURVE_DATA*/null',json.dumps(j('curves'),separators=(',',':'),allow_nan=False))
out.write_text(''.join(o).replace('<h2 id="col">',panel+'<h2 id="col">').replace('<a href="#col">','<a href="#curves">决策曲线</a><a href="#col">'))
print(out,out.stat().st_size)

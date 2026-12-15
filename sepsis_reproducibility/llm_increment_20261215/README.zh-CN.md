# 疑似感染后 24 小时的死亡风险排序

2026 年 12 月 15 日。离线研究包。打开「研究简报.html」可阅读四节报告。所有个体数据、模型缓存、训练参数与模型权重均留在本地，不随包分发。未对患者发出警报。

## 先看哪些文件

- results/comparison.csv 列出所有划分、模型、复核量的事件数和分母。主划分为 2407，all 为 3,909 人，fixed_notes 为 1,655 名有病程者，后者在主划分中锁定 312 个复核名额。fixed_notes 不与 all 相加。structured 是纯结构化模型，full 加入规则及语义向量，words 加入规则及词频，semantic 只加入语义向量，shuffled 打乱同任务有效向量。without_ 开头的方案仅移除对应语义块。
- results/feature_coverage.csv 列出 137 项结构化输入、来源和非缺失人数。物理范围和原始字典见 previous/results/organs.json 和 response.json。Amsterdam 的项目、单位换算、测量范围、配对规则分别见 amsterdam/derive.py、previous/organs.py 和 amsterdam/neuro.py。None 是原 CSV 的无单位字面标记，仅对已识别的监护仪血氧、呼吸频率、血液 pH 项按项目语义和数值范围解释。禁止将凝血酶原时间直接作为 INR。仅将同次、同一毫秒、有明确动脉来源的血气用于动脉指标。
- PLAN.md 与 AMSTERDAM_PLAN.md 是本地比较方案，未在注册平台预注册。前期研究和初步结果已经存在。results/performance.json 给出主分析及消融，results/baseline.json 对照上一轮 F 与纯结构化。旧 F 的 292 例中相对基线净增 2 例全部来自无病程组。previous 目录为前期依赖与参考，不能把其中的旧结果当成本轮主模型。
- results/ams_flow.json、ams_drugs.json、ams_enrolled_stream.json、ams_text.json、ams_alignment.json 分别是纳排、治疗、数值流、文本及映射检查。ams_results.json 为原模型跨库评分。posthoc.json 为重训无乳酸对照及日期敏感性检查。mimic_icu_sensitivity.json 使用既有名单复核相近的 ICU 出科结局。两库均有历史探索，训练、选择和抽样的不确定性不能由所给区间完全反映。
- 早期 0.724 和 521 人名单属于另一版研究。此处评估新模型，Amsterdam 的 158 是 792 人中的复核人数，与先前 48 小时分析的 158 个可比较病例无关。本包没有对 MIMIC-IV、eICU、瑞金或延世作新结论。

## 方法与限制

MIMIC-III 的入组要求首次有效静脉抗感染给药、血培养标本和药物登记在评分前，药物完成状态用于回顾性筛查。首剂结束时刻复核显示 3,908 次早于评分点，1 次恰在评分点。状态可见性仍需前瞻性核对。Amsterdam 使用本次 IC 内的注射类抗感染事件与血培养申请。预防用药过滤、混合单元排除、年龄分组和药物时间均为适配。不能把申请当成采样或病原体阳性，也不能把转出 ICU 后的死亡当成已完整随访。除状态时间外，数值结果最后更新时间仍只是可见时间的代理。

模型按前 24 小时数据计算一次。连续特征通过训练数据筛掉非缺失少于 20 或非众数少于 10 的列。直方图提升树直接处理缺失，逻辑回归和极端随机树按训练中位数填补、按训练分位数截尾并加入符合条件的缺失指示，逻辑回归再做标准化。三者概率按 0.45、0.30、0.25 加权。模型无 SOFA 总分输入。病程按部位、病原体与治疗反应分别取片段，规则辨别否定、既往史、定植、待回报、变化方向等。DeepSeek 的均值池化表征按任务分别中心化并单位化，和规则共同对结构化对数优势作岭惩罚修正。极少数有病程但无有效向量的患者可有规则修正。无合格病程时完全保留原概率。虚构样例仅检查规则回归，不能作为病原学真值或 LLM 临床准确率。

主要评估使用折外预测合并后的固定名单。分数相同时按剩余名额均分权重。本轮主要排名界点无并列。MIMIC 是开发阶段内部交叉验证。迁移时在全体 MIMIC 上估计冻结系数，Amsterdam 未参与拟合与校准。因目标不同，Amsterdam 的平均精确率、Brier 及分层事件率仅描述代理结局。复核名单不等同于每日报警阈值，不能据此推断死亡可避免、风险提前识别的时长或实际净获益。

## 本地重放

需要授权的 MIMIC-III MetaVision CSV（与本次相同的英文小写文件名布局）、AmsterdamUMCdb 旧版 CSV 和双层 numericitems.zip、Python 3.12、C 编译器及 requirements.txt 中的包。GGUF 必须与 results/encode.json 的权重 SHA-256 一致，原运行采用本地 Metal 后端。请提供新建的私有输出路径及绝对路径参数，路径不要放在本包内。

```bash
PYTHON=/absolute/path/to/python bash reproduce.sh /absolute/path/mimic-iii /absolute/path/AmsterdamUBD /absolute/path/new_research_run /absolute/path/model.gguf
```

原始数值流由 stream.py 逐块解压，project.c 在本地截取入组患者的 24 小时测量，校验内外 CRC。原始 CSV 共 977,625,612 条记录，筛后 329,021 条进入进一步时间与项目检查。每次复跑须使用新目录。脚本从本次原始布局重建结果，对患者数和字段有一致性断言，不能在不同中心直接套用这些样本量断言。replay_baseline.py 是不依赖上一版逐人评分的重放入口。baseline.py 的历史对照分支另需上一版私有文件，重放主结果无需运行此分支。frozen.py 拟合本地模型并重放主划分，score.py 只加载本次自行生成的本地模型。不要载入陌生 pickle。tables.py 从本包的汇总结果及私有体征数据生成当前两张表。研究简报为本次结果快照。

本次按模块运行并复核排序、重抽样、冻结评分与患者计数。再次独立计算了四种结构化划分，最大数值差见 results/replay.json。新整理的 reproduce.sh 已通过语法检查，未另从头串行执行整份脚本。对新来源应先核实小时级标本申请、给药与存储、检验发布、出科及死亡时间。真实病程需要在原机构内完成双人盲审，预先固定语言适配、工作量与比较规则，先验证抽取质量，再验证相对结构化模型的增益。

## 字段资料

[AmsterdamUMCdb 数据字典](https://github.com/AmsterdamUMC/AmsterdamUMCdb/wiki)　[用药筛查参考](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0304133)　[MIMIC-III 数据表](https://mimic.mit.edu/docs/iii/tables/)　[实验室单位换算表](https://pmc.ncbi.nlm.nih.gov/articles/PMC7167523/pdf/#page=15)

## 本次补充分析与演示

[合成病例路演](https://ccmzhangrui.github.io/sepsis-llm/twin-24h/) · [详细中文报告](report.zh.html) · [137 项指标定义](results/structured_zh.csv) · [46 项文本规则](results/rules_zh.csv) · [VIF](results/vif.csv) · [分组贡献](results/grouped_shap.json) · [去重及准确性](results/diagnostics.json)

原分析不按相关性删项。每个训练折只要求有效值至少 20 个、其中不同于众数的至少 10 个，四轮五折均保留 137 项。事后分析在各训练折内独立去重。全样本 101 项用于展示清单，实际五个外层折保留 102、101、102、101、101 项。仅数值列 VIF ≥10 的从 38 项降到 1 项。包含缺失标志后从 125/249 降为 61/185。共线性依然存在。分组 SHAP 和文本校正项均按对数优势报告。

固定复核 781 人，原联合模型命中 291/445，去重版本 288/445，差异区间跨零。原版用于演示和主报告。相对纯结构化模型净多 1 例，未证实文本增益。准确率 83.53%，若全判阴性则为 88.62%，但会遗漏全部死亡。此处为研究性复核名单，没有临床阈值。

[英文说明](README.md) 末尾提供演示生成命令。公开演示只用六个虚构病例的预计算组合。本机版另含拟合参数，不得公开托管。动态输入病程仅限回环服务和虚构英文记录。两版均只做单时点评分，不模拟治疗效果。

## ROC、校准与决策曲线

[曲线数据](results/curves.json)来自同一批 3,909 人的折外预测。中文报告及演示页可调节假设复核阈值。以风险 ≥20% 为例，联合模型会选 641 人，覆盖 262 例死亡。结构化模型选 634 人，覆盖 261 例。每百人净获益之差为 −0.013（逐点 95% 区间 −0.147 至 0.128）。该计算与排名前 781 人属于两种不同策略。5% 至 30% 为事后探索范围，共 26 个阈值。使用 2,000 次患者配对重抽样，保持折外预测不变。未推荐临床阈值。

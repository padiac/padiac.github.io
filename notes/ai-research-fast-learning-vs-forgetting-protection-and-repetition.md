**是相关但不同的两个问题, 外加一个两者交叉, 至今没界定清楚的第三个问题.** "学得快" (少样本, 一次学会, 元学习) 和"不遗忘" (持续学习) 各自都是成熟方向, 有专门的基准和几百篇论文. 真正难的是交叉处: 只见一两次就把新知识写进长期记忆, 而且不破坏旧知识. 这件事人脑做得到, 模型目前做不到, 也没有公认的定义和基准.

**你的猜想大方向是对的, 但不完整.** 人脑里确实有"保护": 学习形成的突触会被长期保留, 突触本身会限制邻近突触的改变, 新记忆先存在海马体, 再慢慢通过回放 (类似反复复习) 搬进皮层. 模型里最早的一批持续学习方法 (EWC, SI) 就是照这个思路做的. 不完整的地方有三点: 保护和学新天然矛盾, 保护过度会学不动; 人能一次记住靠的是另一个快速通道, 不是靠重复慢慢改; 重复的方式比次数更重要, 要间隔, 要和旧知识混在一起, 要主动回忆, 只反复背新东西不复习旧的照样会忘.

调研日期: 2026-12-04.

## 三个问题的关系

| 问题 | 问的是什么 | 典型设定 | 成熟度 |
| --- | --- | --- | --- |
| 学习效率 (少样本, 一次学会) | 见几个例子就能学会 | 每个新任务只有 1–5 个样本, 任务之间不讲先后 | 成熟: Omniglot, 元学习, 上下文学习 |
| 持续学习 | 一个接一个学新任务, 旧的不忘 | 每个新任务数据充足, 只考核遗忘 | 成熟: EWC, 回放, 参数隔离等五大类 |
| 交叉: 一次写入且长期不忘 | 见一两次就记进权重, 几个月后还在, 不伤旧知识 | 没有统一设定 | 未界定, 基本没解决 |

两者为什么会纠缠: 样本越少, 每个样本就要把权重改得越多, 改得越多越容易冲掉旧知识. 这就是**稳定性-可塑性两难**, [Wang 等的持续学习综述](https://arxiv.org/abs/2302.00487v2)把它列为这个领域的核心矛盾. 人脑的解法是把"快记"和"慢存"交给两个系统, 而大多数模型只有一套权重.

## 学习效率: 少样本与一次学会

**人能从一个例子学会一个概念.** [Lake, Salakhutdinov, Tenenbaum (2015, Science)](https://cbmm.mit.edu/publications/human-level-concept-learning-through-probabilistic-program-induction)在手写字符上用贝叶斯程序学习做到了人类水平的一次分类, 当时胜过深度学习方法. 它靠的是很强的先验 (笔画怎么组成字), 不是靠数据量.

**元学习把"学得快"本身当作学习目标.** [MAML (Finn 等, 2017)](https://arxiv.org/abs/1703.03400v3)训练一个初始参数, 使得在新任务上用几个样本, 走几步梯度就能学好, 覆盖少样本分类, 回归和强化学习. 大模型的上下文学习 (GPT-3, 2020) 是同一思想的极端版本: 提示里给几个例子就能做新任务, 但学到的东西不进权重, 对话结束就没了.

**大模型把知识写进权重的效率很低.** [Allen-Zhu 和 Li 的 Physics of LMs 3.3](https://ar5iv.labs.arxiv.org/html/2404.05405) 测得: 每条知识在训练中出现约 1000 次, 模型才能达到每参数 2 比特的存储上限; 只出现 100 次时降到每参数 1 比特. [同系列 3.1](https://arxiv.org/abs/2309.14316v3) 还发现, 同一条知识必须以多种改写形式出现, 模型才能在问答里取用, 只背原文时取用准确率可以是 0%. [Gekhman 等 (2024)](https://arxiv.org/abs/2405.05904)发现, 微调时含新知识的样本比已知知识学得慢得多, 学进去之后幻觉还会随之增加.

这三条说明: 大模型"学得快"只发生在上下文里; 要真正记住, 仍然靠大量, 多样的重复.

## 持续学习: 学新不忘旧

**问题由来.** McCloskey 和 Cohen (1989) 最早描述"灾难性干扰": 神经网络按顺序学两件事, 学第二件时会把第一件几乎全部冲掉. McClelland, McNaughton, O'Reilly (1995) 的互补学习系统理论正是为了解释人脑为什么没有这个问题.

**方法分几大类.** [Wang 等的综述](https://arxiv.org/abs/2302.00487v2)把方法归为正则化 (限制重要参数的改动, 如 EWC, SI), 回放 (复习旧数据或生成的旧样本), 结构 (给新任务分新参数), 优化和表征几类. 下面"模型方面的对应"一节逐一对照.

**规模本身能减少遗忘.** [Ramasesh 等 (2022, ICLR)](https://research.google/pubs/effect-of-scale-on-catastrophic-forgetting-in-neural-networks/)发现, 预训练的 ResNet 和 Transformer 比从零训练的明显更抗遗忘, 模型越大, 预训练数据越多越明显. 他们给出的初步解释是: 规模越大, 不同类别的内部表征越接近正交, 彼此干扰越少.

**另一面是"学不动".** [Dohare, Sutton 等 (2024, Nature)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828)在 2000 个依次出现的 ImageNet 二分类任务上发现, 标准深度网络先变好, 后变差, 最后学新任务的能力跌到线性网络的水平, 他们称之为"可塑性丧失". 解决办法是"持续反向传播": 以极低速率 (CIFAR-100 实验中每次更新 10⁻⁵ 的比例) 随机重置不常用的神经元. 这说明持续学习有两个失败方向: 忘掉旧的, 或者学不进新的.

## 检验猜想: 人脑方面的证据

**突触层面确实有"保护".** [Yang, Pan, Gan (2009, Nature)](https://www.nature.com/articles/nature08577)在小鼠皮层里长期追踪树突棘: 新经历诱发的新棘中有一小部分被保留下来, 可以伴随动物一生, 与长期记忆对应. [Hayashi-Takagi 等 (2015, Nature)](https://ui.adsabs.harvard.edu/abs/2015Natur.525..333H)给运动学习中刚被增强的树突棘打上光敏标记, 再用光让它们缩小, 学到的动作就被抹掉; 同一区域另一项运动任务的记忆不受影响. 也就是说, 记忆确实存在少数被保护的突触上.

**突触会限制自己和邻居改变的程度, 这叫元可塑性.** 元可塑性指过去的活动会改变突触以后发生增强或减弱的难易 (Abraham 和 Bear, 1996). [Nature Reviews Neuroscience 的综述](https://www.nature.com/articles/nrn2356)列举了一个例子: 齿状回里一个突触发生增强后, 邻近突触的增强会被抑制两天以上. 综述还指出, 元可塑性能防止突触饱和, 多状态模型能保护旧记忆不被新学习覆盖. 这和你说的"神经元不能一夜之间大规模重构"相当接近.

**一个突触内部有多个时间尺度.** [Benna 和 Fusi (2016, Nature Neuroscience)](https://science.fas.columbia.edu/news/mathematical-model-sheds-light-on-how-the-brain-makes-new-memories-while-preserving-the-old)的模型把一个突触看成几个相互连通, 变化快慢不同的"容器": 新信息先进快容器, 再慢慢流向慢容器. 加入容器之间的交流后, 存储容量大幅提高.

**系统层面: 海马体快学, 皮层慢学.** 互补学习系统理论及其 [2016 年更新版 (Kumaran, Hassabis, McClelland)](https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf)认为: 皮层把知识存在连接权重里, 学得慢, 因为快速改动会造成灾难性干扰; 海马体快速存下单次经历, 并把相似经历分开编码 (模式分离). 之后在休息和睡眠中, 海马体反复重放这些经历, 与旧经历交错着"教"给皮层.

**回放是因果性的.** Wilson 和 McNaughton (1994) 发现大鼠睡眠时海马体会重放白天走迷宫时的神经活动序列. [Girardeau 等 (2009, Nature Neuroscience)](https://doi.org/10.1038/nn.2384)在训练后的巩固期选择性压掉海马体的尖波涟漪 (回放发生的时刻), 大鼠的空间记忆就变差.

**一次就能记住, 靠的是快速通道.** [Bittner 等 (2017, Science)](https://www.pubmed.gov/28883072/)发现一种"行为时间尺度突触可塑性": 海马体 CA1 神经元的一次平台电位, 能把前后几秒内的输入都增强, 在活体中一次经过就能形成新的位置野. 这不是靠重复慢慢累积的赫布学习.

**旧知识越成体系, 新知识巩固越快.** [Tse 等 (2007, Science)](https://pubmed.ncbi.nlm.nih.gov/17412951/)先让大鼠用 6 周学会 6 组"气味-位置"对应, 建立起一个"图式". 之后大鼠一次就能学会新的对应, 并记住至少 2 周. [同期评论](https://pmc.ncbi.nlm.nih.gov/articles/PMC2271071)介绍: 学完 3 小时就切除海马体, 新记忆消失; 48 小时后再切除, 记忆完好. 也就是说, 能挂在已有结构上的新知识, 两天内就能脱离海马体存进皮层, 而不是常说的几周到几年.

**重复的方式比次数重要.** [Cepeda 等 (2006) 的元分析](https://pubmed.ncbi.nlm.nih.gov/16719566/)汇总了 184 篇文章, 317 个实验, 839 项测量, 确认分散学习好于集中学习, 最佳间隔随要保持的时间变长. [Cepeda 等 (2008)](https://pubmed.ncbi.nlm.nih.gov/19076480/)用 1350 多名被试测得: 想记 1 周, 最佳间隔约为 1 周的 20–40%; 想记 1 年, 约为 1 年的 5–10%. [Roediger 和 Karpicke (2006)](https://pubmed.ncbi.nlm.nih.gov/16507066/)发现, 5 分钟后测, 反复阅读更好; 2 天和 1 周后测, 反复自测明显更好. 所以"反复背诵一篇文章"有效, 但隔开背, 合上书回忆, 比连续读十遍有效得多.

## 模型方面的对应方法

| 人脑机制 | 模型方法 | 效果 | 局限 |
| --- | --- | --- | --- |
| 重要突触被保护 | [EWC (Kirkpatrick 等, 2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101), [SI (Zenke 等, 2017)](https://arxiv.org/abs/1703.04200v3) | 一个网络依次学会 10 个 Atari 游戏, 普通训练只能留住 1 个 | 分数不及每个游戏单独训练; 容量用满后比普通训练还差 |
| 少改, 低秩地改 | [LoRA (Biderman 等, 2024)](https://arxiv.org/abs/2405.09673) | 在代码和数学上忘得比全量微调少 | 学得也少; 全量微调的权重改动秩是 LoRA 的 10–100 倍 |
| 只改少数被选中的突触 | [稀疏记忆微调 (Lin 等, 2025)](https://arxiv.org/abs/2510.15103v1) | 学同样多的新事实, NaturalQuestions 上只掉 11%, 全量微调掉 89%, LoRA 掉 71% | 需要带记忆层的模型; 只测了问答 |
| 海马体回放 | 经验回放, 生成式回放, [脑启发回放 (van de Ven 等, 2020)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7426273/) | 回放内部表征而不存原始数据, 在无存储方法里最好 | 离同时训练全部数据仍有明显差距 |
| 交错复习旧知识 | [持续预训练: 学习率重新升温再衰减 + 回放旧数据 (Ibrahim 等, 2024)](https://arxiv.org/abs/2403.08763) | 405M 和 10B 模型上追平用全部数据重训 | 要保留旧数据, 成本仍高 |
| 海马体式快速存储 | [记忆层 (Berges 等, 2024)](https://arxiv.org/html/2412.09764v2) | 最多 1280 亿记忆参数; 1.3B 模型 NaturalQuestions 从 7.76 升到 20.78 | 主要提升事实类任务; 本身不是持续学习方法 |
| 快权重, 多时间尺度 | [TTT 层 (Sun 等, 2024)](https://arxiv.org/abs/2407.04620), [Titans (2025)](https://arxiv.org/abs/2501.00663), [嵌套学习 / HOPE (Google, 2025)](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning) | 推理时边读边更新一个小模型; Titans 称可用到 200 万以上的上下文 | 主要在长上下文里评估; HOPE 博客未给具体数字 |
| 神经调制控制可塑性 | [ANML (Beaulieu 等, 2020)](https://arxiv.org/abs/2002.09571v2) | 元学习一个门控网络, 依次学会多达 600 个类别 | 只在小规模图像分类上验证 |
| 改动不偏离原有分布 | [RL's Razor (Shenfeld 等, 2025)](https://arxiv.org/abs/2509.04259) | 强化学习和监督微调新任务成绩相近, 但强化学习忘得少; 遗忘量由与原模型的 KL 距离预测 | 解释了现象, 不是完整方法 |
| 防止"学不动" | [持续反向传播 (Dohare 等, 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828) | 在 2000 个任务上保持可塑性 | 只针对可塑性丧失, 不管遗忘 |

EWC 的做法最接近你的猜想. 学新任务 B 时, 在损失里加一项, 把每个参数拉回学完任务 A 时的值, 拉力大小由该参数对 A 的重要性 (费舍尔信息 F) 决定:

$$
L(\theta) = L_B(\theta) + \sum_i \frac{\lambda}{2} F_i \left(\theta_i - \theta^{*}_{A,i}\right)^2
$$

论文里还有一个对照: 如果对所有参数施加同样大小的约束, 旧任务保住了, 新任务却学不进去. 保护必须有选择.

**模型里也有"复习效应".** [Yang, Jones, Mozer, Ren (2024, NeurIPS)](https://arxiv.org/html/2403.09613v2)让 Pythia 模型 (1.6 亿到 28 亿参数) 按固定顺序反复学一组新闻文档, 每篇学 10 步, 整组循环 5 遍. 模型在再次见到某篇文档之前, 对它的损失就开始回升; 10 亿参数模型在第二轮回到第一篇之前, 已找回一半以上先前遗忘的部分. 随机打乱顺序没有这个现象, 模型越大越明显. 这是目前和"反复背诵"最贴近的实验.

## 猜想哪里对, 哪里不完整

**对的部分.**

1. 不遗忘需要约束. 人脑在突触, 元可塑性, 系统三个层面都有限制改动的机制; 模型里不加约束直接训练就会灾难性遗忘.
2. 改动是渐进的. 新记忆在海马体和皮层之间要经过几小时到几天乃至更久的巩固; 模型里稀疏更新, 低秩更新, 靠近原模型的更新都忘得少.
3. 重复有用. 睡眠回放是大脑自己做的重复; 模型里回放旧数据是目前最可靠的防遗忘手段, 循环重复训练还会出现提前恢复.

**不完整的部分.**

1. **保护和学新是一对矛盾.** 统一的强约束会让新东西学不进去 (EWC 的对照实验), 长期只学不"放"还会可塑性丧失 (Dohare 等). 关键是选择性: 护住重要的, 放开不重要的, 必要时还要主动重置一部分.
2. **一次记住不是靠约束下的重复.** 人第一次就能记住, 靠海马体的快速可塑性和模式分离, 把新经历单独存起来, 不去动皮层的权重. 重复和回放是之后把它搬进慢系统的过程. 只有"约束 + 重复"能做到不忘, 做不到一两次就会.
3. **重复的对象要包括旧知识.** 互补学习系统的核心是交错: 回放新经历时混着旧经历. 只反复背新文章, 从不复习旧的, 人和模型都会忘旧的.
4. **旧知识本身就是一种保护.** 已有图式时, 新知识两天就能巩固 (Tse 等); 模型越大, 预训练越充分, 表征越正交, 越不互相干扰 (Ramasesh 等). 保护不只来自限制, 也来自结构好.
5. **重复的节奏很重要.** 间隔, 主动回忆比集中重复效果好得多. 这点在模型里研究得很少, 提前恢复实验只是开了个头.

## 大模型离这套机制还差多远

| 方向 | 做到了什么 | 还差什么 |
| --- | --- | --- |
| 上下文学习 | 一次就会, 不伤旧知识 | 不进权重, 对话结束就丢 |
| 微调写入新事实 | 能写进权重 | 要上百上千次, 多种改写; 新知识学得慢, 还会增加幻觉 |
| 知识编辑 (ROME, MEMIT, 2022) | 一次编辑写入一条事实 | [连续编辑先逐渐遗忘, 再突然崩溃 (Gupta 等, 2024)](https://arxiv.org/abs/2401.07453) |
| 持续预训练 | 学习率重新升温 + 回放能追平重训 | 要保留旧数据, 按月更新成本高 |
| LoRA 等参数高效方法 | 忘得少 | 学得也少 |
| 记忆层 + 稀疏更新 | 最像"海马体"的路线, 遗忘降到 11% | 2025 年的初步结果, 只测了事实问答 |
| 测试时训练 (TTT, Titans, HOPE) | 推理时更新快权重 | 主要验证长上下文, 还没证明跨会话长期保留 |
| 强化学习后训练 | 比监督微调忘得少 | 只在有奖励信号的任务上可用 |

**还没界定清楚的事.**

- 没有一个公认基准, 考核"见一两次, 几个月后还记得, 旧能力不受损". 现有持续学习基准大多给每个任务充足数据.
- 什么时候巩固, 巩固什么没有答案. 人脑有睡眠和情绪, 新奇度带来的优先级, 模型里的对应物 (离线回放, 按惊奇度选样本) 还很零散.
- 存进记忆模块的事实能否像权重里的知识一样参与推理, 还缺证据. Allen-Zhu 的结果提示, 存住和能用是两回事.
- 怎样把间隔重复, 主动回忆这些人类学习规律系统地搬到模型训练里, 研究很少.

## 值得读的 5 篇

1. [Kumaran, Hassabis, McClelland (2016) 互补学习系统更新版](https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf): 人脑快慢两套系统的总纲, 也讲了对 AI 的启示.
2. [Kirkpatrick 等 (2017) EWC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101): 把"保护重要突触"变成损失函数的开山之作.
3. [Dohare 等 (2024) 可塑性丧失](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828): 保护的反面, 学久了会学不动.
4. [Lin 等 (2025) 稀疏记忆微调](https://arxiv.org/abs/2510.15103v1): 大模型上最接近"快存, 少改, 不忘"的结果.
5. [Yang 等 (2024) 提前恢复](https://arxiv.org/html/2403.09613v2): 模型里的"反复背诵"实验, 和你的猜想最直接相关.

## 论文清单

| 论文 | 年份 | 一句话 |
| --- | --- | --- |
| [Kumaran, Hassabis, McClelland, CLS 更新版](https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf) | 2016 | 海马体快记单次经历, 皮层慢学结构; 图式一致的新知识能快速进皮层 |
| [Yang, Pan, Gan, Nature](https://www.nature.com/articles/nature08577) | 2009 | 学习诱发的少数新树突棘可保留终生 |
| [Hayashi-Takagi 等, Nature](https://ui.adsabs.harvard.edu/abs/2015Natur.525..333H) | 2015 | 光学缩小新增强的树突棘即抹除对应的运动学习 |
| [元可塑性综述, Nat Rev Neurosci](https://www.nature.com/articles/nrn2356) | 2008 | 过去的活动改变以后可塑性的难易, 防止饱和, 保护旧记忆 |
| [Benna 和 Fusi, Nat Neurosci](https://science.fas.columbia.edu/news/mathematical-model-sheds-light-on-how-the-brain-makes-new-memories-while-preserving-the-old) | 2016 | 多时间尺度, 相互连通的突触模型大幅提高存储容量 |
| [Girardeau 等, Nat Neurosci](https://doi.org/10.1038/nn.2384) | 2009 | 压掉巩固期的尖波涟漪, 空间记忆变差 |
| [Bittner 等, Science](https://www.pubmed.gov/28883072/) | 2017 | 秒级时间窗的可塑性, 一次经过形成位置野 |
| [Tse 等, Science](https://pubmed.ncbi.nlm.nih.gov/17412951/) ([评论](https://pmc.ncbi.nlm.nih.gov/articles/PMC2271071)) | 2007 | 有图式时, 一次学会的新记忆 48 小时内脱离海马体 |
| [Cepeda 等, 元分析](https://pubmed.ncbi.nlm.nih.gov/16719566/) | 2006 | 184 篇文章, 317 个实验: 分散学习优于集中学习 |
| [Cepeda 等, Psychol Sci](https://pubmed.ncbi.nlm.nih.gov/19076480/) | 2008 | 最佳复习间隔约为保持时长的 5–40%, 越长比例越小 |
| [Roediger 和 Karpicke](https://pubmed.ncbi.nlm.nih.gov/16507066/) | 2006 | 2 天和 1 周后, 反复自测优于反复阅读 |
| [Lake 等, Science](https://cbmm.mit.edu/publications/human-level-concept-learning-through-probabilistic-program-induction) | 2015 | 贝叶斯程序学习达到人类水平的一次学习 |
| [Finn 等, MAML](https://arxiv.org/abs/1703.03400v3) | 2017 | 学一个初始参数, 几步梯度就能适应新任务 |
| [Allen-Zhu 和 Li, Physics of LMs 3.1](https://arxiv.org/abs/2309.14316v3) | 2023 | 知识要多种改写才能被取用 |
| [Allen-Zhu 和 Li, Physics of LMs 3.3](https://ar5iv.labs.arxiv.org/html/2404.05405) | 2024 | 每条知识约 1000 次曝光才达每参数 2 比特 |
| [Gekhman 等](https://arxiv.org/abs/2405.05904) | 2024 | 微调学新知识慢, 且增加幻觉 |
| [Wang 等, 持续学习综述](https://arxiv.org/abs/2302.00487v2) | 2023 | 方法分类与稳定性-可塑性框架 |
| [Kirkpatrick 等, EWC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101) | 2017 | 按费舍尔信息约束重要参数 |
| [Zenke 等, SI](https://arxiv.org/abs/1703.04200v3) | 2017 | 每个参数在线累积自身重要性 |
| [van de Ven 等, 脑启发回放](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7426273/) | 2020 | 回放内部表征, 不存原始数据 |
| [Beaulieu 等, ANML](https://arxiv.org/abs/2002.09571v2) | 2020 | 元学习的神经调制门控, 依次学 600 类 |
| [Ramasesh 等](https://research.google/pubs/effect-of-scale-on-catastrophic-forgetting-in-neural-networks/) | 2022 | 预训练规模越大越抗遗忘 |
| [Dohare 等, Nature](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828) | 2024 | 可塑性丧失与持续反向传播 |
| [Ibrahim 等](https://arxiv.org/abs/2403.08763) | 2024 | 学习率重新升温 + 回放, 持续预训练追平重训 |
| [Biderman 等, LoRA](https://arxiv.org/abs/2405.09673) | 2024 | LoRA 学得少也忘得少 |
| [Yang 等, 提前恢复](https://arxiv.org/html/2403.09613v2) | 2024 | 循环训练时模型在重见文档前就开始恢复 |
| [Gupta 等, 知识编辑](https://arxiv.org/abs/2401.07453) | 2024 | 连续编辑先渐进遗忘再突然崩溃 |
| [Berges 等, 记忆层](https://arxiv.org/html/2412.09764v2) | 2024 | 千亿级记忆参数, 事实问答大幅提升 |
| [Sun 等, TTT 层](https://arxiv.org/abs/2407.04620) | 2024 | 隐状态是一个在推理时自监督更新的小模型 |
| [Behrouz 等, Titans](https://arxiv.org/abs/2501.00663) | 2025 | 推理时学习的长期记忆模块 |
| [Google, 嵌套学习 / HOPE](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning) | 2025 | 多更新频率的连续记忆系统 |
| [Shenfeld 等, RL's Razor](https://arxiv.org/abs/2509.04259) | 2025 | 强化学习忘得少, 遗忘由 KL 距离预测 |
| [Lin 等, 稀疏记忆微调](https://arxiv.org/abs/2510.15103v1) | 2025 | 只更新记忆层中少数槽位, 遗忘从 89% 降到 11% |

文中数字均取自所列原始论文或其官方摘要页; McCloskey 和 Cohen (1989), McClelland 等 (1995), Wilson 和 McNaughton (1994), Abraham 和 Bear (1996), GPT-3 (2020), ROME/MEMIT (2022) 为领域经典, 文中只引其结论, 未引数字.

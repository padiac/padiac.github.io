**一句话结论:** 只用新数据继续训练, 不管全量还是 LoRA, 不管模型多大都会忘. 2025-2026 年的关键发现是, 遗忘取决于输出分布偏离原模型多远 (KL), 所以用模型自己生成的数据来训 (RL, on-policy 蒸馏, 自蒸馏) 再配一点回放, 是目前最有效的做法; 稀疏记忆层是最有前景的架构路线. 前沿实验室公开在做的是分批续训, 还没有 "边用边学" 的产品.

调研日期: 2026-12-03.

## 问题: 为什么只喂新数据会遗忘

只用新数据最小化新任务损失时, 梯度完全不受旧数据约束, 参数会沿着对旧能力有害的方向走. 这就是灾难性遗忘, 本质是稳定性 (保住旧的) 和可塑性 (学会新的) 之间的取舍, 和模型大小无关, 大模型只是更 "耐撞" 一些.

2025 年以后出现了一个更好用的统一视角: **遗忘量主要由 "微调后模型的输出分布离原模型有多远" 决定**, 具体是在新任务输入上测的 KL 散度, 而不是改了多少参数, 用了哪种算法. [RL's Razor](https://arxiv.org/abs/2509.04259) (MIT, 2025) 把这条经验规律做实了, 后面很多方法都可以用它来解释:

$$
\text{forgetting} \approx f\big(\mathrm{KL}(\pi_0 \,\|\, \pi_\theta)\ \text{on new-task inputs}\big)
$$

所以 "只训一部分参数" 和 "全量训" 的区别, 不是根本问题; 根本问题是新数据把输出分布推得多远, 往哪里推.

## LoRA 还是全量: LoRA 少忘主要是因为少学

LoRA 确实比全量微调忘得少, 但很大程度上是因为它学得也少; 把 LoRA 调到和全量一样能学, 它的遗忘优势也会缩小. 它不是持续学习的解法, 只是把旋钮往 "稳定" 那边拧了一点.

| 论文 | 年份 | 关键发现 |
|---|---|---|
| [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (Biderman 等, Databricks/哥大, TMLR) | 2024 | 代码和数学上, LoRA 在指令微调和 20B token 持续预训练两种设置下都明显不如全量; 但对目标领域外的能力保留得更好, 效果强于 weight decay, dropout 这类常规正则. 全量微调学到的权重增量秩比常见 LoRA 高 10-100 倍 |
| [LoRA vs Full Fine-tuning: An Illusion of Equivalence](https://arxiv.org/abs/2410.21228) (Shuttleworth 等, MIT, NeurIPS 2025) | 2024-2025 | LoRA 会在权重里长出新的大奇异值方向 (intruder dimensions), 全量不会; 这些方向和遗忘相关, 事后把它们的奇异值缩小能恢复预训练分布. 连续多轮 LoRA 时 intruder dimensions 会累积, 遗忘反而变重 |
| [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (Schulman 等, Thinking Machines) | 2025 | LoRA 加在所有层 (尤其 MLP), 学习率约为全量的 10 倍时, 在常规后训练数据量下样本效率与全量相同; 数据量超过 LoRA 容量时才落后. RL 里 rank 1 就够, 因为一个 episode 只带来约 1 bit 信息 |
| [Continual Learning via Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103) (Lin 等, Meta FAIR) | 2025 | 学同样多的新事实后, NaturalQuestions F1 下降: 全量 89%, LoRA 71%, 稀疏记忆微调 11%. 说明 LoRA 在 "灌新知识" 场景下照样严重遗忘 |

**直接结论:** 全量训只喂新数据, 一定会忘; LoRA 只是忘得慢一些, 连续做很多轮还会累积. 真正有效的方向是控制 "往哪里改, 改多远", 见后面几节.

## 经典三大类: 回放最管用

在大模型上, 三类经典方法里回放 (rehearsal / replay) 最稳最便宜, 正则化类 (EWC 一路) 效果一般, 参数隔离类适合任务边界清楚的场景.

- **回放:** 微调时混入一点旧分布的数据. [Apple 的遗忘缩放律](https://arxiv.org/abs/2502.06042) (Bethune 等, ICML 2025) 发现只要混入 **1% 的预训练数据** 就能基本压住遗忘; 不混的话, 小模型最多会丢掉 95% 的预训练进展, 大模型约 20%.
- **没有旧数据怎么办:** [NYU 2026 年 5 月的工作](https://arxiv.org/abs/2605.26097) (Marek, Izmailov, Wilson 等) 让冻结的原模型自己生成回放数据, 然后在这些数据上加 KL 约束 (比在回放数据上做普通 next-token 损失更好). 对 Llama-3.2-1B-Instruct 学 Verilog, 只给一个 BOS token 让它自由生成就够用, 几乎消除遗忘. 他们还发现: 模型越接近容量上限 (每参数训练 token 越多), 越无法 "不覆盖旧知识地" 学新东西; 低学习率能少忘, 但学习率乘步数大致守恒, 省不了算力.
- **正则化:** EWC 用 Fisher 信息惩罚改动重要参数, 代价是要估 Fisher, 而且在 LLM 上 [常被 LoRA 本身打败](https://arxiv.org/abs/2405.09673). 更有效的 "正则" 其实是在输出分布上加 KL (上一条), 这和第一节的 KL 视角一致.
- **参数隔离:** 每个任务用自己的一块参数, 比如在正交子空间里训 LoRA ([O-LoRA](https://arxiv.org/abs/2310.14152), 2023). 适合任务边界明确的场景, 不适合 "源源不断的新知识".
- **伪遗忘:** [Spurious Forgetting](https://arxiv.org/abs/2501.13453) (ICLR 2025) 指出, 很多 "遗忘" 其实知识还在, 只是任务对齐被新任务头几步训练打乱了; 冻住底层几层就能明显缓解. 所以评测遗忘时要分清 "知识丢了" 还是 "格式/对齐丢了".

## 模型合并: 分开训, 再在权重空间里拼

合并的思路是不做顺序微调, 而是从同一个基座各自微调, 再把权重增量 (task vector) 加权相加. 它不需要旧数据, 而且系数越小, 越稀疏, 越不忘基座能力.

$$
\theta = \theta_0 + \sum_i \lambda_i (\theta_i - \theta_0)
$$

- 基础: [Task Arithmetic](https://arxiv.org/abs/2212.04089) (2023) 就是上面这个式子; [TIES-Merging](https://arxiv.org/abs/2306.01708) (2023) 处理不同任务增量的符号冲突.
- [MergeBench](https://arxiv.org/abs/2505.10833) (UIUC, 2025): 基座越强越好合并, 2B/3B 模型能恢复约 80% 的单独微调效果, 8B/9B 超过 90%. 合并模型比多任务联合训练更少遗忘基座能力, 但领域内效果一般不如联合训练. 定位式的 Localize-and-Stitch 整体最好.
- [Soup to Go](https://arxiv.org/abs/2501.05559) (Harvard/DeepMind/Databricks, 2025): 顺序微调时周期性地和之前的 checkpoint 做平均, 不存旧数据, 效果在部分设置下追平 5% 回放缓冲.

物理直觉: 合并能工作, 是因为同一基座出发的微调结果落在同一个损失盆地里, 彼此近似线性可连 (linear mode connectivity). 任务一多, 增量一大就会互相干扰, 所以它更像 "组合专家" 的工具, 不是无限持续学习的答案.

## 持续预训练: 已经有成熟配方

大量新语料 (比如新语言, 新领域) 继续预训练, 工程上基本解决了: 学习率重新升温, 再衰减, 加一小部分旧数据回放, 就能追平 "把新旧数据放一起从头重训".

- [Simple and Scalable Strategies to Continually Pre-train LLMs](https://arxiv.org/abs/2403.08763) (Ibrahim 等, Mila/EleutherAI, 2024): 405M 和 10B 模型, 英语到英语, 英语到德语两种分布偏移, 配方是 LR re-warming + re-decaying + replay, 最终损失和评测追平全量重训, 算力只用一部分. 还提出不绑定总 token 预算的 "无限" 学习率调度, 减少重新升温造成的遗忘.
- 这条路的局限: 它是 "分批次, 大块" 的更新, 每次仍要大量算力和回放数据, 不是模型在使用中逐条吸收新经验. 前沿实验室做的大多是这一类.

## 关键转折: on-policy 训练天然少忘

2025-2026 年最重要的发现是: **同样学会新任务, RL 比 SFT 忘得少得多, 原因是训练数据来自模型自己的采样 (on-policy)**. 这把 "怎么持续学习" 从 "改架构/冻参数" 变成了 "怎么构造训练信号".

| 论文 | 年份 | 关键发现 |
|---|---|---|
| [RL's Razor](https://arxiv.org/abs/2509.04259) (Shenfeld, Pari, Agrawal, MIT, ICLR 2026) | 2025 | Qwen2.5-3B (数学, 科学问答, 工具调用) 和 OpenVLA-7B 机器人策略上, 新任务表现相同时 RL 遗忘远少于 SFT. 遗忘量能被 "新任务上相对原模型的前向 KL" 预测 (玩具实验 R² = 0.96, LLM 上 0.71), 权重变化量, 秩, 稀疏度都预测不了. 在玩具实验里, 用 "KL 最小的正确标签" 做 SFT, 比 RL 还少忘: 关键是目标分布离原模型多近, 而不是 RL 这个算法本身 |
| [Retaining by Doing](https://arxiv.org/abs/2510.18874) (Chen, Razin, Narasimhan, Danqi Chen, Princeton, ICML 2026) | 2025 | Llama 和 Qwen 上三类任务都复现 RL 少忘. 解释: RL 的反向 KL 是 mode-seeking, 可以只移动一个 "模式" 而不覆盖旧模式; 起作用的是 on-policy 数据, 而不是 KL 正则或优势估计. 近似 on-policy 的数据就够, 便宜得多 |
| [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897) (Shenfeld, Damani, Hübotter, Agrawal, MIT/ETH, ICML 2026) | 2026 | 提出 SDFT: 同一个模型当老师 (看得到示范答案) 和学生 (看不到), 学生在自己生成的回答上匹配老师的 token 分布, 等于把示范数据变成 on-policy 信号. 连续学三个技能时 SDFT 能累积, 不回退, SFT 学一个丢一个; 新知识准确率 89% 对 80%, 分布外问题 98% 对 80%. 代价是约 2.5 倍 FLOPs |

这和第一节的 KL 视角是一回事: on-policy 训练只在模型自己会去的地方修改分布, 等价于在满足新任务的解里自动挑 KL 最小的那个. 这是目前最有实用意义的方向: **能用 RL 或自蒸馏的地方, 就别直接拿新数据做 SFT**.

## 新架构: 给模型一块 "专门用来学" 的参数

另一条路是从架构上把 "慢权重" (预训练学到的, 少动) 和 "快权重/记忆" (使用中不断改) 分开. 目前最有说服力的是稀疏记忆层, 测试时训练则主要解决长上下文, 还不是长期积累.

| 工作 | 年份 | 思路 | 结果 |
|---|---|---|---|
| [Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103) (Meta FAIR) | 2025.10 | 把中间一层 FFN 换成约 100 万个可训 key-value 槽, 每个 token 只查少数槽; 微调时用 TF-IDF 挑出 "这批数据特有, 平时少用" 的槽, 只更新这些 | 1.3B 模型逐条学 1000 个事实, NQ 遗忘 11%, 全量 89%, LoRA 71%. 仅测了事实问答 |
| [Improving Sparse Memory Finetuning](https://arxiv.org/abs/2604.05248) (密歇根大学) | 2026.04 | 把现成 Qwen2.5-0.5B 改造成记忆层模型, 用 KL 代替 TF-IDF 选槽 | 方法可以迁移到开源模型; 全量微调持续拉高 GSM8K 损失 |
| [Titans](https://arxiv.org/abs/2501.00663) / [Nested Learning, HOPE](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning) (Google, NeurIPS 2025) | 2025 | 把架构和优化器看成不同更新频率的嵌套优化问题; "连续谱记忆" 每一层按不同频率更新 | 语言建模和长上下文检索优于 Titans, Transformer; 尚无大规模持续学习证据 |
| [TTT-E2E](https://arxiv.org/abs/2512.23675) (Stanford/NVIDIA 等, Yu Sun 组) | 2025.12 | 滑窗注意力 Transformer, 推理时对输入上下文做 next-token 梯度下降, 把上下文压进权重; 训练时用元学习优化初始化 | 3B 模型在 128K 上随长度的扩展与全注意力相当, 速度快 2.7 倍 |
| [In-Place TTT](https://proceedings.iclr.cc/paper_files/paper/2026/file/ba6f5879d7f382241316f7dda7e6b8ac-Paper-Conference.pdf) (字节 Seed/北大, ICLR 2026) | 2026 | 只把 MLP 的 down-projection 当快权重, 推理时按块更新, 可直接加到现有模型上 | Qwen3-4B RULER 128K 从 74.8 到 77.0 |
| [SEAL](https://arxiv.org/abs/2506.10943) (MIT, NeurIPS 2025) | 2025 | 模型自己生成 "自我编辑" (重写训练数据, 挑超参), 再用 RL 学会怎么编辑自己 | 概念验证, 连续多次自我编辑仍会遗忘 |

一个重要的反例来自 [Baseten 2026 年的研究](https://arxiv.org/abs/2607.11020): 给 Qwen3 逐条写入虚构事实, 20 条后早期事实的严格准确率只剩 1% (重复陈述式数据) 或 46% (多样化数据). 被 "忘掉" 的事实 57-67% 的对数概率提升还留在权重里, 只是问题被后来的事实 "截胡" 了; 两条分开学的事实只有 32% 能组合使用, 放进上下文则是 91%. 他们的结论是: **权重不适合当事实的记录系统, 事实更适合放在上下文/检索里**.

## 前沿实验室: 在做 "分批持续训练", 还没有公开的 "边用边学"

就公开资料看, 前沿实验室的产品模型是在同一个基座上反复做持续预训练和后训练, 再发新版本; 没有哪家公开说自己的模型在部署中按使用实时更新权重. "记住用户" 目前靠的是上下文和外部记忆.

| 机构 | 时间 | 公开的东西 |
|---|---|---|
| OpenAI | 2025.05 | [GPT-4o 谄媚问题复盘](https://openai.com/index/expanding-on-sycophancy/) 里说, GPT-4o 上线后做过 5 次主要更新, 每次都是新的 SFT + RL 后训练. 这就是 "分批持续后训练" |
| DeepSeek | 2025.08 | [V3.1](https://api-docs.deepseek.com/news/news250821/) 在 V3 上继续预训练 8400 亿 token 做长上下文扩展 |
| Thinking Machines | 2025.09-10 | [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/); [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) 里的个性化实验: Qwen3-8B 用公司内部文档继续训练后 IF-eval 从 85% 掉到 45% (混 30% 对话数据也只有 79%), 再用原模型当老师做 on-policy 蒸馏, IF-eval 回到 83%, 内部问答还从 36% 升到 41% |
| Meta FAIR | 2024.12-2025.10 | [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) (ICML 2025) 到 [Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103) |
| Google | 2025.01-11 | [Titans](https://arxiv.org/abs/2501.00663) 到 [Nested Learning / HOPE](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning) |
| 字节 Seed | 2026 | [In-Place TTT](https://proceedings.iclr.cc/paper_files/paper/2026/file/ba6f5879d7f382241316f7dda7e6b8ac-Paper-Conference.pdf), 可加到现有模型的测试时快权重 |
| NVIDIA | 2026.07 | [把持续后训练描述成生产闭环](https://blogs.nvidia.com/blog/nvidia-vera-rubin-post-training-intelligence-per-dollar/): 线上反馈持续回流到训练, 点名 Prime Intellect 在持续后训练开源模型 |

也就是说, 实验室的 "持续变强" 主要是一代代重新训 (或在同一基座上分批续训), 不是单个模型在线学习.

## 共识与开放问题

**目前比较确定的**

1. 遗忘和模型大小无关, 大模型只是忘得慢; 模型越接近容量上限越难不覆盖地学新东西.
1. 遗忘的好预测量是输出分布的 KL 偏移, 不是改了多少参数. LoRA, 冻层, 稀疏更新都只是间接限制 KL.
1. on-policy 信号 (RL, on-policy 蒸馏, 自蒸馏 SDFT) 明显比 SFT 少忘, 是当前最实用的方向.
1. 便宜的工程手段很有效: 混 1% 旧数据; 没有旧数据就让原模型自己生成回放并加 KL.
1. 事实类知识写进权重仍很不可靠, 可检索的外部记忆仍是主力.

**还没解决的**

- **更新旧知识:** [Berkeley 2026 年 7 月的统一评测](https://arxiv.org/abs/2607.07847) 在 Qwen3-8B 上比了 8 种方法: 提示词类适应快但后面退化; 蒸馏类 (SDFT, SDPO) 累积稳定但很难改掉过时的事实; 在线 RL (GRPO) 改事实最好, 但对噪声奖励敏感. "不忘" 和 "会改" 是两个不同的问题.
- **知识的组合与寻址:** 分开学的事实很难一起用 (32% 对放进上下文的 91%).
- **规模:** 大部分证据来自 1B-14B 模型和单一任务或少量任务, 前沿规模, 上百次更新后是否成立还不知道.
- **没有奖励的场景:** RL 少忘, 但很多新知识没有可验证的奖励; SDFT 这类自蒸馏是目前的桥梁, 代价是 2.5 倍算力.
- **评测本身:** 需要分清知识真丢了还是只是对齐乱了 (伪遗忘).

**实操建议** (个人归纳, 不是某篇论文的结论): 自己迭代一个模型时, 优先级是

1. 能用奖励就用 RL, 只有示范数据就做 on-policy/自蒸馏.
1. 无论哪种都混一点回放, 或在自生成数据上加 KL.
1. 全量和 LoRA 在这个框架下都可以, LoRA 是低成本版本.
1. 事实类更新优先放检索.

## 论文清单

推荐先读的三篇: RL's Razor, Self-Distillation Enables Continual Learning, Sparse Memory Finetuning.

| 论文 | 年份 | 方向 |
|---|---|---|
| [Forgetting in Language Models: Capacity, Optimization, and Self-Generated Replay](https://arxiv.org/abs/2605.26097) | 2026 | 回放, 容量 |
| [When Does Continual Learning Require Learning](https://arxiv.org/abs/2607.07847) | 2026 | 统一评测 |
| [Can a Language Model Learn Facts Continually in Its Weights?](https://arxiv.org/abs/2607.11020) | 2026 | 事实写入 |
| [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897) | 2026 | 自蒸馏 |
| [Improving Sparse Memory Finetuning](https://arxiv.org/abs/2604.05248) | 2026 | 记忆层 |
| [In-Place Test-Time Training](https://proceedings.iclr.cc/paper_files/paper/2026/file/ba6f5879d7f382241316f7dda7e6b8ac-Paper-Conference.pdf) | 2026 | 测试时训练 |
| [Continual Learning in LLMs: Methods, Challenges, and Opportunities (综述)](https://arxiv.org/abs/2603.12658) | 2026 | 综述 |
| [End-to-End Test-Time Training for Long Context](https://arxiv.org/abs/2512.23675) | 2025 | 测试时训练 |
| [Continual Learning via Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103) | 2025 | 记忆层 |
| [Retaining by Doing](https://arxiv.org/abs/2510.18874) | 2025 | on-policy |
| [On-Policy Distillation (Thinking Machines)](https://thinkingmachines.ai/blog/on-policy-distillation/) | 2025 | on-policy |
| [RL's Razor](https://arxiv.org/abs/2509.04259) | 2025 | on-policy, KL |
| [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) | 2025 | LoRA |
| [Nested Learning (Google 博客)](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning) | 2025 | 架构 |
| [Self-Adapting Language Models (SEAL)](https://arxiv.org/abs/2506.10943) | 2025 | 自我编辑 |
| [MergeBench](https://arxiv.org/abs/2505.10833) | 2025 | 模型合并 |
| [Scaling Laws for Forgetting with Pretraining Data Injection](https://arxiv.org/abs/2502.06042) | 2025 | 回放 |
| [Spurious Forgetting](https://arxiv.org/abs/2501.13453) | 2025 | 评测 |
| [Soup to Go](https://arxiv.org/abs/2501.05559) | 2025 | 模型平均 |
| [Titans](https://arxiv.org/abs/2501.00663) | 2025 | 架构 |
| [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) | 2024 | 记忆层 |
| [LoRA vs Full Fine-tuning: An Illusion of Equivalence](https://arxiv.org/abs/2410.21228) | 2024 | LoRA |
| [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) | 2024 | LoRA |
| [Simple and Scalable Strategies to Continually Pre-train LLMs](https://arxiv.org/abs/2403.08763) | 2024 | 持续预训练 |

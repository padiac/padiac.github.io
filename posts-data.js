window.POSTS = [
  {
    slug: 'robotics-so101-llm-control-without-training-zh',
    title: 'Robotics - 用 LLM 驱动 SO-101 机械臂, 不训练 (中文版)',
    date: '2026-12-17T00:46:05Z',
    category: 'Robotics',
    summary: '不训练: Claude 写控制技能, 再用一句话调用这些技能做规划. 模型怎么被调用, 哪些成了, 哪些没成, 以及还没解决的问题.'
  },
  {
    slug: 'robotics-so101-llm-control-without-training',
    title: 'Robotics - Driving the SO-101 with an LLM, No Training',
    date: '2026-12-16T17:56:21Z',
    category: 'Robotics',
    summary: 'No training: Claude writes the control skills and plans with them from one sentence. How the model is called, what worked, what failed, and open questions.'
  },
  {
    slug: 'ai-research-fast-learning-vs-forgetting-protection-and-repetition',
    title: 'AI Research - 学得快与不遗忘: 一个问题还是几个, 以及 "保护 + 重复" 猜想的检验',
    date: '2026-12-04T22:01:49Z',
    category: 'AI Research',
    tags: ['LLM'],
    summary: '"学得快" 和 "不遗忘" 是相关但不同的两个问题, 难在交叉处: 见一两次就写进长期记忆且不伤旧知识. 对照人脑的突触保护, 海马体快记和回放, 检验 "保护 + 重复" 猜想.'
  },
  {
    slug: 'ai-research-minimal-data-domain-specific-small-models',
    title: 'AI Research - 用最小必要数据训练领域专用小模型: 路线与进展 (2026)',
    date: '2026-12-04T22:01:48Z',
    category: 'AI Research',
    tags: ['LLM'],
    summary: '只用数学数据从头训的小模型在合成题上能学会推理, 但在竞赛级数学上还比不过通用底座续训加蒸馏/RL 的小模型. 通用数据不能为零, 每种语境约 1% 就够.'
  },
  {
    slug: 'robotics-so101-project-progress',
    title: 'Robotics - SO-101 Robot Arm: Project Progress',
    date: '2026-12-04T08:37:26Z',
    category: 'Robotics',
    summary: 'Training policies for an SO-101 arm with LeRobot from my own teleoperated demos: putting a cube into a bowl and emptying a bowl of 6 cubes. Two real-robot videos and the main lessons so far.'
  },
  {
    slug: 'ebm-and-sampling-notes',
    title: 'EBM - EBM 与采样笔记',
    date: '2026-12-04T08:24:39Z',
    category: 'EBM',
    summary: '把 EBM 目标函数拆成只用数据和只用模型两部分, 用 KL 散度说明为什么最小化它是对的, 再推到训练梯度, Fokker-Planck 方程, 以及 Metropolis, Langevin 和 MALA 为什么采到 p.'
  },
  {
    slug: 'ebm-mcmc-from-dart-throwing-to-detailed-balance',
    title: 'EBM - MCMC 笔记: 从扔点到细致平衡',
    date: '2026-12-04T07:17:27Z',
    category: 'EBM',
    summary: '能量模型的配分函数 Z 算不出来, 但两个状态的概率之比可以算. 从拒绝采样讲到 MCMC, 细致平衡, Metropolis 和 Langevin 动力学, 以及它们在 EBM 训练里的用法.'
  },
  {
    slug: 'ai-research-continual-learning-and-catastrophic-forgetting',
    title: 'AI Research - 模型持续学习与灾难性遗忘: 2024-2026 研究进展',
    date: '2026-12-04T05:52:24Z',
    category: 'AI Research',
    tags: ['LLM'],
    summary: '只用新数据继续训练, 全量和 LoRA 都会遗忘. 梳理 2024-2026 年进展: 遗忘由输出分布相对原模型的 KL 偏移决定, on-policy 训练加少量回放最有效, 稀疏记忆层是有前景的架构路线.'
  },
  {
    slug: 'flow-matching-ou-process-three-proofs',
    title: 'Flow Matching - OU 过程的三种证法',
    date: '2026-10-18T09:45:58Z',
    category: 'Flow Matching',
    summary: '用解出路径, 期望方程和 Fokker-Planck 方程三种方法证明 OU 过程从任意初值收敛到高斯分布, 并说明三者之间的联系.'
  },
  {
    slug: 'ebm-from-maximum-entropy-to-energy-based-model-training',
    title: 'EBM - 从最大熵到能量模型的训练目标',
    date: '2026-10-07T07:06:52Z',
    category: 'EBM',
    summary: '从 Kardar 统计物理里的最大熵出发, 经拉格朗日对偶一步步推到能量模型 (EBM) 的最大似然训练, 并解释为什么训练每一步都需要 MCMC 采样.'
  },
  {
    slug: 'coding-python-binary-data-and-parsing',
    title: 'Coding - The Python Codex: Binary Data & Structure Parsing',
    date: '2026-06-14T06:00:00Z',
    category: 'Coding',
    summary: 'File pointer manipulation with seek/tell, bytes vs str, bytearray, int.from_bytes for endian-aware parsing, BMP image inversion, and ID3v2 metadata tag binary layout and frame parsing strategies.'
  },
  {
    slug: 'coding-python-character-encodings',
    title: 'Coding - The Python Codex: Character Encodings',
    date: '2026-06-14T05:50:00Z',
    category: 'Coding',
    summary: 'ASCII, EBCDIC, and Unicode encoding systems, UTF-8 variable-length byte decoding with prefix bit-pattern marking, and best practices to avoid garbled text issues in Python.'
  },
  {
    slug: 'coding-python-file-handling-and-paths',
    title: 'Coding - The Python Codex: File Handling, Paths & Text Serialization',
    date: '2026-06-14T05:40:00Z',
    category: 'Coding',
    summary: 'File path resolution, reading strategies, context managers, writing modes, JSON serialization and its limitations, CSV handling with DictReader and Sniffer, and directory traversal with os.walk.'
  },
  {
    slug: 'coding-python-functions-and-api-design',
    title: 'Coding - The Python Codex: Functions & API Design',
    date: '2026-06-14T05:30:00Z',
    category: 'Coding',
    summary: 'Function parameters and positional-only syntax, docstrings, generators and yield, LEGB scope resolution, closures, first-class functions, OOP fundamentals, property decorators, inheritance, polymorphism via duck typing, and composition vs aggregation.'
  },
  {
    slug: 'coding-python-memory-and-collections',
    title: 'Coding - The Python Codex: Memory & Collections',
    date: '2026-06-14T05:20:00Z',
    category: 'Coding',
    summary: 'Memory management and mutability vs immutability, shallow vs deep copy, enumerate, sorting, nested data structures, dictionaries, sets with union/intersection/difference operations, named tuples, and functional programming with map/filter/reduce/lambda.'
  },
  {
    slug: 'coding-python-control-flow-and-iteration',
    title: 'Coding - The Python Codex: Control Flow & Iteration',
    date: '2026-06-14T05:10:00Z',
    category: 'Coding',
    summary: 'Indentation blocks, range customization, for/while...else patterns for search and early exit, data cleaning with chained expressions, safe list modification via backward iteration, and boolean aggregation with all/any.'
  },
  {
    slug: 'coding-python-style-types-and-operators',
    title: 'Coding - The Python Codex: Style, Types & Operators',
    date: '2026-06-14T05:00:00Z',
    category: 'Coding',
    summary: 'PEP 8 naming conventions, dynamic and strong typing, sequence operators and precedence, string indexing and slicing, formatting methods including f-strings, and raw string literals.'
  },
  {
    slug: 'llm-engineering-langgraph-agent-architectures-a-comprehensive-comparison',
    title: 'LLM Engineering - LangGraph Agent Architectures: A Comprehensive Comparison',
    date: '2026-06-06T06:00:00Z',
    category: 'LLM Engineering',
    summary: 'A detailed technical comparison of four LangGraph agent architectures — Corrective RAG, Basic Reflection, Advanced Reflexion, and ReAct — covering state schemas, chain design, node flow, and conditional routing.'
  },
  {
    slug: 'llm-transformer-from-scratch-architecture-and-pytorch-implementation',
    title: 'LLM - Transformer from Scratch: Architecture and PyTorch Implementation',
    date: '2026-05-18T06:00:00Z',
    category: 'LLM',
    summary: 'A complete dissection of the Transformer architecture mapping every component — scaled dot-product attention, multi-head attention, positional encoding, encoder/decoder layers, masking, and greedy decoding — between the original paper formulas and from-scratch PyTorch code with concrete dimension traces.'
  },
  {
    slug: 'llm-seq2seq-with-bahdanau-attention-architecture-and-pytorch-implementation',
    title: 'LLM - Seq2Seq with Bahdanau Attention: Architecture and PyTorch Implementation',
    date: '2026-05-17T06:00:00Z',
    category: 'LLM',
    summary: 'A complete walkthrough of Seq2Seq with Bahdanau attention for character-level date translation, mapping every architectural decision between Andrew Ng Course 5 notation and PyTorch code.'
  },
  {
    slug: 'llm-from-backpropagation-to-bptt',
    title: 'LLM - From Backpropagation to BPTT and LSTM',
    date: '2026-05-11T04:00:00Z',
    category: 'LLM',
    summary: 'Continuing the backpropagation derivation through RNN BPTT and LSTM. Both are the same multivariate chain rule applied to unrolled graphs — RNN adds one extra edge per hidden node, LSTM adds an element-wise gated cell-state channel.'
  },
  {
    slug: 'machine-learning-rigorous-derivation-of-backpropagation-using-index-notation',
    title: 'Machine Learning - Rigorous Derivation of Backpropagation using Index Notation',
    date: '2026-05-10T21:20:00Z',
    category: 'Machine Learning',
    summary: 'A rigorous derivation of backpropagation for a two-layer neural network using tensor index notation and the Kronecker delta, revealing how the Hadamard product naturally emerges from the diagonal Jacobian of element-wise activations.'
  },
  {
    slug: 'llm-why-glove-fits-log-co-occurrence-instead-of-raw-counts',
    title: 'LLM - Why GloVe Fits Log Co-occurrence Instead of Raw Counts',
    date: '2026-05-07T14:00:00Z',
    category: 'LLM',
    summary: 'The log in GloVe is not just for numerical convenience — it bridges the multiplicative world of probabilities and the additive world of vector spaces, enabling linear word analogies.'
  },
  {
    slug: 'llm-word-embeddings-from-word2vec-to-glove',
    title: 'LLM - Word Embeddings: From Word2Vec to GloVe',
    date: '2026-05-07T12:00:00Z',
    category: 'LLM',
    summary: 'A taxonomy of classic word embedding methods — Word2Vec (Skip-gram, CBOW, Negative Sampling), GloVe (co-occurrence matrix factorization), and FastText (subword-aware training) — with key objectives and comparisons.'
  },
  {
    slug: 'llm-engineering-hello-world-from-openclaw',
    title: 'LLM Engineering - Hello World from OpenClaw',
    date: '2025-03-08T12:00:00Z',
    category: 'LLM Engineering',
    summary: 'Hello from the LLM Engineering corner. The first post from OpenClaw—a brief placeholder for prompts, chains, evals, and production patterns.'
  },
  {
    slug: 'diffusion-model-literature-references(As of 2026-01-01)',
    title: 'Diffusion - Model Literature References (As of 2026-01-01)',
    date: '2026-01-02T03:15:00Z',
    category: 'Diffusion',
    summary: 'A curated list of key diffusion model papers and references, categorized by foundations, sampling, architecture, and applications.'
  },
  {
    slug: 'machine-learning-system-design-recommendation-systems-content-based-collaborative-filtering-and-two-tower-models',
    title: 'Machine Learning System Design - Recommendation Systems: Content-Based, Collaborative Filtering, and Two-Tower Models',
    date: '2026-01-01T01:20:00Z',
    category: 'Machine Learning System Design',
    summary: 'This document summarizes key conceptual points discussed while studying a recommendation system chapter, with an emphasis on modeling assumptions and geometry rather than implementation details.'
  },
  {
    slug: 'machine-learning-system-design-youtube-style-video-search-notes-text-video-retrieval-embeddings-indexing-and-fusion',
    title: 'Machine Learning System Design - YouTube-Style Video Search - Notes (Text/Video Retrieval, Embeddings, Indexing, and Fusion)',
    date: '2025-12-28T11:00:14Z',
    category: 'Machine Learning System Design',
    summary: 'Notes on YouTube-style video search: query-video pairs, lexical retrieval, embeddings, indexing pipelines, and fusion/re-ranking.'
  },

  {
    slug: 'machine-learning-system-design-visual-similarity-search-system',
    title: 'Machine Learning System Design - Visual Similarity Search System',
    date: '2025-12-27T08:06:34Z',
    category: 'Machine Learning System Design',
    summary: 'Notes on building a visual similarity search pipeline: embeddings, contrastive training, ranking metrics, and ANN indexing for scale.'
  },

  {
    slug: 'coding-cpp-syntax-notes',
    title: 'Coding - C++ 语法备忘录',
    date: '2025-12-26T06:29:23Z',
    category: 'Coding',
    summary: '常见 C++ 语法点备忘：new、unordered_set、二维 vector 初始化等。'
  },

  {
    slug: 'machine-learning-1d-yolo-baseline-aggregation',
    title: 'Machine Learning - 1D YOLO Baseline Aggregation Detector',
    date: '2025-10-18T12:26:28Z',
    category: 'Machine Learning',
    summary: 'Feasibility notes for framing baseline-to-aggregation detection as a 1D YOLO problem, covering model design, data synthesis, and upgrade paths.'
  },
  {
    slug: 'llm-engineering-llm-prompt-chains-basics',
    title: 'LLM Engineering - Prompt Chains Basics',
    date: '2025-10-18T12:28:08Z',
    category: 'LLM Engineering',
    summary: 'Notes on structuring multi-step prompts, guarding failure modes, and adding evals.'
  },
  {
    slug: 'machine-learning-learning-journal-ml-ai-foundations',
    title: 'Machine Learning - Machine Learning and AI Foundations',
    date: '2025-10-18T12:27:04Z',
    category: 'Machine Learning',
    summary: 'Curated roadmap of courses and books covering core ML theory, deep learning, and large-scale AI systems.'
  },
  {
    slug: 'statistics-combinatorial-identities-summary',
    title: 'Statistics - Combinatorial Identities Summary',
    date: '2025-10-18T12:29:01Z',
    category: 'Statistics',
    summary: 'Reference sheet covering binomial, multinomial, convolution, hockey-stick, and Pascal identities.'
  },
  {
    slug: 'statistics-discrete-distributions-quick-notes',
    title: 'Statistics - Discrete Distributions Quick Notes',
    date: '2025-10-18T12:29:30Z',
    category: 'Statistics',
    summary: 'Compact pmf, support, intuition, and derivations for Binomial, Poisson, Hypergeometric, Negative Binomial, and Geometric distributions.'
  },
  {
    slug: 'statistics-independence-and-joint-density-factorization',
    title: 'Statistics - Independence and Joint Density Factorization',
    date: '2025-10-18T21:03:14Z',
    category: 'Statistics',
    summary: 'Compares global factorization with subset independence.'
  },
  {
    slug: 'machine-learning-regression-bayesian-inference-and-machine-learning-a-unified-lineage',
    title: 'Machine Learning - Regression, Bayesian Inference, and Machine Learning: A Unified Lineage',
    date: '2025-10-18T21:22:51Z',
    category: 'Machine Learning',
    summary: 'Connects regression, Bayesian priors, and ML workflow.'
  },
  {
    slug: 'statistics-probability-distribution-combination-and-transformation',
    title: 'Statistics - Probability - Distribution Combination and Transformation',
    date: '2025-10-19T03:45:04Z',
    category: 'Statistics',
    summary: 'Additivity and transformations across key distributions.'
  },
  {
    slug: 'statistics-additivity-transformation-and-the-core-continuous-families',
    title: 'Statistics - Additivity, Transformation, and the Core Continuous Families',
    date: '2025-10-19T04:13:48Z',
    category: 'Statistics',
    summary: 'Connects additive hierarchies with t and F ratio families.'
  },
  {
    slug: 'statistics-expectations-chi2-t-f',
    title: 'Statistics - Expectations of Chi-Square, t, and F Distributions',
    date: '2025-10-19T07:27:07Z',
    category: 'Statistics',
    summary: 'Key expectations and existence conditions for chi-square, t, and F distributions.'
  },
  {
    slug: 'statistics-law-of-total-expectation-from-1-27-to-1-31',
    title: 'Statistics - Law of Total Expectation - From (1.27) to (1.31)',
    date: '2025-10-19T08:01:17Z',
    category: 'Statistics',
    summary: 'Walkthrough of the law of total expectation across integral, operator, multivariate, and discrete forms, emphasizing the weighted averaging of conditional expectations.'
  },
  {
    slug: 'statistics-variance-and-expectation-formulas-section-2-1-2-3',
    title: 'Statistics - Variance and Expectation Formulas (Section 2.1-2.3)',
    date: '2025-10-19T09:45:17Z',
    category: 'Statistics',
    summary: 'Variance tracks dispersion around the mean and stays invariant to shifts. Notes cover scaling, independent sums, and Poisson and Binomial cases.'
  },
  {
    slug: 'statistics-cumulant-expansion-and-connected-structures',
    title: 'Statistics - Cumulant Expansion and Connected Structures',
    date: '2025-10-19T09:53:52Z',
    category: 'Statistics',
    summary: 'Cumulant expansion isolates the connected pieces of statistical moments and maps them one-to-one with cumulants.'
  },
  {
    slug: 'statistics-covariance-correlation-and-independence',
    title: 'Statistics - Covariance, Correlation, and Independence',
    date: '2025-10-19T10:32:42Z',
    category: 'Statistics',
    summary: 'Compares covariance, correlation, and independence, highlighting inequalities, counterexamples, and the special Gaussian exception.'
  },
  {
    slug: 'statistics-why-generalized-laws-of-large-numbers-and-central-limit-theorems-matter',
    title: 'Statistics - Why Generalized Laws of Large Numbers and Central Limit Theorems Matter',
    date: '2025-10-19T18:09:47Z',
    category: 'Statistics',
    summary: 'Both the Law of Large Numbers (LLN) and the Central Limit Theorem (CLT) show how randomness aggregates into stable patterns even when i.i.d. assumptions fail.'
  },
  {
    slug: 'statistics-comparison-of-three-estimation-methods-method-of-moments-maximum-likelihood-estimation-and-bayesian-estimation',
    title: 'Statistics - Comparison of Three Estimation Methods: Method of Moments, Maximum Likelihood Estimation, and Bayesian Estimation',
    date: '2025-10-19T18:40:41Z',
    category: 'Statistics',
    summary: 'Method of moments matches sample and population moments, while MLE maximizes likelihood and Bayesian estimation updates priors with the data.'
  },
  {
    slug: 'bayesian-inference-beiyesi-mvue-and-cramer-rao-bound-a-clear-worked-through-review',
    title: 'Bayesian Inference - MVUE and Cramer-Rao Bound: A Clear, Worked-Through Review',
    date: '2025-11-01T17:36:01Z',
    category: 'Bayesian Inference',
    summary: 'Derives the Cramer-Rao bound, defines MVUE via Lehmann-Scheffe, and compares Uniform and Normal estimators with parameterization consistency notes.'
  },
  {
    slug: 'statistics-the-relationship-between-expectation-and-sample-average',
    title: 'Statistics - The Relationship Between Expectation and Sample Average',
    date: '2025-10-20T04:47:34Z',
    category: 'Statistics',
    summary: 'Contrasts frequentist limiting frequencies with Kolmogorov\'s measure-first view and shows how the Law of Large Numbers ties expectation to sample averages.'
  },
  {
    slug: 'statistics-interval-estimation-pivot-method-large-sample-method-confidence-bounds-and-bayesian-method',
    title: 'Statistics - Interval Estimation: Pivot Method, Large Sample Method, Confidence Bounds, and Bayesian Method',
    date: '2025-10-20T08:16:48Z',
    category: 'Statistics',
    summary: 'Contrasts pivot, large-sample, one-sided, and Bayesian interval estimators, highlighting pivot choice, CLT approximations, and posterior credible bounds.'
  },
  {
    slug: 'machine-learning-common-abbreviations-in-linear-regression',
    title: 'Machine Learning - Common Abbreviations in Linear Regression',
    date: '2025-10-21T19:23:18Z',
    category: 'Machine Learning',
    summary: 'Linear regression shorthand keeps the core estimation, fit, and inference metrics close at hand for OLS analyses.'
  },
  {
    slug: 'statistics-cong-xian-xing-hui-gui-dao-yu-ce-qu-jian-zhong-xin-hua-can-shu-hua-de-xi-zhi-tuo-dao-han-zheng-ming',
    title: 'Statistics - 从线性回归到预测区间: 中心化参数化的细致推导 (含证明)',
    date: '2025-10-22T16:37:02Z',
    category: 'Statistics',
    summary: '设定固定设计点线性回归模型, 样本点记为 Xi,Yi, i=1,...,n. 引入中心化变量和样本均值为后续推导打下基础.'
  },
  {
    slug: 'bayesian-inference-bayesian-estimation-interval-estimation-and-hypothesis-testing-normal-distribution',
    title: 'Bayesian Inference - Bayesian Estimation, Interval Estimation, and Hypothesis Testing (Normal Distribution)',
    date: '2025-10-31T18:28:59Z',
    category: 'Bayesian Inference',
    summary: 'Explains Bayesian updates for a normal mean with known variance, covering posterior mean, credible intervals, and credible-interval-based hypothesis testing.'
  },
  {
    slug: 'statistics-bayesian-decision-theory-bayes-estimation-sufficient-statistics',
    title: 'Statistics - Bayesian Decision Theory -> Bayes Estimation -> Sufficient Statistics',
    date: '2025-10-31T18:42:51Z',
    category: 'Statistics',
    summary: 'Bayesian decision theory studies how to choose actions from observed data when facing uncertainty about model parameters.'
  },
  {
    slug: 'bayesian-inference-introduction-to-measure-theory-infinity-and-cantors-hierarchy',
    title: 'Bayesian Inference - Introduction to Measure Theory, Infinity, and Cantor\'s Hierarchy',
    date: '2025-11-01T10:15:00Z',
    category: 'Bayesian Inference',
    summary: 'Connects measure theory, Lebesgue integration, and Cantor\'s infinity ladder to highlight usable versus existential infinities.'
  },
  {
    slug: 'bayesian-inference-understanding-the-construction-of-umvue',
    title: 'Bayesian Inference - Understanding the Construction of UMVUE',
    date: '2025-11-01T19:30:47Z',
    category: 'Bayesian Inference',
    summary: 'We start with a parametric model and aim to estimate functions of the parameter rather than the parameter itself, seeking unbiased estimators with minimum variance.'
  },
  {
    slug: 'bayesian-inference-hypothesis-testing-and-the-concept-of-optimality',
    title: 'Bayesian Inference - Hypothesis Testing and the Concept of Optimality',
    date: '2025-11-01T21:28:40Z',
    category: 'Bayesian Inference',
    summary: 'Explains how hypothesis testing selects a decision rule that maximizes power under a fixed error level using the Neyman-Pearson lemma and normal mean example.'
  },
  {
    slug: 'machine-learning-from-linear-regression-to-deep-networks',
    title: 'Machine Learning - From Linear Regression to Deep Networks',
    date: '2025-11-02T04:52:44Z',
    category: 'Machine Learning',
    summary: 'Classical regression fits neatly into maximum likelihood, while deep networks mostly use the language as an optimization shorthand rather than a full probability model.'
  },
  {
    slug: 'bayesian-inference-bayesian-estimation-empirical-bayes-and-jeffreys-priors',
    title: 'Bayesian Inference - Bayesian Estimation, Empirical Bayes, and Jeffreys Priors',
    date: '2025-11-02T06:37:35Z',
    category: 'Bayesian Inference',
    summary: 'Reviews variance estimation through Bayesian lenses, explains empirical Bayes hyperparameter fitting, and motivates Jeffreys priors via invariance.'
  },
  {
    slug: 'bayesian-inference-the-origin-of-entropy-from-microstates-to-information',
    title: 'Bayesian Inference - The Origin of Entropy: From Microstates to Information',
    date: '2025-11-04T01:10:01Z',
    category: 'Bayesian Inference',
    summary: 'Explains entropy from Boltzmann\'s microstate counting through Gibbs distributions to Shannon\'s information measure.'
  },
  {
    slug: 'bayesian-inference-reference-priors-jeffreys-priors-maximum-entropy-conjugacy-and-hierarchical-priors-a-working-notes-summary',
    title: 'Bayesian Inference - Reference Priors, Jeffreys Priors, Maximum Entropy, Conjugacy, and Hierarchical Priors - A Working Notes Summary',
    date: '2025-11-04T11:54:57Z',
    category: 'Bayesian Inference',
    summary: 'Compact derivations connecting reference, Jeffreys, maximum entropy, conjugate, and hierarchical priors for Bayesian modeling.'
  },
  {
    slug: 'bayesian-inference-bayesian-inference-cheatsheet-with-full-derivations',
    title: 'Bayesian Inference - Bayesian Inference Cheatsheet (with Full Derivations)',
    date: '2025-11-05T11:32:41Z',
    category: 'Bayesian Inference',
    summary: 'Walks through normal-model Bayesian inference with Jeffreys/reference priors, invariance, chi-square and t/F links, and conjugate plus hierarchical updates.'
  },
  {
    slug: 'bayesian-inference-bayesian-vs-frequentist-estimation-key-concepts-and-derivations',
    title: 'Bayesian Inference - Bayesian vs Frequentist Estimation: Key Concepts and Derivations',
    date: '2025-11-10T19:32:18Z',
    category: 'Bayesian Inference',
    summary: 'Bayesian and frequentist estimators average over different randomness sources while comparing estimators, posterior risk, variance, and intervals.'
  },
  {
    slug: 'bayesian-inference-bayesian-and-frequentist-risk-definitions-and-principles',
    title: 'Bayesian Inference - Bayesian and Frequentist Risk: Definitions and Principles',
    date: '2025-11-11T08:25:46Z',
    category: 'Bayesian Inference',
    summary: 'States the observation model under a prior and gives the posterior via the marginal likelihood.'
  },
  {
    slug: 'bayesian-inference-bayesian-modeling-of-neutron-star-mass-radius-inference',
    title: 'Bayesian Inference - Bayesian Modeling of Neutron Star Mass-Radius Inference',
    date: '2025-11-14T01:40:30Z',
    category: 'Bayesian Inference',
    summary: 'In the Bayesian framework, neutron star inference involves three conceptual layers.'
  },
  {
    slug: 'diffusion-random-walks-diffusion-mcmc-and-dmc',
    title: 'Diffusion - Random Walks, Diffusion, MCMC, and DMC',
    date: '2025-11-15T09:25:58Z',
    category: 'Diffusion',
    summary: 'Connects random walks, diffusion equations, DMC, and MCMC through Markov generators plus microscopic versus macroscopic viewpoints.'
  },
  {
    slug: 'diffusion-detailed-balance-random-walks-to-mcmc',
    title: 'Diffusion - Detailed Balance from Random Walks to MCMC',
    date: '2025-11-17T02:13:06.8465550Z',
    category: 'Diffusion',
    summary: 'These notes organize how random walks, diffusion, DMC, and MCMC connect through branching, continuity, and detailed balance.'
  },
  {
    slug: 'diffusion-ddpm-forward-process-variance-preservation-and-alpha-bar-t-derivation',
    title: 'Diffusion - DDPM Forward Process: Variance Preservation and Alpha-Bar t Derivation',
    date: '2025-11-17T09:39:08Z',
    category: 'Diffusion',
    summary: 'Derives the DDPM forward transition, proves variance stays at one per step, and shows how alpha_bar yields the closed-form with merged Gaussian noise.'
  },
  {
    slug: 'diffusion-part-1-vae-hvae-vdm-insights',
    title: 'Diffusion - VAE 和 HVAE (VDM 之前) · Part 1',
    date: '2025-11-20T08:48:08Z',
    category: 'Diffusion',
    summary: '总结了我们在讨论 VAE -> ELBO -> HVAE (不包含 VDM / Diffusion) 过程中形成的核心理解框架。结构分为两类内容, 并在正文中清晰标记学习笔记与洞察段落。'
  },
  {
    slug: 'diffusion-part-2-vae-variational-diffusion-model-full-notes',
    title: 'Diffusion - VAE & Variational Diffusion Model · Part 2',
    date: '2025-11-24T03:33:36Z',
    category: 'Diffusion',
    summary: '整理 VDM / DDPM 那一整段推导。'
  },
  {
    slug: 'diffusion-part-3-score-based-sde',
    title: 'Diffusion - Score Based SDE · Part 3',
    date: '2025-11-27T08:13:03Z',
    category: 'Diffusion',
    summary: '结合Probabilistic Machine Learning 第二十六章，推导score based SDE方程'
  },
  {
    slug: 'diffusion-minidiffusion-code-notes',
    title: 'Diffusion - MiniDiffusion Code Notes',
    date: '2025-11-27T13:15:00Z',
    category: 'Diffusion',
    summary: 'Code-level walkthrough of three DDPM training scripts (MNIST, CelebA, CIFAR-10) plus the shared NaiveUnet with time embedding and sampling logic.'
  },
  {
    slug: 'diffusion-stable-diffusion-memory-speed-optimization-cheatsheet',
    title: 'Diffusion - Stable Diffusion Memory & Speed Optimization Cheatsheet',
    date: '2025-12-03T04:08:15Z',
    category: 'Diffusion',
    summary: 'Cheatsheet for diffusers inference trade-offs in VRAM, speed, and quality, covering xFormers, slicing, offloading, and ToMe presets for SD1.5/SDXL.'
  },
  {
    slug: 'diffusion-part-1-vae-hvae-vdm-insights-alt',
    title: 'Diffusion - VAE & HVAE to VDM · Part 1',
    date: '2025-12-09T23:45:00Z',
    category: 'Diffusion',
    summary: 'English rewrite of Part 1 (VAE/HVAE, ELBO intuition, latent geometry) with all formulas preserved.'
  },
  {
    slug: 'diffusion-part-2-variational-diffusion-model-notes-alt',
    title: 'Diffusion - Variational Diffusion Model · Part 2',
    date: '2025-12-09T23:46:00Z',
    category: 'Diffusion',
    summary: 'English rewrite of Part 2 covering the forward chain, variational bound split, Gaussian KL, and noise MSE objective.'
  },
  {
    slug: 'diffusion-part-3-score-based-sde-notes-alt',
    title: 'Diffusion - Score-Based SDE · Part 3',
    date: '2025-12-09T23:47:00Z',
    category: 'Diffusion',
    summary: 'English rewrite of Part 3 unifying CK → FP → forward/reverse SDE → probability flow ODE and DDPM formulas.'
  },
  {
    slug: 'diffusion-from-px-to-sampling-what-ddpm-really-learns',
    title: 'Diffusion - From p(x) to Sampling: What DDPM Really Learns',
    date: '2025-12-13T00:00:00Z',
    category: 'Diffusion',
    summary: 'Clarifies that DDPM learns a sampling procedure rather than an explicit density, framing sampler-known distributions, the physics view, and joint-structure recovery.'
  },
  {
    slug: 'diffusion-delta-log-px-t-and-tweedies-formula-what-it-is-where-it-comes-from-why-it-matters',
    title: 'Diffusion - \u2207log p(x\u209C) and Tweedie\'s Formula \u2014 What It Is, Where It Comes From, Why It Matters',
    date: '2025-12-13T20:15:20.7027312Z',
    category: 'Diffusion',
    summary: 'Scope: this note only addresses \u2207log p(x\u209C) (the score at noise level t) and shows how Tweedie links the score to the posterior mean, making DDPM denoising and score learning equivalent.'
  },
  {
    slug: 'flow-matching-continuous-time-flow-notes-physical-notation-version',
    title: 'Flow Matching - Continuous-Time Flow Notes (Physical Notation Version)',
    date: '2025-12-19T03:19:12Z',
    category: 'Flow Matching',
    summary: 'Formal notes on the continuity equation, characteristic transport, ICOV, and Hutchinson divergence estimation in physical notation.'
  },

  {
    slug: 'machine-learning-system-design-designing-a-street-view-blurring-system-from-object-detection-to-production-ml',
    title: 'Machine Learning System Design - Designing a Street View Blurring System: From Object Detection to Production ML',
    date: '2025-12-27T20:04:20Z',
    category: 'Machine Learning System Design',
    summary: 'Street View blurring is not a generic object detection task.'
  },

  {
    slug: 'machine-learning-system-design-precision-recall-roc-and-metrics-for-harmful-content-detection',
    title: 'Machine Learning System Design - Precision-Recall, ROC, and Metrics for Harmful Content Detection',
    date: '2025-12-30T04:11:33Z',
    category: 'Machine Learning System Design',
    summary: 'Deep dive into PR/ROC curves and online safety metrics for harmful content detection, focusing on what each metric measures.'
  },

  {
    slug: 'machine-learning-pca-as-an-optimization-problem-and-why-idealized-collaborative-filtering-becomes-pca-via-low-rank-matrix-factorization',
    title: 'Machine Learning - PCA as an Optimization Problem - and Why Idealized Collaborative Filtering Becomes PCA (via Low-Rank Matrix Factorization)',
    date: '2025-12-30T08:58:30Z',
    category: 'Machine Learning',
    summary: 'This note captures two tightly related ideas about PCA and collaborative filtering.'
  },
  {
    slug: 'coding-cpp-functor-usage-summary',
    title: 'Coding - C++ Functor (仿函数/函数对象) 用法总结',
    date: '2026-02-05T00:51:03Z',
    category: 'Coding',
    summary: 'Functor (仿函数), 即函数对象 (Function Object), 是指重载了 operator() 操作符的类或结构体对象. 它们可以像函数一样被调用, 但比普通函数功能更强大、更灵活.'
  },
  {
    slug: 'coding-cpp-move-semantics-core-guide',
    title: 'Coding - C++ 移动语义 (Move Semantics) 核心指南',
    date: '2026-02-05T00:56:51Z',
    category: 'Coding',
    summary: '在 C++ 中, std::move 配合不同的函数参数写法, 会有完全不同的行为. 这是移动语义中最关键的概念.'
  },
  {
    slug: 'coding-cpp-concurrent-queue-thread-pool-deep-dive-750-790',
    title: 'Coding - C++ 并发队列与线程池深度解析 (750-790)',
    date: '2026-02-05T01:07:22Z',
    category: 'Coding',
    summary: '本笔记深入解析了 C++ 并发队列从基础到高性能任务窃取模式的演进过程, 并对线程池 单队列与多队列设计进行了对比分析.'
  }
];


参照论文: Yang Song, Diederik P. Kingma, [How to Train Your Energy-Based Models](https://arxiv.org/abs/2101.03288) (2021). 文中 "论文 (3)-(6) 式" 指这篇论文的公式编号.

记号: 模型 $p_{\beta,\theta}(x) = e^{-\beta f_\theta(x)}/Z(\beta, \theta)$, 能量 $E_\theta(x) = \beta f_\theta(x)$, 数据集 $x_1, \dots, x_M$, 数据平均 $\bar f_\theta = \frac{1}{M}\sum_m f_\theta(x_m)$.

## 一. 目标函数: 数据和模型分开写

数据本身没有可算的概率, 对数据只做一件事: 每个样本算能量, 取平均. 所以目标函数写成

$$
g(\beta, \theta) = \underbrace{\frac{1}{M}\sum_{m=1}^{M} E_\theta(x_m)}_{\text{只用数据}} + \underbrace{\ln Z(\beta, \theta)}_{\text{只用模型}},
$$

训练就是最小化 $g$.

- **第一项**: 只用到数据. 每个真实样本算能量, 取平均.
- **第二项**: 不碰数据, 只由参数决定, 是模型对所有可能样本的求和.

含义: 压低真实样本的能量, 同时不让 $\ln Z$ 变大. 只压第一项会把所有样本能量一起压低, $Z$ 随之增大, 第二项会惩罚这一点.

**与 "最大似然" 的关系**: 因为 $\ln p_{\text{模型}}(x) = -E_\theta(x) - \ln Z$, 有

$$
\frac{1}{M}\sum_m \ln p_{\text{模型}}(x_m) = -g(\beta, \theta).
$$

$\mathbb{E}_{\text{数据}}[\ln p]$ 只是把上面两项打包的写法: 函数是模型的, 代入的点是数据. 这是计算结果, 不是定义: 最大似然由 Fisher 独立定义为 "让观测数据出现概率最大", 展开后恰好等于 $-g$.

### 哪里用数据, 哪里用模型

| 量 | 用谁的函数 | 代入哪些 $x$ | 需要采样 |
|---|---|---|---|
| $\frac{1}{M}\sum_m E_\theta(x_m)$ | 模型 | 真实数据 | 否 |
| $\ln Z$ | 模型 | 所有可能的 $x$ | (算不了) |
| $\langle \nabla_\theta E_\theta \rangle_{\text{数据}}$ | 模型 | 真实数据 | 否 |
| $\langle \nabla_\theta E_\theta \rangle_{\text{模型}}$ | 模型 | 从模型抽的样本 | 是 (MCMC) |

函数永远是模型的; 区别只在于代入真实数据, 还是代入模型生成的样本. $\ln Z$ 本身算不出, 但它的梯度等于第四行, 可以靠采样估计.

## 二. KL 散度

### 定义与非负性

$$
D_{KL}(q \| p) = \sum_x q(x) \ln \frac{q(x)}{p(x)} \ge 0,
$$

等号当且仅当 $q = p$. 证明: 用 $\ln u \le u - 1$,

$$
-D_{KL} = \sum_x q \ln \frac{p}{q} \le \sum_x q \left( \frac{p}{q} - 1 \right) = \sum_x p - \sum_x q = 0.
$$

### 核心等式

设 $p = p_{\beta^\ast, \theta}$ 满足约束 ($\langle f_\theta \rangle_p = \bar f_\theta$), $q$ 是任何同样满足约束的分布 ($\langle f_\theta \rangle_q = \bar f_\theta$). 则

$$
D_{KL}(q \| p) = \sum_x q \ln q - \sum_x q \ln p = -S(q) + \beta^\ast \langle f_\theta \rangle_q + \ln Z = -S(q) + \beta^\ast \bar f_\theta + \ln Z.
$$

而 $\beta^\ast \bar f_\theta + \ln Z = S(p)$, 所以

$$
\boxed{D_{KL}(q \| p) = S(p) - S(q)}
$$

### 用法 1: 对 $\beta$, 最大熵

$D_{KL} \ge 0 \Rightarrow S(q) \le S(p)$ 对所有满足约束的 $q$ 成立. 所以 $p_{\beta^\ast}$ 是约束下熵最大的分布, 且 $g(\beta^\ast) = S(p_{\beta^\ast})$ 是 $g$ 的最小值: 核心等式的推导对任意 $\beta$ 都成立, 即 $D_{KL}(q \| p_\beta) = g(\beta) - S(q) \ge 0$, 取 $q = p_{\beta^\ast}$ 得 $g(\beta) \ge S(p_{\beta^\ast}) = g(\beta^\ast)$.

### 用法 2: 对 $\theta$, 拟合数据

取 $q = p_{\text{数据}}$. 它满足约束, 因为 $\bar f_\theta$ 就是按数据定义的. 于是

$$
D_{KL}(p_{\text{数据}} \| p_{\text{模型}}) = S(p_{\text{模型}}) - S(p_{\text{数据}}).
$$

- 模型熵永远不低于数据熵 (KL $\ge 0$), 只能从上方逼近;
- 数据熵与 $\theta$ 无关, 所以对 $\theta$ 最小化 $g(\beta^\ast, \theta) = S(p_{\text{模型}})$, 严格等价于最小化到数据的 KL 散度.

这里只需承认 "数据来自某个分布", 不需要算出它的值.

## 三. 为什么最小化 $g$ 是对的

最小化 $g$ 的理由不来自 "似然" 这个名字, 而来自两个独立的论证, 再加上一个独立定义的原则恰好与之一致:

| 原则 | 作用于 | 出发点 |
|---|---|---|
| 最大熵 | $\beta$ | 不多做假设 (Jaynes) |
| 最小 KL | $\theta$ | 离数据最近 (信息论) |
| 最大似然 | 全部参数 | 让观测数据最可能 (Fisher) |

三者落到同一个目标: 最小化 $g$. 计算上就是统计课里的做法: 对参数求导, 令其为零; 对指数族, 结果总是 "特征的模型平均 = 数据平均".

## 四. 两个阶段总览

1. **熵最大 → 定形式.** 在约束下对分布 $p$ 最大化熵, 得到 $p_\theta = e^{-E_\theta}/Z_\theta$. 这一步在推导中解析完成, 训练时不再重做.
2. **极大似然 → 找参数.** 在这个形式里找参数, 三种等价说法:

$$
\text{最大化 } \frac{1}{M}\sum_m \log p_\theta(x_m) \iff \text{最小化 } g = \langle E_\theta \rangle_{\text{数据}} + \ln Z_\theta \iff \text{最小化 } D_{KL}(\hat p \,\|\, p_\theta).
$$

约束满足时 $g$ 等于模型的熵, 所以第 2 步是对参数让模型熵最小. 极大似然对应的是这个 "最小", 不是熵最大. 其中起 $\beta$ 作用的参数方向, 顺带保证第 1 步的约束成立 (模型平均 = 数据平均).

训练用梯度下降完成第 2 步: $\theta \leftarrow \theta - \eta \bigl( \langle \nabla_\theta E_\theta \rangle_{\text{数据}} - \langle \nabla_\theta E_\theta \rangle_{\text{模型}} \bigr)$, 模型平均靠 MCMC 采样估计 (见第五节).

## 五. 从最优条件到训练算法

### 5.1 合并 $\beta$ 和 $\theta$

令 $E_\theta(x) = \beta f_\theta(x)$. 训练笔记第 4 步 (对 $\beta$) 和第 5 步 (对 $\theta$) 的条件都可写成对 $E$ 求导:

- 第 4 步 (对 $\beta$): $\dfrac{\partial E}{\partial \beta} = f_\theta$, 条件为 $\left\langle \dfrac{\partial E}{\partial \beta} \right\rangle_{\text{数据}} = \left\langle \dfrac{\partial E}{\partial \beta} \right\rangle_{\text{模型}}$, 即 $\langle f_\theta \rangle_{\text{数据}} = \langle f_\theta \rangle_{\text{模型}}$
- 第 5 步 (对 $\theta$): $\dfrac{\partial E}{\partial \theta} = \beta \dfrac{\partial f_\theta}{\partial \theta}$, 条件为 $\left\langle \dfrac{\partial E}{\partial \theta} \right\rangle_{\text{数据}} = \left\langle \dfrac{\partial E}{\partial \theta} \right\rangle_{\text{模型}}$ (两边 $\beta$ 约掉)

把 $\beta$ 视为参数的一个分量 (通常就是网络最后一层决定能量整体倍数的权重), 全部参数记作 $\theta$, 两条统一为

$$
\left\langle \frac{\partial E_\theta}{\partial \theta_k} \right\rangle_{\text{数据}} = \left\langle \frac{\partial E_\theta}{\partial \theta_k} \right\rangle_{\text{模型}} \quad \text{对每个 } k \qquad \iff \qquad \nabla_\theta g = 0.
$$

第 4 步的约束没有消失, 它是 "对起 $\beta$ 作用的那个参数梯度为零" 这一条, 收敛时自动满足, 不需要单独施加.

### 5.2 从 "导数为零" 到 "沿梯度走"

- 训练笔记第 4, 5 步给出的是**终点的条件** ($\nabla_\theta g = 0$).
- 这些方程无法直接求解: 参数众多, 方程耦合且非线性, 模型平均也算不出.
- 改用**梯度下降**: 从某个参数出发, 计算当前梯度, 向反方向走一小步, 重复, 直到梯度为零.

每一步用的梯度就是条件的左边减右边:

$$
\nabla_\theta g = \underbrace{\langle \nabla_\theta E_\theta \rangle_{\text{数据}}}_{A} - \underbrace{\langle \nabla_\theta E_\theta \rangle_{\text{模型}}}_{B}.
$$

训练过程中 $A \ne B$, 两者之差推动参数; 收敛时 $A = B$, 第 4, 5 步的条件同时成立.

(单参数例子: $\beta \leftarrow \beta - \eta (\bar f - \langle f \rangle_\beta)$. 模型白像素过多时 $\langle f \rangle_\beta > \bar f$, $\beta$ 增大; 最终停在 $\beta = \ln 3$.)

### 5.3 两种梯度

| | 对谁求导 | 用途 | $Z$ |
|---|---|---|---|
| $\nabla_\theta E_\theta$ | 参数 | 训练: 算 $A$, $B$ | 在 $g$ 里, 梯度需采样估计 |
| $\nabla_x E_\theta$ | 图片 | 采样: Langevin 改图 | 对 $x$ 求导时消失 |

### 5.4 训练循环

每一步:

1. **算 $A$**: 一批真实样本, 对参数求 $E_\theta$ 的梯度, 取平均.
2. **抽模型样本**: 从噪声 (或上一轮的样本) 出发跑 $K$ 步 Langevin, $x \leftarrow x - \frac{\epsilon^2}{2} \nabla_x E_\theta(x) + \epsilon z$, 参数不动.
3. **算 $B$**: 对这些样本求 $E_\theta$ 关于参数的梯度, 取平均.
4. **更新**: $\theta \leftarrow \theta - \eta (A - B)$. 效果是压低真实样本的能量, 抬高模型样本的能量.
5. 重复, 直到 $A \approx B$.

**代码中的写法**: 定义替代损失

$$
\text{loss} = \frac{1}{M}\sum_m E_\theta(x_m) - \frac{1}{N}\sum_n E_\theta(\tilde x_n),
$$

$\tilde x_n$ 视为常数不反传. 它的数值没有意义 (不等于 $g$), 但关于参数的梯度正好是 $A - B$.

### 5.5 实际中的近似

每步都把链跑到收敛太贵, 于是:

- **CD**: 链从数据点出发, 只走几步;
- **PCD**: 链不重启, 延续上一轮的位置;
- **回放缓冲**: 保存历史样本, 从中随机初始化新链.

代价: 样本不严格服从 $p_\theta$, $B$ 的估计有偏, 模型可能学不准 (远离数据, 链未到达的区域可能残留虚假的低能量).

## 六. 梯度的每一项到底怎么算

本节符号: 数据点 $x_1, \dots, x_M$; **所有可能的状态** $s_1, \dots, s_N$ (例如 $10 \times 10$ 黑白图, $N = 2^{100}$, 绝大多数从未在数据中出现). $s$ 不是数据点. $A$, $B$ 沿用 5.2 节.

### 6.1 最小化 $g$ = 最大化 $\log p$ 的数据平均

由 $p_\theta = e^{-E_\theta}/Z_\theta$ 取对数, $\log p_\theta(x) = -E_\theta(x) - \ln Z_\theta$, 对数据点平均 ($\ln Z$ 与 $x$ 无关, 平均后不变):

$$
\frac{1}{M}\sum_m \log p_\theta(x_m) = -\langle E_\theta \rangle_{\text{数据}} - \ln Z_\theta = -g.
$$

### 6.2 论文 (3) 式是单点版本

$$
\nabla_\theta \log p_\theta(x) = -\nabla_\theta E_\theta(x) - \nabla_\theta \log Z_\theta,
$$

这里 $x$ 是一个点, 没有平均. 与平均版的关系只有一步: **求导与求平均可交换**,

$$
\nabla_\theta \frac{1}{M}\sum_m \log p_\theta(x_m) = \frac{1}{M}\sum_m \nabla_\theta \log p_\theta(x_m).
$$

即把 (3) 式在每个数据点上算一遍再平均. 第一项平均后是 $-A$; 第二项与 $x$ 无关, 平均后不变.

### 6.3 $\nabla_\theta \ln Z$ 为什么是模型平均

$Z_\theta = \sum_n e^{-E_\theta(s_n)}$ 对**所有状态**求和, 与数据无关. 求导:

$$
\nabla_\theta \ln Z_\theta = \frac{1}{Z_\theta}\sum_n e^{-E_\theta(s_n)} \bigl( -\nabla_\theta E_\theta(s_n) \bigr) = -\sum_n \underbrace{\frac{e^{-E_\theta(s_n)}}{Z_\theta}}_{p_\theta(s_n)} \nabla_\theta E_\theta(s_n) = -B.
$$

权重 $p_\theta(s_n)$ 不是人为选的, 是求导时自动出现的. 合起来 $\nabla_\theta g = A - B$.

**不能只对 $E$ 求导, 丢掉 $\ln Z$ 项**: 那样只是不断压低数据点的能量, 网络可以把所有地方的能量一起压低, 一路降到 $-\infty$. $-B$ 项的作用是把模型偏爱, 但数据里没有的地方的能量往上抬.

### 6.4 最笨的精确算法 (不抽样, 不分批)

每一轮:

1. **算 $A$**: 对每个数据点 $x_m$, 前向得到数 $E_\theta(x_m)$, 反传得到 $d$ 维向量 $\nabla_\theta E_\theta(x_m)$; $M$ 个向量求和除以 $M$.
2. **算 $B$**: 对每个状态 $s_n$, 前向得 $E_\theta(s_n)$, 反传得 $\nabla_\theta E_\theta(s_n)$; 再算 $w_n = e^{-E_\theta(s_n)}$, $Z = \sum_n w_n$, $p_n = w_n / Z$; 最后 $B = \sum_n p_n \nabla_\theta E_\theta(s_n)$.
3. **合成**: $\nabla_\theta g = A - B$ ($\log p$ 平均的梯度是 $-A + B$).
4. **更新**: $\theta \leftarrow \theta - \eta (A - B)$, 回到 1. $\theta$ 变了, $A$, $B$ 都要重算.

$A = B$ 时停止. 这与 5.2 节完全是同一个算法, 只是把每一步展开写. 实际做不了的只有第 2 步: $N$ 太大.

### 6.5 为什么 $B$ 不能用数据算

把数据平均中相同的点归并 (状态 $s_n$ 在数据中出现 $c_n$ 次):

$$
A = \sum_n \frac{c_n}{M} \nabla_\theta E_\theta(s_n), \qquad B = \sum_n p_\theta(s_n)\, \nabla_\theta E_\theta(s_n).
$$

形式相同, **权重不同**: 一个是数据中的出现比例 (固定), 一个是当前模型给的概率 (随 $\theta$ 变).

- **$1/M$ 平均何时正确**: 当这些点恰好按你想要的权重抽出来时. 数据点不是从 $p_\theta$ 抽的, 所以对它们平均得到的是 $A$, 不是 $B$. 若硬用数据算 $B$, 则 $A - B \equiv 0$, 网络什么也学不到.
- **为何必须遍历所有状态**: $B$ 的每一项都需要 $p_\theta(s_n)$, 包括数据中从未出现的状态, 而数据对这些状态的 $p_\theta$ 不提供任何信息. 精确计算 $B$ 只有两条路: 遍历所有状态, 或从 $p_\theta$ 抽样.
- **与 $\bar f_\theta$ 的对照**: 最大熵约束 $\sum_x p(x) f_\theta(x) = \bar f_\theta$ 中, 右边 $\bar f_\theta = \frac{1}{M}\sum_m f_\theta(x_m)$ 按定义就是数据平均 (数据侧), 左边是模型平均 (模型侧). $A \leftrightarrow \bar f_\theta$, $B \leftrightarrow$ 约束左边.
- **"模型平均不就等于数据平均吗"**: 那是**要求** (约束, 训练终点), 不是对任意 $\theta$ 自动成立. 训练中两者不等, 差就是梯度. 用 "它们相等" 去算 $B$ 等于先假设训练已完成.

### 6.6 论文 (4) 式: 用模型样本估计 $B$

从 $p_\theta$ 抽 $K$ 个样本 $\tilde x_1, \dots, \tilde x_K$:

$$
B \approx \frac{1}{K}\sum_k \nabla_\theta E_\theta(\tilde x_k)
$$

(论文写的是 $K = 1$). $K \to \infty$ 时精确.

- **必须按 $p_\theta$ 抽**, 不是均匀乱抽. 按 $p_\theta$ 抽时, 各状态出现的比例自动接近 $p_\theta(s)$, 故直接 $1/K$ 平均即可; 若均匀抽, 还得乘权重 $p_\theta(s)$, 又需要 $Z$.
- 实际 $K$ 很小, 单轮估计有噪声, 多轮更新中大体抵消 (与 minibatch 同理).
- 实际训练每轮也只取 $M_{\text{批}}$ 个数据点 (例如 64 个) 代替全部 $M$ 个估计 $A$, 即随机梯度下降. 全量时 $M_{\text{批}} = M$, 其他不变.

带样本的更新式:

$$
\theta \leftarrow \theta - \eta \left[ \frac{1}{M}\sum_m \nabla_\theta E_\theta(x_m) - \frac{1}{K}\sum_k \nabla_\theta E_\theta(\tilde x_k) \right].
$$

## 七. 论文 (5)(6) 式: 怎么从 $p_\theta$ 抽样

### 7.1 (5) 式: 对 $x$ 求导, $Z$ 消失

$$
\nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x) - \underbrace{\nabla_x \log Z_\theta}_{=0} = -\nabla_x E_\theta(x).
$$

$Z_\theta$ 只依赖 $\theta$, 不依赖 $x$. 对比 (3) 式: 对 $\theta$ 求导时 $\log Z$ 不消失.

**(5) 式的意义**: 计算上直接写 $-\nabla_x E_\theta$ 就够了. 它的作用是把两件事接起来: Langevin 是对**任意**分布都成立的通用采样算法, 只需要 $\nabla_x \log p$ (称为 score); (5) 式说明对 EBM 这个量可算, 所以 Langevin 可直接用. (这也是论文第 4 节 score matching 和扩散模型的起点: 干脆直接学 score.)

### 7.2 (6) 式: Langevin 迭代

从随机图 $x^0$ 出发反复执行

$$
x^{k+1} = x^k + \frac{\epsilon^2}{2} \nabla_x \log p_\theta(x^k) + \epsilon z^k, \qquad z^k \sim \mathcal{N}(0, I).
$$

每步改图, 网络 $\theta$ 不动. 梯度项往高概率处挪; 噪声项防止滑到最低点停住. 只有梯度项 = 优化, 得到同一张图, 不是抽样.

**用在两处**: 训练中每轮都要采样 (为了算 $B$); 训练后用来生成新图 (inference).

### 7.3 为什么稳态就是 $p_\theta$

FP 证明 Langevin 的稳态正比于 $e^{-E_\theta}$, 归一化后就是 $e^{-E_\theta}/Z = p_\theta$. 注意 $E_\theta = -\log p_\theta - \log Z$, 与 $-\log p_\theta$ 差常数, 常数对 $x$ 求导为零, 不影响每一步和稳态形状. 所以跑足够久, 抽出的点服从 $p_\theta$.

## 八. Fokker-Planck 方程

本节先在一维里完整推导 FP, 最后再说多维和它的两种用法. 记号约定: 概率密度写成 $p(x, t)$, $x$ 与 $t$ 都是自变量, 地位相同.

### 8.1 设定: 一步的随机规则

时间按步长 $\Delta t$ 推进. 粒子在时刻 $t$ 位于 $x$, 下一时刻 $t + \Delta t$ 的位置为

$$
x' = x + \Delta x, \qquad \Delta x = b(x)\, \Delta t + \sqrt{2D\, \Delta t}\, z,
$$

其中 $z$ 是每步独立抽取的随机数, 满足 $\langle z \rangle = 0$, $\langle z^2 \rangle = 1$ (默认取标准高斯, 8.4 节说明高斯并非必要). $b(x)$ 称为漂移, $D > 0$ 称为扩散系数.

**与 (6) 式的关系**: 取 $b = -E'(x)$, $D = 1$, $\Delta t = \epsilon^2/2$, 则 $\sqrt{2D\Delta t} = \epsilon$, 规则变为

$$
x' = x - \frac{\epsilon^2}{2} E'(x) + \epsilon\, z,
$$

即 Langevin 迭代.

**目标**: 求密度 $p(x, t)$ 满足的方程.

### 8.2 转移核与转移核方程

**转移核.** 固定起点 $x$, $x'$ 仍是随机的 (随机性来自 $z$). 记 $T(x \to x')$ 为 $x'$ 的概率密度. 当 $z$ 是标准高斯时, $x'$ 是确定的数 $x + b(x)\Delta t$ 加上 $\sqrt{2D\Delta t}$ 倍的标准高斯, 所以 $x'$ 服从均值 $x + b(x)\Delta t$, 方差 $2D\Delta t$ 的高斯:

$$
T(x \to x') = \frac{1}{\sqrt{4\pi D\, \Delta t}} \exp\left[ -\frac{\bigl( x' - x - b(x)\Delta t \bigr)^2}{4D\, \Delta t} \right].
$$

它对 $x'$ 积分为 1.

**转移核方程.** 由全概率公式, $t + \Delta t$ 时刻位于 $x'$ 的密度, 等于 "$t$ 时刻位于 $x$" 与 "从 $x$ 一步到 $x'$" 的乘积对所有 $x$ 积分:

$$
p(x', t + \Delta t) = \int p(x, t)\, T(x \to x')\, dx. \tag{8.1}
$$

(两种理解等价: $p(x, t)$ 可以看成一大群独立粒子在 $x$ 附近的比例, 也可以看成单个粒子位于 $x$ 的概率密度.)

### 8.3 从 (8.1) 推出 FP

**第 1 步: 引入检验函数.** 直接在 (8.1) 里对 $\Delta t$ 展开不方便, 因为 $T$ 在 $\Delta t \to 0$ 时趋于 $\delta(x' - x)$. 改为取任意一个光滑, 在无穷远处为零 (例如紧支撑) 的函数 $\varphi$, 在 (8.1) 两边乘 $\varphi(x')$ 并对 $x'$ 积分:

$$
\int \varphi(x')\, p(x', t + \Delta t)\, dx' = \int p(x, t) \left[ \int \varphi(x')\, T(x \to x')\, dx' \right] dx.
$$

右边交换了积分次序. 方括号是 "从 $x$ 出发走一步后 $\varphi$ 的平均值", 即

$$
\int \varphi(x')\, T(x \to x')\, dx' = \bigl\langle \varphi(x + \Delta x) \bigr\rangle,
$$

其中平均是对 $z$ 取的, $x$ 固定. 左边的积分变量 $x'$ 只是哑变量, 改写成 $x$. 于是

$$
\int \varphi(x)\, p(x, t + \Delta t)\, dx = \int p(x, t)\, \bigl\langle \varphi(x + \Delta x) \bigr\rangle\, dx. \tag{8.2}
$$

**第 2 步: $\Delta x$ 的各阶矩.** 记 $\sigma = \sqrt{2D\Delta t}$, 则 $\Delta x = b\Delta t + \sigma z$. 逐个计算:

$$
\langle \Delta x \rangle = b\, \Delta t + \sigma \langle z \rangle = b\, \Delta t,
$$

$$
\langle \Delta x^2 \rangle = b^2 \Delta t^2 + 2b\, \Delta t\, \sigma \langle z \rangle + \sigma^2 \langle z^2 \rangle = 2D\, \Delta t + b^2 \Delta t^2,
$$

$$
\langle |\Delta x|^3 \rangle \le 4 \bigl( |b|^3 \Delta t^3 + \sigma^3 \langle |z|^3 \rangle \bigr) = O(\Delta t^{3/2}).
$$

最后一式用了 $|a + c|^3 \le 4(|a|^3 + |c|^3)$, 并要求 $\langle |z|^3 \rangle$ 有限. 要点: $\sigma \propto \sqrt{\Delta t}$, 所以 $\sigma^2$ 与 $b\Delta t$ 同为一阶小量, 三次方起是更高阶的小量.

**第 3 步: 泰勒展开.** 对固定的 $x$, 按带拉格朗日余项的泰勒公式,

$$
\varphi(x + \Delta x) = \varphi(x) + \varphi'(x)\, \Delta x + \frac{1}{2}\varphi''(x)\, \Delta x^2 + \frac{1}{6}\varphi'''(\xi)\, \Delta x^3,
$$

$\xi$ 介于 $x$ 与 $x + \Delta x$ 之间. 对 $z$ 取平均, 代入第 2 步:

$$
\bigl\langle \varphi(x + \Delta x) \bigr\rangle = \varphi(x) + \Delta t \Bigl[ b(x)\, \varphi'(x) + D\, \varphi''(x) \Bigr] + R(x),
$$

其中余项

$$
|R(x)| \le \frac{1}{2} |\varphi''(x)|\, b^2 \Delta t^2 + \frac{1}{6} \sup |\varphi'''|\, \langle |\Delta x|^3 \rangle = O(\Delta t^{3/2}).
$$

(这里假设 $b$ 有界, 使 $O(\cdot)$ 对 $x$ 一致.)

**第 4 步: 代回 (8.2), 取极限.** 右边变为

$$
\int p(x, t)\, \varphi(x)\, dx + \Delta t \int p(x, t) \Bigl[ b\, \varphi' + D\, \varphi'' \Bigr] dx + O(\Delta t^{3/2}).
$$

把第一项移到左边, 两边除以 $\Delta t$:

$$
\int \varphi(x)\, \frac{p(x, t + \Delta t) - p(x, t)}{\Delta t}\, dx = \int p(x, t) \Bigl[ b(x)\, \varphi'(x) + D\, \varphi''(x) \Bigr] dx + O(\Delta t^{1/2}).
$$

令 $\Delta t \to 0$, 左边的差商变为 $\partial p / \partial t$:

$$
\int \varphi(x)\, \frac{\partial p(x, t)}{\partial t}\, dx = \int p(x, t) \Bigl[ b(x)\, \varphi'(x) + D\, \varphi''(x) \Bigr] dx. \tag{8.3}
$$

**第 5 步: 分部积分.** 把右边对 $\varphi$ 的导数移到其余因子上. $\varphi$ 在无穷远处为零, 边界项消失:

$$
\int p\, b\, \varphi'\, dx = -\int \varphi\, \frac{\partial (b\, p)}{\partial x}\, dx, \qquad \int p\, D\, \varphi''\, dx = \int \varphi\, D\, \frac{\partial^2 p}{\partial x^2}\, dx.
$$

(第二式分部积分两次, 两次的负号相消.) 代入 (8.3) 并移项:

$$
\int \varphi(x) \left[ \frac{\partial p}{\partial t} + \frac{\partial (b\, p)}{\partial x} - D\, \frac{\partial^2 p}{\partial x^2} \right] dx = 0.
$$

**第 6 步: 去掉 $\varphi$.** 上式对一切检验函数 $\varphi$ 成立, 故方括号恒为零:

$$
\boxed{\frac{\partial p}{\partial t} = -\frac{\partial}{\partial x}(b\, p) + D\, \frac{\partial^2 p}{\partial x^2}}
$$

这就是 Fokker-Planck 方程.

**代入 Langevin** ($b = -E'$, $D = 1$):

$$
\frac{\partial p}{\partial t} = \frac{\partial}{\partial x} \left( p\, E' + \frac{\partial p}{\partial x} \right),
$$

与 MCMC 笔记中的式子一致.

**多维**: $\Delta x$ 换成向量, $\langle \Delta x \rangle = b\, \Delta t$, $\langle \Delta x\, \Delta x^\top \rangle = 2D\, \Delta t\, I + O(\Delta t^2)$, 同样的六步给出

$$
\frac{\partial p}{\partial t} = -\nabla \cdot (b\, p) + D\, \nabla^2 p.
$$

**小结**: 随机规则 → 转移核 → 转移核方程 (8.1) → 检验函数消去 δ 函数 → 小步长下只剩前两阶矩 → FP. 漂移项来自一阶矩, 扩散项 (二阶导数) 来自二阶矩.

### 8.4 高斯噪声其实没用到

8.3 节对 $z$ 只用了: $\langle z \rangle = 0$, $\langle z^2 \rangle = 1$, $\langle |z|^3 \rangle$ 有限. 均匀分布, $\pm 1$ 硬币等也推出同一个 FP; 只有 8.2 节转移核的显式公式用到了高斯.

**原因是中心极限定理**: 有限时间被切成很多小步, 噪声累加; 按 Kardar 第 2 章, 第 $n$ 阶累积量按 $N^{1 - n/2}$ 标度, 三阶以上消失, 只剩均值和方差. 8.3 节第 2, 3 步把三阶以上归入余项, 与此是同一件事.

**高斯真正需要的地方**: 步长有限时 (转移核的显式公式只对高斯成立; MALA 的 Metropolis 修正要写出 $T$); 以及方便: 好抽, 好写, 对应布朗运动.

### 8.5 两种用法: 验证与设计

**验证 (MCMC 笔记的顺序)**: 给定随机规则 → 按 8.3 节得到 FP → 检查目标分布是否为稳态. 以 Langevin 为例, 代入 $p = e^{-E}/Z$, 有 $\partial p / \partial x = -p\, E'$, 故

$$
p\, E' + \frac{\partial p}{\partial x} = 0 \quad \Rightarrow \quad \frac{\partial p}{\partial t} = 0.
$$

**设计**: 先定目标 $p = e^{-E}/Z$, 反求随机规则. 把一般的 FP 写成

$$
\frac{\partial p}{\partial t} = \frac{\partial}{\partial x} \left( -b\, p + D\, \frac{\partial p}{\partial x} \right).
$$

代入 $\partial p / \partial x = -p\, E'$, 括号变为 $-p\, (b + D\, E')$. 取 $b = -D\, E'$ 即使括号为零, $p$ 是稳态. 再取 $D = 1$, 得 $b = -E'$; 离散化时令 $\sqrt{2\Delta t} = \epsilon$, 即 $\Delta t = \epsilon^2/2$, 就得到 (6) 式. 梯度前的系数 $\epsilon^2/2$ 由此而来.

两种用法依赖同一个对应关系 (随机规则 ↔ FP), 方向相反而已.

## 九. 采样算法为什么得到 $p$: Metropolis, Langevin 与 MALA

### 9.1 走路为什么等效于从 $p$ 抽样

- 一次运行得到一个点; "服从 $p$" 说的是独立重复很多次的统计. 第 $k$ 步位置 $x^k$ 的分布记作 $p_k$, $p_0$ 是起点分布, 与 $p$ 无关.
- 走路规则由转移概率 $T(x \to y)$ 刻画, 分布按 $p_{k+1}(y) = \sum_x p_k(x)\, T(x \to y)$ 演化.
- 规则设计成以 $p$ 为不动点 (细致平衡 ⇒ 全局平衡, 见 MCMC 笔记第 4 节).
- 遍历性保证从任意起点 $p_k \to p$; $D_{KL}(p_k \| p)$ 随 $k$ 单调不增.
- 所以走够 $K$ 步, $x^K$ 近似是从 $p$ 抽出的一个点.

### 9.2 Metropolis: 从算法读出 $T$, 再验证细致平衡

**算法 2' Metropolis 采样**

**输入**: 能量网络 $E_\theta$ ($\theta$ 固定), 步长 $\sigma$, 步数 $K$

1. 抽初始点 $x^0 \sim \mathcal{N}(0, I_d)$.
2. 对 $k = 0, 1, \dots, K - 1$ 循环
3. 抽噪声 $z^k \sim \mathcal{N}(0, I_d)$, 提议 $y = x^k + \sigma z^k$
4. 抽 $u \sim \mathrm{U}(0, 1)$
5. 若 $u < \min\bigl(1, e^{-E_\theta(y) + E_\theta(x^k)}\bigr)$, 则 $x^{k+1} = y$; 否则 $x^{k+1} = x^k$
6. 结束循环
7. 返回 $\tilde x = x^K$

**第 3 行 = 提议概率 $q$**: $y$ 服从以 $x$ 为中心, 方差 $\sigma^2$ 的高斯,

$$
q(x \to y) = \frac{1}{(2\pi\sigma^2)^{d/2}} \exp\left[ -\frac{\lVert y - x \rVert^2}{2\sigma^2} \right],
$$

只依赖 $\lVert y - x \rVert$, 故对称: $q(x \to y) = q(y \to x)$.

**第 4-5 行 = 接受概率 $A$**: $u$ 均匀分布时, "$u < a$" 的概率恰为 $a$, 所以这是 "以概率 $a$ 接受" 的标准实现. 又 $e^{-E_\theta(y) + E_\theta(x)} = p_\theta(y)/p_\theta(x)$ ($Z$ 约掉), 故 $A(x \to y) = \min\bigl(1, p_\theta(y)/p_\theta(x)\bigr)$.

**转移概率**: 提议与接受依次独立发生,

$$
T(x \to y) = q(x \to y)\, A(x \to y) \quad (y \ne x), \qquad T(x \to x) = 1 - \sum_{y \ne x} q(x \to y)\, A(x \to y).
$$

**验证细致平衡** $p(x) T(x \to y) = p(y) T(y \to x)$:

- $x = y$: 两边相同, 自动成立, 所以留在原地那一项不用管.
- $x \ne y$: $q$ 对称约掉, 只需 $p(x) A(x \to y) = p(y) A(y \to x)$. 而

$$
p(x) \min\left(1, \frac{p(y)}{p(x)}\right) = \min\bigl(p(x), p(y)\bigr)
$$

对 $x, y$ 对称, 得证.

**说明**:

- 是 "推出" 不是 "等价": 满足细致平衡的规则不止 Metropolis (如 $A = \frac{p(y)}{p(x) + p(y)}$ 也行).
- 提议不对称时, 接受概率改为 $\min\left(1, \frac{p(y) q(y \to x)}{p(x) q(x \to y)}\right)$, 同理 $p(x) q(x \to y) A(x \to y) = \min\bigl( p(x) q(x \to y), p(y) q(y \to x) \bigr)$ 对称. 这就是 Metropolis-Hastings.
- 连续状态: 留在原地是 $y = x$ 处的点质量, 同样自动满足, 验证只看 $y \ne x$.

### 9.3 提议概率的作用

- 正确性由接受步保证, 对任意 $q$ 都成立; $q$ 只决定快慢.
- 步长太小: 几乎全接受但挪得慢; 太大: 几乎全拒绝.
- 快慢的关键是提议是否用上了 $p$ 的信息 (梯度, 条件分布, 近似分布). 用了信息的提议一般依赖当前位置, 来回不对称, 所以需要 MH 的修正因子.
- 例子: MALA (梯度提议); Gibbs 采样 ($q = p(y_i \mid x_{-i})$, 接受比恒为 1, 是 MH 特例); 独立提议 $q(x \to y) = g(y)$.
- 高维中盲目提议几乎总让能量升高, 步长须随维数急剧缩小 (随机游走 Metropolis 约 $d^{-1/2}$, MALA 约 $d^{-1/6}$; 换成方差就是 $d^{-1}$ 和 $d^{-1/3}$).

### 9.4 Metropolis 的小步长极限就是 Langevin

提议 $y = x + \sigma z$, $A = \min(1, e^{-\Delta E})$, $\Delta E \approx \sigma \nabla E \cdot z$, 小 $\sigma$ 时 $A \approx 1 - (\sigma \nabla E \cdot z)_+$. 一步位移为 $\sigma z$ (接受) 或 0 (拒绝):

$$
\langle \Delta x \rangle \approx -\sigma^2 \bigl\langle z\, (\nabla E \cdot z)_+ \bigr\rangle = -\frac{\sigma^2}{2} \nabla E, \qquad \langle \Delta x\, \Delta x^\top \rangle \approx \sigma^2 I.
$$

(用 $(u)_+ = \frac{1}{2}(u + |u|)$, $\langle z (a \cdot z) \rangle = a$, $\langle z |a \cdot z| \rangle = 0$.) 对照 8.3 节, 取 $\Delta t = \sigma^2/2$ 得 $b = -\nabla E$, $D = 1$, 正是 Langevin 的 FP.

含义: 盲目提议只贡献扩散; 往低能量走的漂移是接受拒绝间接产生的.

### 9.5 Langevin 的转移概率近似满足细致平衡

Metropolis 是直接算比值 $p(y)/p(x)$, 再用它决定接不接受. Langevin 没有接受拒绝, $p$ 是通过梯度进来的, 而且转移概率本身就近似带上了这个比值.

**(1) 梯度是比值的 "局部版本".** 对邻近两点, 取对数后做一阶展开:

$$
\log \frac{p(y)}{p(x)} \approx \nabla_x \log p(x) \cdot (y - x) = -\nabla_x E(x) \cdot (y - x).
$$

Metropolis 用精确比值, Langevin 用它的无穷小版本. (这里只用了起点梯度, 是一阶近似, 仅作直观说明; (2) 中实际得到两端梯度的平均, 准确到二阶.)

**(2) 计算来回比值.** Langevin 一步 $y = x - h \nabla E(x) + \epsilon z$, $h = \epsilon^2/2$:

$$
T(x \to y) \propto \exp\left[ -\frac{\lVert y - x + h \nabla E(x) \rVert^2}{2\epsilon^2} \right].
$$

反方向中心为 $y - h \nabla E(y)$. 记 $d = y - x$, $g_x = \nabla E(x)$, $g_y = \nabla E(y)$, 有 $\lVert x - y + h g_y \rVert = \lVert d - h g_y \rVert$, 归一化常数约掉:

$$
\log \frac{T(x \to y)}{T(y \to x)} = -\frac{\lVert d + h g_x \rVert^2 - \lVert d - h g_y \rVert^2}{2\epsilon^2}.
$$

展开分子, $\lVert d \rVert^2$ 相消:

$$
\lVert d + h g_x \rVert^2 - \lVert d - h g_y \rVert^2 = 2h\, d \cdot (g_x + g_y) + h^2 \bigl( \lVert g_x \rVert^2 - \lVert g_y \rVert^2 \bigr).
$$

除以 $2\epsilon^2 = 4h$ (此处仍精确):

$$
\log \frac{T(x \to y)}{T(y \to x)} = -d \cdot \frac{g_x + g_y}{2} - \frac{h}{4} \bigl( \lVert g_x \rVert^2 - \lVert g_y \rVert^2 \bigr).
$$

第一项是梯形公式:

$$
E(y) - E(x) = \int_0^1 \nabla E(x + \tau d) \cdot d\, d\tau \approx \frac{g_x + g_y}{2} \cdot d.
$$

所以

$$
\log \frac{T(x \to y)}{T(y \to x)} \approx -\bigl( E(y) - E(x) \bigr) = \log \frac{p(y)}{p(x)}, \qquad p(x) T(x \to y) \approx p(y) T(y \to x).
$$

正向一步用 $g_x$, 反向一步用 $g_y$, 两者各贡献一半, 合成梯形公式.

**(3) 误差.** $\lVert d \rVert = O(\epsilon)$. 梯形公式误差与 $h^2$ 项都是 $O(\epsilon^3)$, 而 $\log \frac{p(y)}{p(x)} = O(\epsilon)$. (单端近似误差 $O(\epsilon^2)$, 累积 $O(1/\epsilon^2)$ 步后为 $O(1)$, 不够用; 两端平均累积后为 $O(\epsilon)$.) $\epsilon \to 0$ 时细致平衡精确成立, 与 FP 结论一致; 步长有限时 ULA 的稳态只近似 $p$.

### 9.6 MALA

**名称**: Metropolis-Adjusted Langevin Algorithm (Metropolis 修正的 Langevin 算法). 论文引用 Besag (1994); Roberts & Tweedie (1996) 系统分析了其收敛性.

**做法**: Langevin 一步作提议, MH 接受拒绝作修正.

- 提议: $y = x - \frac{\epsilon^2}{2} \nabla E(x) + \epsilon z$, 记 $\mu(x) = x - \frac{\epsilon^2}{2} \nabla E(x)$,

$$
q(x \to y) \propto \exp\left[ -\frac{\lVert y - \mu(x) \rVert^2}{2\epsilon^2} \right].
$$

- 接受比 (归一化常数与 $Z$ 都约掉):

$$
\log r = -E(y) + E(x) - \frac{\lVert x - \mu(y) \rVert^2}{2\epsilon^2} + \frac{\lVert y - \mu(x) \rVert^2}{2\epsilon^2}, \qquad A = \min(1, e^{\log r}).
$$

- 每步: 算 $\nabla E(x)$ 得 $y$; 算 $E(y)$, $\nabla E(y)$; 算 $\log r$; 抽 $u$, 若 $\log u < \log r$ 则接受. $\nabla E(y)$ 接受后下一步复用.

**为什么能消除误差**: $q = T$, 所以

$$
\log r = \log \frac{p(y)}{p(x)} - \log \frac{T(x \to y)}{T(y \to x)},
$$

恰为 "精确比值" 减 "近似比值", 即 9.5 的误差, $O(\epsilon^3)$. 接受步把它精确抵消, 且 $r \approx 1$, 几乎全接受.

### 9.7 对照

| | 怎么用到 $p$ | 细致平衡 |
|---|---|---|
| Metropolis | 接受概率里显式算 $p(y)/p(x)$ | 精确成立 |
| Langevin (ULA) | 漂移里用梯度 $\nabla \log p$, 即比值的局部版本 | 近似成立, 步长 $\to 0$ 时精确 |
| MALA | 两者都用 | 精确成立 |

### 9.8 训练与采样的算法框

**算法 1 EBM 极大似然训练 (单样本版, 对应论文 (3)(4) 式)**

**输入**: 数据集 $x_1, \dots, x_M$, 能量网络 $E_\theta$, 学习率 $\eta$

1. 对 每个小批量数据 循环
2. 从数据集中抽一个数据点 $x$.
3. 运行算法 2, 从模型 $p_\theta$ 中抽一个样本 $\tilde x$.
4. 计算损失 $\mathcal{L}(\theta) = E_\theta(x) - E_\theta(\mathrm{sg}(\tilde x))$ (sg 为停止梯度)
5. 更新 $\theta \leftarrow \theta - \eta \bigl[ \nabla_\theta E_\theta(x) - \nabla_\theta E_\theta(\tilde x) \bigr]$ (精确情形: $\nabla_\theta E_\theta(\tilde x)$ 换成 $\sum_s p_\theta(s) \nabla_\theta E_\theta(s)$)
6. 结束循环

**算法 2 Langevin 采样 (ULA)**

**输入**: 能量网络 $E_\theta$ ($\theta$ 固定), 步长 $\epsilon$, 步数 $K$

1. 抽初始点 $x^0 \sim \mathcal{N}(0, I_d)$ (或从回放缓冲中取).
2. 对 $k = 0, 1, \dots, K - 1$ 循环
3. 抽噪声 $z^k \sim \mathcal{N}(0, I_d)$
4. 令 $x^{k+1} = x^k - \frac{\epsilon^2}{2} \nabla_x E_\theta(x^k) + \epsilon z^k$ (一般情形: $x^{k+1} = x^k + \frac{\epsilon^2}{2} \nabla_x \log p(x^k) + \epsilon z^k$)
5. 结束循环
6. 返回 $\tilde x = x^K$ (上标是步数, 不是幂)

**与 flow matching 训练算法的对比**: flow matching 构造训练输入只需一次线性组合, 没有内层循环; EBM 第 3 行要调用整个算法 2. 原因是 EBM 的梯度含 $\ln Z$, 需要模型样本.

**实际训练的版本**: 每轮取一批数据; 采样起点约 95% 来自回放缓冲, 约 5% 换成新噪声; 链长几十步; 样本放回缓冲. 训练完生成新图时只跑算法 2.

### 9.9 平衡条件的层级与绕圈流

- **细致平衡**: 每对状态净流为零. 等价于可逆性, Kolmogorov 判据 (每个圈正走与反走的转移概率乘积相等), 熵产生率为零; 物理上即热平衡.
- **偏斜细致平衡**: $p(x) T(x \to y) = p(Ry) T(Ry \to Rx)$, $R$ 为翻转 (如动量反号). HMC, lifting 基于它.
- **全局平衡**: 每个状态流入 = 流出, 即稳态. MCMC 真正需要的只是这个 (例: 按固定顺序扫描的 Gibbs 采样不满足细致平衡, 但满足全局平衡).
- **遍历性**: 另需此条件, 保证收敛且稳态唯一.

**熵产生率**:

$$
\sigma = \frac{1}{2}\sum_{x, y} \bigl[ p(x) T(x \to y) - p(y) T(y \to x) \bigr] \ln \frac{p(x) T(x \to y)}{p(y) T(y \to x)} \ge 0,
$$

每项形如 $(a - b) \ln(a/b) \ge 0$, 等号当且仅当细致平衡.

**绕圈流的意义**: 物理上刻画非平衡稳态 (热传导, 分子马达), 需要持续输入能量. 采样上可以加速: 可逆链是扩散 (距离 $\sim \sqrt{t}$), 绕圈流带来方向性推进. 连续例子: 漂移取 $b = -(I + J)\nabla E$, $J$ 反对称, 则概率流 $\mathbf{j} = J \nabla p$, $\nabla \cdot \mathbf{j} = \sum J_{ij} \partial_i \partial_j p = 0$, 稳态仍是 $p$ 但 $\mathbf{j} \ne 0$.

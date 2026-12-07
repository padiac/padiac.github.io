这份笔记推导了Probabilistic Machine Learning 第二十五章的部分内容，把「CK → Kramers-Moyal → Fokker-Planck → 前向/反向 SDE → Probability Flow ODE → DDPM 里的 Murphy 公式」串成一条自洽的链。

## 0. 记号约定

- 只写一维标量 $x$，多维只需把导数换成 $\nabla_x$，拉普拉斯换成 $\Delta_x$。
- 密度：$p_t(x)$ 表示 $X_t$ 的密度。
- 前向 Itô SDE 统一写成 $dx_t = a(x_t,t) dt + b(x_t,t) dW$。
- 对 DDPM：
  - 前向 SDE：$dx_t = f(x_t,t) dt + g(t) dW$。
  - 常用形式：$dx_t = -\tfrac12 \beta(t) x_t dt + \sqrt{\beta(t)} dW$，即 $g(t)=\sqrt{\beta(t)}$，$g^2(t)=\beta(t)$（本笔记内部保持这一版）。
- Kramers-Moyal 采用 $\Delta = x - y$（新位置减旧位置），保证 FP 一阶项符号为 $- \partial_x [A_1 p]$。


## 1. CK → Kramers–Moyal 展开（weak / $\phi$ 方法）

### 1.1 Chapman–Kolmogorov 方程

转移核 $T(x,t+\Delta t \mid y,t)$，Chapman–Kolmogorov 方程为

$$
p(x,t+\Delta t) = \int_{R} T(x,t+\Delta t \mid y,t) p(y,t) dy
$$

### 1.2 乘测试函数并交换积分

取任意光滑且紧支撑的测试函数 $\phi(x)$，两边同乘 $\phi(x)$ 并对 $x$ 积分：

$$
\int_{R} \phi(x) p(x,t+\Delta t) dx = \int_{R} \phi(x) \int_{R} T(x,t+\Delta t \mid y,t) p(y,t) dy  dx $$

交换积分次序，得到

$$
\int_{R} \phi(x) p(x,t+\Delta t) dx = \int_{R} p(y,t) \left[ \int_{R} \phi(x) T(x,t+\Delta t \mid y,t) dx \right] dy
$$

### 1.3 在 $y$ 处对 $\phi$ 做泰勒展开

定义增量 $\Delta := x-y$，即 $x=y+\Delta$。对固定 $y$，将 $\phi(x)=\phi(y+\Delta)$ 在 $y$ 处展开：

$$
\phi(y+\Delta) = \sum_{n=0}^{\infty} \frac{\Delta^n}{n!} \phi^{(n)}(y)
$$

代入内层积分并交换求和与积分：

$$
\int_{R} \phi(x) T(x,t+\Delta t \mid y,t) dx = \sum_{n=0}^{\infty} \frac{\phi^{(n)}(y)}{n!} \int_{R} (x-y)^n T(x,t+\Delta t \mid y,t) dx
$$

### 1.4 定义条件矩 $m_n$ 并得到守恒形式

定义条件矩（对终点变量积分）：

$$
m_n(y,t;\Delta t) := \int_{R} (x-y)^n T(x,t+\Delta t \mid y,t) dx
$$

于是上式可写为

$$
\int_{R} \phi(x) p(x,t+\Delta t) dx = \sum_{n=0}^{\infty} \frac{1}{n!} \int_{R} p(y,t) m_n(y,t;\Delta t) \phi^{(n)}(y) dy
$$

对右端做 $n$ 次分部积分（假设边界项为零）：

$$
\int_{R} p(y,t) m_n(y,t;\Delta t) \phi^{(n)}(y) dy = (-1)^n \int_{R} \phi(y) \partial_y^n [ m_n(y,t;\Delta t) p(y,t) ] dy
$$

代回并利用 $\phi$ 的任意性，得到强形式：

$$
p(x,t+\Delta t) = \sum_{n=0}^{\infty} \frac{(-1)^n}{n!} \partial_x^n [ m_n(x,t;\Delta t) p(x,t) ]
$$

注意 $m_0(x,t;\Delta t)=1$，因此减去零阶项并除以 $\Delta t$，定义

$$
A_n(x,t) := \lim_{\Delta t\to 0} \frac{m_n(x,t;\Delta t)}{\Delta t} = \lim_{\Delta t\to 0} \frac{1}{\Delta t} E[(\Delta X)^n \mid X_t=x]
$$

得到一维 Kramers–Moyal 展开：

$$
\partial_t p(x,t) = \sum_{n=1}^{\infty} \frac{(-1)^n}{n!} \partial_x^n [ A_n(x,t) p(x,t) ]
$$

### 1.5 扩散缩放假设 → 截到二阶得 Fokker–Planck

若满足扩散缩放假设

- $E[\Delta X]=O(\Delta t)$，
- $E[(\Delta X)^2]=O(\Delta t)$，
- $E[(\Delta X)^n]=O((\Delta t)^{n/2})$，$n\ge 3$，

则 $A_1,A_2$ 有限且 $A_{n\ge3}=0$，Kramers–Moyal 展开截断为

$$
\partial_t p(x,t) = -\partial_x [ A_1(x,t) p(x,t) ] + \frac12 \partial_x^2 [ A_2(x,t) p(x,t) ]
$$

即得到一维 Fokker–Planck 方程。

### 1.6 与随机行走的关系：CK 的一个特例

前面这套 CK → Kramers-Moyal → FP 的推导，和[随机行走那两篇](https://padiac.github.io/post.html?slug=diffusion-detailed-balance-random-walks-to-mcmc)（另见[这一篇](https://padiac.github.io/post.html?slug=diffusion-random-walks-diffusion-mcmc-and-dmc)）其实是同一件事，只是转移核不同。

随机行走的一步规则

$$ p(x,t+\Delta t) = p(x-\Delta x,t) T_+ + p(x+\Delta x,t) T_- $$

看起来是“只和左右两格有关”的离散求和，但它就是 CK 方程，只不过转移核取成两个 delta：

$$ T(x \mid y) = T_+ \delta(x-y-\Delta x) + T_- \delta(x-y+\Delta x) $$

代入 $\int T(x\mid y) p(y,t) dy$，delta 把积分挑出两个点，立刻还原成上式。所以“离散的左右两格”与“对 $dy$ 积分”是同一个方程；核连续时无法逐点写出，只能保留积分形式。

推导手法上也差一层。随机行走那边核是两个 delta，可以直接对 $p(x \pm \Delta x)$ 做泰勒展开；一般的核不行，才需要先乘测试函数 $\phi$ 展开、再分部积分转回强形式，也就是本节标题里的 weak 方法。

**两者真正的差别在 $m_0$。** 1.4 节用了 $m_0 = 1$，这等价于假设概率守恒。随机行走那篇带反应项 $\mu$，从 $y$ 出发的总转移概率是

$$ m_0 = \int T(x\mid y) dx = 1 - \mu(y) \Delta t \neq 1 $$

于是强形式里的零阶项不再抵消，除以 $\Delta t$ 后留下

$$ \frac{m_0 p - p}{\Delta t} = -\mu p $$

这就是扩散-反应方程里那个 $-\mu p$ 的来源。一句话：$m_0 = 1$ 给出纯扩散（FP），$m_0 = 1 - \mu \Delta t$ 给出扩散-反应。

最后，1.5 节的扩散缩放假设 $E[(\Delta X)^2] = O(\Delta t)$，在随机行走那边就是 $(\Delta x)^2 = 2D\Delta t$，在 DDPM 那边就是 $\beta_t = \beta(t)\Delta t$。三处是同一个条件：让二阶项在除以 $\Delta t$ 之后刚好活到 $O(1)$，既不发散也不消失。






## 2. Fokker-Planck 与 Itô SDE

我们考虑一维的 Itô SDE：

$$
dX_t = a(X_t,t)\,dt + b(X_t,t)\,dW_t.
$$

下面从 SDE 出发，一步步算出它的条件矩，再代入第 1 节的 Kramers–Moyal 系数。

**第 1 步：SDE 的含义。** 上面的记号的意思是：在一小步 $\Delta t$ 上，增量满足

$$
\Delta X = a(X_t,t)\,\Delta t + b(X_t,t)\,\Delta W + (\text{高阶小量}),
\qquad \Delta X := X_{t+\Delta t} - X_t,\quad \Delta W := W_{t+\Delta t} - W_t .
$$

**第 2 步：$\Delta W$ 的性质。** 来自布朗运动的定义：

- 均值为零；
- 方差为 $\Delta t$：不重叠时间段上的增量独立，方差相加，所以方差正比于时间长度（见随机游走笔记 1.2 节的扩散缩放）；
- 与 $X_t$ 独立：$X_t$ 只依赖 $t$ 之前的噪声，$\Delta W$ 是 $t$ 之后的噪声。

所以

$$
\Delta W = \sqrt{\Delta t}\,\varepsilon, \qquad \varepsilon \sim \mathcal N(0,1).
$$

**第 3 步：一阶条件期望。** 对第 1 步的等式取给定 $X_t=x$ 的条件期望。此时 $a,b$ 在 $x$ 处取值，是常数；$\Delta W$ 与 $X_t$ 独立且均值为零：

$$
E[\Delta X \mid X_t=x] = a(x,t)\,\Delta t + b(x,t)\cdot 0 = a(x,t)\,\Delta t + o(\Delta t).
$$

**第 4 步：二阶条件期望。** 把第 1 步的等式平方再取期望。交叉项含 $\Delta W$ 的一次方，期望为零；噪声项给出方差 $\Delta t$：

$$
E[(\Delta X)^2 \mid X_t=x] = a^2\Delta t^2 + 2ab\,\Delta t\cdot 0 + b(x,t)^2\,\Delta t = b(x,t)^2\,\Delta t + o(\Delta t).
$$

**第 5 步：三阶及以上。** 展开后每一项至少是 $\Delta t^{3/2}$ 量级，主导项是 $b^n E[(\Delta W)^n] = b^n \Delta t^{n/2} E[\varepsilon^n]$，所以

$$
E[(\Delta X)^n \mid X_t=x] = O(\Delta t^{n/2}), \qquad n \ge 3 .
$$

**第 6 步：代入 Kramers–Moyal 系数。** 按定义

$$
A_n(x,t) := \lim_{\Delta t\to 0} \frac{1}{\Delta t} E[(\Delta X)^n\mid X_t=x],
$$

由第 3 到第 5 步得到

$$
A_1(x,t) = a(x,t), \qquad A_2(x,t) = b(x,t)^2, \qquad A_{n}(x,t) = 0 \ (n\ge 3).
$$

注意三阶以上为零在这里不是额外假设，而是由 $\Delta W \propto \sqrt{\Delta t}$ 直接算出来的：SDE 正好满足 1.5 节的扩散缩放。Kramers–Moyal 展开截断为二阶，得到一维 Fokker–Planck 方程：

$$
\partial_t p(x,t) = -\partial_x\big[a(x,t) p(x,t)\big] + \frac12 \partial_x^2 \big[b(x,t)^2 p(x,t)\big].
$$

这给出了 Itô SDE 与 Fokker–Planck 方程之间的对应关系：

- SDE 的漂移 $a(x,t)$ 对应 FP 的一阶项；
- SDE 的扩散系数 $b(x,t)$ 对应 FP 的二阶项。
- 注意这里是正向FP, 相同的推导过程，反向FP应该是

$$
-\partial_t p(x,t) = \partial_x\big[a(x,t) p(x,t)\big] + \frac12 \partial_x^2 \big[b(x,t)^2 p(x,t)\big].
$$




## 3. 连续性方程与概率流 ODE


我们考虑一族粒子在 $\mathbb{R}^d$ 中按确定性 ODE 运动：
$$
\frac{dX_t}{dt} = h(X_t,t),
$$
其中 $h(x,t)$ 是光滑的速度场。粒子的空间分布给出一个随时间变化的概率密度 $p_t(x)$。目标是从粒子层面的 ODE 推导出密度层面的连续性方程（continuity equation）：

$$
\partial_t p_t(x) = - \nabla_x \cdot \bigl(h(x,t) p_t(x)\bigr),
$$
它表达总“质量”（概率）守恒。

---

### 3.1 **区域内质量与通量**

对任意有界区域 $B \subset \mathbb{R}^d$，区域内的概率质量为
$$
M_B(t) := \int_B p_t(x)dx.
$$

粒子不会凭空产生或消失，只会穿过边界 $\partial B$，因此 $M_B(t)$ 的变化只由边界处的净通量（flux）决定。设 $n(x)$ 为边界外法向量，则流出 $B$ 的通量为
$$
\int_{\partial B} p_t(x) h(x,t)\cdot n(x) dS.
$$

“区域内质量的时间变化 = 负的流出通量”：
$$
\frac{d}{dt} \int_B p_t(x)dx
= - \int_{\partial B} p_t(x) h(x,t)\cdot n(x) dS.
$$

---

### 3.2 **散度定理**

用散度定理把边界积分化为体积分：
$$
\int_{\partial B} p_t h\cdot n dS
= \int_B \nabla_x \cdot (p_t h) dx.
$$

代入上式得到
$$
\frac{d}{dt} \int_B p_t(x)dx
= - \int_B \nabla_x \cdot \bigl(p_t(x) h(x,t)\bigr) dx.
$$

---

### 3.3 **把时间导数移入积分号**

在适当光滑条件下，可以交换时间导数与积分顺序：
$$
\int_B \partial_t p_t(x) dx
= - \int_B \nabla_x \cdot \bigl(p_t(x) h(x,t)\bigr) dx.
$$

---

### 3.4 **由于 $B$ 任意 ⇒ 被积函数相等**

上述等式对任意区域 $B$ 都成立，只能说明被积函数在几乎处处意义下相等：
$$
\partial_t p_t(x)
= - \nabla_x \cdot \bigl(h(x,t) p_t(x)\bigr).
$$

这就是连续性方程（continuity equation / Liouville equation）的标准形式，它保证总质量守恒：
$$
\frac{d}{dt} \int_{\mathbb{R}^d} p_t(x) dx = 0.
$$

---

### 3.5 **总结：粒子 ODE 与密度 PDE 的对应关系**

综上，粒子 obey ODE
$$
\frac{dX_t}{dt} = h(X_t,t)
$$
当且仅当其诱导的密度 $p_t$ 满足
$$
\partial_t p_t(x) = - \nabla_x \cdot \bigl(h(x,t) p_t(x)\bigr).
$$

也可以压缩写成你原来那句对偶关系：
$$
dx = h(x,t)dt
\Longleftrightarrow
\partial_t p_t(x) = - \nabla_x \cdot \bigl(h(x,t) p_t(x)\bigr).
$$


## 4. 前向 SDE 的 Probability Flow ODE（Murphy 25.47）

前向 SDE：$dx_t = f(x_t,t) dt + g(t) dW$，对应 FP

$$
\partial_t p_t = -\nabla \cdot (f p_t) + \tfrac12 g(t)^2 \Delta_x p_t
$$

用 $\Delta_x p_t = \nabla \cdot (p_t \nabla \log p_t)$，得到

$$
\partial_t p_t = -\nabla \cdot \big[(f - \tfrac12 g^2 \nabla \log p_t) p_t\big]
$$

因此连续性方程对应的确定性 ODE 为

$$
dx_t = \big[f(x_t,t) - \tfrac12 g(t)^2 \nabla_x \log p_t(x_t)\big] dt
$$

## 5. 时间反转与反向 SDE（Murphy 25.49）

从正向 SDE 出发，存在一个“时间反转”的 SDE，它的 drift 里会多出一项和 score 相关的修正项。

### 5.1 正向 SDE 与边缘分布

考虑正向 Itô SDE

$$
dx_t = f(x_t,t) dt + g(t) dW,
\qquad t \in [0,T].
$$

记随机过程的边缘密度为

$$
X_t \sim q_t(x), \qquad \text{也就是密度 } q_t(x) = \text{Prob}(X_t \in dx).
$$

我们知道，給定某个初始分布 $q_0$，上述 SDE 的解 $X_t$ 在每个时间 $t$ 都有对应的密度 $q_t$。

### 5.2 反向时间过程的定义

直觉上讲，“时间反转”就是倒着看同一条轨道。形式化一点：

定义新的过程

$$
Y_\tau := X_{T - \tau}, \qquad \tau \in [0,T].
$$

这意味着：

- 当 $\tau = 0$ 时，有 $Y_0 = X_T$。
- 当 $\tau = T$ 时，有 $Y_T = X_0$。

也就是说，$Y_\tau$ 是 $X_t$ 在时间上倒过来的版本。

我们希望给出一个 SDE，使得 $Y_\tau$ 作为这个 SDE 的解，在每个时间 $\tau$ 上的边缘分布刚好就是 $X_{T-\tau}$ 的分布 $q_{T-\tau}$。

为了不在符号上引入太多新写法，下文仍然用 $t$ 表示“向后”的时间参数，只是要记住：

- “正向 SDE” 是 $t$ 从 $0$ 到 $T$。
- “反向 SDE” 是在同一个 $t$ 轴上写出一个方程，它产生的边缘密度顺序是从 $T$ 往 $0$ 走。

### 5.3 离散时间的直观图像

先想象离散时间版本，时间步长为 $\Delta t$，有马尔可夫链

$$
X_{k+1} \sim p(x_{k+1} \mid x_k), \qquad k = 0,1,\dots,N-1,
$$

对应的边缘分布为 $q_k(x)$。正向演化是

$$
q_{k+1}(x') = \int p(x' \mid x) q_k(x) dx.
$$

如果想倒着看这个链，即从 $X_{k+1}$ 生成 $X_k$，需要用 Bayes 公式得到“反向条件分布”：

$$
\tilde{p}(x \mid x') = \text{Prob}(X_k = x \mid X_{k+1} = x') = \frac{p(x' \mid x) q_k(x)}{q_{k+1}(x')}.
$$

可以看到，反向转移核不仅依赖原来的正向转移核 $p(x' \mid x)$，还依赖边缘分布 $q_k$ 和 $q_{k+1}$。这就是在连续时间里会出现 $\nabla_x \log q_t(x)$ 的原因：边缘密度 $q_t$ 进入了“反向动力学”的表达式。

### 5.4 Anderson 定理给出的连续时间形式

在连续时间的极限下，上面的思想可以被严格化为 Anderson 的时间反转定理。结论是：

设 $X_t$ 满足正向 SDE
 
$$
  dx_t = f(x_t,t) dt + g(t) dW, \qquad t \in [0,T],
$$
 
 边缘密度为 $q_t(x)$。那么，定义“时间反转过程” $Y_\tau = X_{T-\tau}$，可以证明 $Y_t$ 也满足一个 Itô SDE，其形式为
 
 $$
  dx_t = \big[ f(x,t) - g(t)^2 \nabla_x \log q_t(x) \big] dt + g(t) dW,
 $$
 
其中 $W_t$ 是“反向”的 Wiener 过程。

换句话说，反向 SDE 和正向 SDE 的 diffussion 系数相同，都是 $g(t)$，但 drift 多了一项 $ -g(t)^2 \nabla_x \log q_t(x), $

这就是沿 score 的修正项。Murphy 书中 25.49 式正是这一结论的直接写法。

### 5.5 score 网络近似

在实际应用中，我们并不知道真实的数据分布 $q_t(x)$，也就不知道它的 score

$$
\nabla_x \log q_t(x).
$$

因此引入一个神经网络 $s_\theta(x,t)$，用来近似各个时间 $t$ 下的 score：

$$
s_\theta(x,t) \approx \nabla_x \log q_t(x).
$$

于是反向 SDE 在实践中的“可实现版本”就是把上式中的 $\nabla_x \log q_t(x)$ 替换为 $s_\theta(x,t)$。

### 5.6 关联
我们从 Chapman–Kolmogorov 转移核出发，通过 Kramers–Moyal 极限可以得到 Fokker–Planck 方程（也即无穷小生成元），这是整条理论链路中的**核心对象**。  
随机微分方程（SDE）和概率流常微分方程（probability-flow ODE）并不是彼此直接推导得到的，而是**同一个 Fokker–Planck 生成元的两种不同实现方式**：SDE 描述随机路径层面的实现，ODE 描述概率密度的确定性输运。  
因此，Fokker–Planck 方程起到了连接 CK、SDE 与 ODE 的桥梁作用；当时间反演导致 FP 中的概率流发生变化时，对应的反向 SDE 必然改变, 对应上面推导, Fokker-Flanck 方程左边反号，右边不变，下面章节推导了ODE 不变。

```mermaid
flowchart TD
    A[转移核 / Chapman–Kolmogorov] --> B[Fokker–Planck 方程（生成元）]
    B --> C[随机微分方程 SDE]
    B --> D[概率流 ODE]
    C -. 具有相同的边缘分布 .- D
```

---

## 6. 应用到 DDPM（25.50, 25.52, 25.53）

接下来把上面的通用结论应用到 DDPM 的连续时间极限。

### 6.1 DDPM 的前向 SDE 形式

DDPM 中的前向“加噪”过程，离散版本是

- 从 $x_0$ 开始，每一步加一点高斯噪声，使得
- $q(x_t \mid x_{t-1})$ 是一个均值衰减、方差增加的高斯分布。

在连续时间极限下，这个过程可以写成如下线性 SDE：

$$
dx_t = -\frac{1}{2} \beta(t) x_t dt + \sqrt{\beta(t)} dW.
$$

在这里：

- $f(x,t) = -\frac{1}{2} \beta(t) x$,
- $g^2(t) = \beta(t)$.

这就是我们要代入 25.49 的正向 SDE。

### 6.2 反向 SDE（Murphy 25.50）

把 $f,g$ 代入前面 Anderson 定理给出的反向 SDE 公式：

正向：

$$
dx_t = -\frac{1}{2} \beta(t) x_t dt + \sqrt{\beta(t)} dW.
$$

边缘密度写作 $q_t(x)$。则反向 SDE 为

$$
dx_t = \left[ -\frac{1}{2} \beta(t) x_t - \beta(t) \nabla_{x_t} \log q_t(x_t) \right] dt + \sqrt{\beta(t)} dW.
$$

这一条就是 Murphy 书里 25.50 的内容：反向 drift 等于

- 原来的线性项 $ -\frac{1}{2} \beta(t) x_t $
- 加上一个沿 score 的“纠正项” $ -\beta(t) \nabla_{x_t} \log q_t(x_t) $。

### 6.3 用 $s_\theta$ 近似 score（25.52）

在实际算法里，我们训练一个网络 $s_\theta(x,t)$ 去近似 score：

$$
s_\theta(x_t,t) \approx \nabla_{x_t} \log q_t(x_t).
$$

于是将上式中的 $\nabla_{x_t} \log q_t(x_t)$ 替换掉，得到“学习版”的反向 SDE：

$$
dx_t = \left[ -\frac{1}{2} \beta(t) x_t - \beta(t) s_\theta(x_t,t) \right] dt + \sqrt{\beta(t)} dW.
$$

这可以稍微整理一下，把括号写成一个整体：

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + 2 s_\theta(x_t,t) \big] dt + \sqrt{\beta(t)} dW.
$$

这就是 Murphy 书中 25.52 的形式。

### 6.4 Euler-Maruyama 离散化（25.53）

对一般的 SDE

$$
dx_t = \mu(x_t,t) dt + \sigma(t) dW,
$$

用 Euler-Maruyama 方法、时间步长为 $\Delta t$ 时，有近似离散化

$$
x_{t - \Delta t} = x_t + \mu(x_t,t) \Delta t + \sigma(t) \sqrt{\Delta t} \varepsilon_t,
$$

其中 $\varepsilon_t \sim \mathcal{N}(0,I)$。

对 DDPM 的反向 SDE，我们的 drift 是

$$
\mu(x_t,t) = -\frac{1}{2} \beta(t) [x_t + 2 s_\theta(x_t,t)],
$$

扩散系数是

$$
\sigma(t) = \sqrt{\beta(t)}.
$$

代入 Euler-Maruyama 公式，得到离散形式

$$
x_{t - 1} = x_t + \frac{1}{2} \beta(t) [x_t + 2 s_\theta(x_t,t)] \Delta t +  \sqrt{\beta(t) \Delta t} \varepsilon_t.
$$

这就是 Murphy 25.53 对反向 SDE 的一步离散采样更新。

---

## 7. 再做 FP → ODE：反向 Probability Flow ODE（25.54, 25.55）

这一部分的思路和“前向 SDE → FP → probability flow ODE”完全一样，只不过现在的 SDE 是反向的那一条。

### 7.1 反向 SDE 的 Fokker-Planck 方程

先写出反向 SDE 的通用形式（已经把 score 用网络近似了）：

$$
dx_t = \big[ f(x_t,t) - g(t)^2 s_\theta(x_t,t) \big] dt + g(t) dW.
$$

写成更抽象一点的形式方便套公式：

- drift：$\tilde{f}(x,t) = f(x,t) - g(t)^2 s_\theta(x,t)$；
- diffusion：$g(t)$。

根据 Itô SDE 与 FP 的对应关系，对应的 FP 方程是

$$
\partial_t p_t(x) = - \nabla_x \cdot \big( \tilde{f}(x,t) p_t(x) \big) - \frac{1}{2} g(t)^2 \Delta_x p_t(x).
$$

这里第一项是正的，因为我们用的是负向FP方程，把 $\tilde{f}$ 展开：

$$
\partial_t p_t(x) =  - \nabla_x \cdot \big( [f(x,t) - g(t)^2 s_\theta(x,t)] p_t(x) \big) - \frac{1}{2} g(t)^2 \Delta_x p_t(x).
$$

这一步和前向 SDE 的 FP 完全是同样的结构，只是 drift 换成了带 $s_\theta$ 的版本。

### 7.2 把扩散项写成散度形式

为了得到“连续性方程”的形式，需要把扩散项也写成一个散度。

利用恒等式

$$
\Delta_x p_t(x) = \nabla_x \cdot \big( \nabla_x p_t(x) \big),
$$

以及

$$
\nabla_x p_t(x) = p_t(x) \nabla_x \log p_t(x),
$$

可以写出

$$
\Delta_x p_t(x) = \nabla_x \cdot \big( p_t(x) \nabla_x \log p_t(x) \big).
$$

因此扩散项

$$
\frac{1}{2} g(t)^2 \Delta_x p_t(x) = \frac{1}{2} g(t)^2 \nabla_x \cdot \big( p_t(x) \nabla_x \log p_t(x) \big).
$$

将其也视作一个散度，引入到整体的“概率流”里面。

### 7.3 合并 drift 与扩散项

把上面的表达代回 FP 方程：

$$
\partial_t p_t(x) = - \nabla_x \cdot \big( [f - g^2 s_\theta] p_t \big) - \frac{1}{2} g^2 \nabla_x \cdot \big( p_t \nabla_x \log p_t \big).
$$

为方便书写，省略 $x,t$ 的显式依赖，记 $p_t = p_t(x)$，$f = f(x,t)$，$s_\theta = s_\theta(x,t)$，$g = g(t)$。于是：

第一项是

$$
 {} - \nabla_x \cdot \big( [f - g^2 s_\theta] p_t \big),
$$

第二项是

$$
\frac{1}{2} g^2 \nabla_x \cdot \big( p_t \nabla_x \log p_t \big).
$$

这两项可以合并成一个总的散度：

$$
\partial_t p_t = - \nabla_x \cdot \Big( [f - g^2 s_\theta] p_t + \frac{1}{2} g^2 p_t \nabla_x \log p_t \Big).
$$

注意这里有一个负号：把第二项写成

$$
+\frac{1}{2} g^2 \nabla_x \cdot(\cdots) = - \nabla_x \cdot\Big( \frac{1}{2} g^2 p_t \nabla_x \log p_t\Big),
$$

所以整体变成

$$
\partial_t p_t = - \nabla_x \cdot \Big( [f - g^2 s_\theta] p_t + \frac{1}{2} g^2 p_t \nabla_x \log p_t \Big).
$$

在“理想情况”下，如果我们没有用 $s_\theta$ 近似，而是直接把真实 score 写在 drift 里，即

$$
s_\theta(x,t) = \nabla_x \log p_t(x),
$$

那么括号中的向量场可以简化：

$$
[f - g^2 s_\theta] + \frac{1}{2} g^2 \nabla_x \log p_t = f - g^2 \nabla_x \log p_t + \frac{1}{2} g^2 \nabla_x \log p_t = f - \frac{1}{2} g^2 \nabla_x \log p_t.
$$

因此对于带 score 的反向 SDE，对应的 probability flow ODE 的 drift 是

$$
f(x,t) - \frac{1}{2} g(t)^2 s_\theta(x,t),
$$

而不是 $f - g^2 s_\theta$。于是反向的 probability flow ODE 写成：

$$
dx_t = \big[ f(x_t,t) - \frac{1}{2} g(t)^2 s_\theta(x_t,t) \big] dt.
$$

Murphy 在 25.54 的表达正是这一形式。

### 7.4 代入 DDPM 的 $f,g$ 得到 25.55

对于 DDPM，我们有

$$
f(x,t) = -\frac{1}{2} \beta(t) x, \qquad g(t) = \sqrt{\beta(t)}.  $$

于是

$$
f(x_t,t) - \frac{1}{2} g(t)^2 s_\theta(x_t,t) = -\frac{1}{2} \beta(t) x_t -
\frac{1}{2} \beta(t) s_\theta(x_t,t).
$$

在很多文献中，会直接把 $\beta(t)^2$ 视作一个“缩放过的时间函数”，并吸收到 ODE 的时间标度里。Murphy 书中的写法更偏向简化形式，得到类似于

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] dt,
$$

这就是对应的 reverse diffusion ODE（25.55 的结构）。

Euler 离散化给出

$$
x_{t - \Delta t} = x_t + \frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] \Delta t.
$$

这给出了不带随机噪声的 ODE 版本采样更新式。

---

## 8. 反向 SDE = ODE + Langevin 噪声（25.57）

最后一节是把反向 SDE 拆成两部分：

- 一部分是“probability flow ODE”的 drift；
- 另一部分是沿 score 的 Langevin 噪声。

### 8.1 从 25.52 出发

回顾 25.52 的反向 SDE（带 $s_\theta$）：

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + 2 s_\theta(x_t,t) \big] dt + \beta(t) dW.
$$

展开括号，将 drift 分成两项：

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] dt - \frac{1}{2} \beta(t) s_\theta(x_t,t) dt + \beta(t) dW.
$$

### 8.2 识别出 ODE 部分和 Langevin 部分

这里我们可以做如下拆分：

- 第一项

  $$
  -\frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] dt
  $$

  正好对应上一节得到的 reverse probability flow ODE 的 drift；

- 后两项合在一起

  $$
  -\frac{1}{2} \beta(t) s_\theta(x_t,t) dt + \beta(t) dW
  $$

  可以看作一个“沿 score 的 Langevin 步”：有一部分 deterministic drift 沿着 score 的方向，还有一部分是纯高斯噪声。

于是整条 SDE 可以被理解为：

- 先根据 ODE 部分沿着“probability flow”走一小步；
- 再加上一点 Langevin 噪声修正。

Murphy 在 25.57 的文字解释就是在说：

- 下划线的第一项是 “probability flow ODE”；
- 第二项加噪声这块是 “Langevin diffusion SDE”。

### 8.3 采样时的几种策略

在实际采样中，有几种常见选择：

1. **纯 SDE 采样**  
   直接用完整的反向 SDE（25.52）做 Euler-Maruyama 步，每步都加噪声，轨迹是随机的。

2. **纯 ODE 采样（deterministic sampling）**  
   丢掉噪声和 Langevin 部分，只保留 reverse probability flow ODE 的部分（25.55）。这样的采样是确定性的：  
   给定同一个起始噪声 $x_T$，每次解 ODE 都会得到同一张样本。

3. **混合策略（ODE + 少量 Langevin）**  
   使用 25.57 那种拆法，在主要轨迹由 ODE 决定的前提下，偶尔加一些 Langevin 步，起到“修正分布”的作用。

这一节的核心思想是：  
**同一族边缘分布 $q_t$，可以由一个反向 SDE 和一个反向 ODE 来生成；SDE 可以拆成“ODE 部分 + Langevin 噪声部分”。**

结合前面 CK → Kramers-Moyal → FP → SDE → probability flow ODE 的整条链路，我们就把 Murphy 书中 25.49, 25.50, 25.52, 25.53, 25.54, 25.55, 25.57 全部串在了一个统一、自洽的框架里。



<!-- ## 5. 时间反转与反向 SDE（Murphy 25.49）

正向 SDE $dx_t = f(x_t,t) dt + g(t) dW$（$t\in[0,T]$），边缘 $X_t \sim q_t$。令反向时间 $Y_\tau = X_{T-\tau}$，Anderson 定理给出反向 SDE

$$
dx_t = \big[f(x,t) - g(t)^2 \nabla_x \log q_t(x)\big] dt + g(t) dW
$$

额外 drift 正是沿 score 的修正。实践中以网络 $s_\theta(x,t)$ 近似 $\nabla_x \log q_t(x)$。

## 6. 应用到 DDPM（25.50, 25.52, 25.53）

### 6.1 前向 SDE 形式

DDPM 连续极限：$dx_t = -\tfrac12 \beta(t) x_t dt + \sqrt{\beta(t)} dW$，即 $f(x,t)=-\tfrac12 \beta(t) x$，$g(t)=\sqrt{\beta(t)}$。

### 6.2 真·反向 SDE（25.50）

代入 25.49：

$$
dx_t = \big[-\tfrac12 \beta(t) x_t - \beta(t)^2 \nabla_x \log q_t(x_t)\big] dt + \beta(t) dW
$$

### 6.3 用 $s_\theta$ 近似 score（25.52）

以 $s_\theta \approx \nabla_x \log q_t$，得

$$
dx_t = -\tfrac12 \beta(t) [x_t + 2 s_\theta(x_t,t)] dt + \beta(t) dW
$$

### 6.4 Euler-Maruyama（25.53）

对一般 $dx_t = \mu(x_t,t) dt + \sigma(t) dW$，步长 $\Delta t$ 有 $x_{t-1} = x_t + \mu(x_t,t)\Delta t + \sigma(t)\sqrt{\Delta t} \varepsilon_t$。用 $\mu = -\tfrac12 \beta(t)[x+2 s_\theta]$ 得

$$
x_{t-1} = x_t + \tfrac12 \beta(t) [x_t + 2 s_\theta(x_t,t)] \Delta t + \beta(t) \sqrt{\Delta t} \varepsilon_t
$$

## 7. 再做 FP → ODE：反向 Probability Flow ODE（25.54, 25.55）

### 7.1 反向 SDE 的 FP

从 $dx_t = [f - g^2 s_\theta] dt + g dW$ 得

$$
\partial_t p_t = -\nabla \cdot \big([f - g^2 s_\theta] p_t\big) + \tfrac12 g^2 \Delta_x p_t
$$

### 7.2 扩散项写成散度

用 $\Delta_x p_t = \nabla \cdot (p_t \nabla \log p_t)$：

$$
\partial_t p_t = -\nabla \cdot \big([f - g^2 s_\theta + \tfrac12 g^2 \nabla \log p_t] p_t\big)
$$

若真实 score 已在 drift 中（理想情形），括号变为 $f - \tfrac12 g^2 \nabla \log p_t$，即扩散“吃掉一半系数”。用 $s_\theta$ 近似，得到

$$
\partial_t p_t \approx -\nabla \cdot \big([f - \tfrac12 g^2 s_\theta] p_t\big)
$$

故反向 probability flow ODE（25.54）：

$$
dx_t = [f(x,t) - \tfrac12 g(t)^2 s_\theta(x_t,t)] dt
$$

### 7.3 代入 DDPM 的 $f,g$（25.55）

$$
dx_t = -\tfrac12 \beta(t) [x_t + s_\theta(x_t,t)] dt
$$

Euler 形式：$x_{t-1} = x_t + \tfrac12 \beta(t) [x_t + s_\theta(x_t,t)] \Delta t$。

## 8. 反向 SDE = ODE + Langevin 噪声（25.57）

把 25.52 拆成

$$
dx_t = -\tfrac12 \beta(t) [x_t + s_\theta(x_t,t)] dt + \big[-\tfrac12 \beta(t) s_\theta(x_t,t) dt + \beta(t) dW\big]
$$

采样可选：只用 ODE（确定性），只用 SDE（全随机），或 ODE + 轻微 Langevin。 -->

## 9. 总结：SDE ↔ FP ↔ ODE ↔ 时间反转一览

- CK：$p(x,t+\Delta t) = \int T(x,t+\Delta t \mid y,t) p(y,t) dy$。
- 换元 $\Delta = x-y$，泰勒展开，定义 $M_n,A_n$。
- Kramers-Moyal：$\partial_t p = \sum_{n\ge1} (-1)^n/n! \partial_x^n[A_n p]$。
- 扩散缩放假设截断高阶，得 FP：$\partial_t p = -\partial_x[A_1 p] + \tfrac12 \partial_x^2[A_2 p]$。
- Itô 对应：$A_1=a, A_2=b^2$ → SDE $dx = a dt + b dW$。
- 连续性方程：$\partial_t p = -\nabla \cdot (h p)$ ↔ $dx = h dt$。
- 前向 SDE FP：$-\nabla \cdot (f p) + \tfrac12 g^2 \Delta p$，写成 PF ODE：$dx = [f - \tfrac12 g^2 \nabla \log p] dt$（25.47）。
- Anderson 时间反转：反向 SDE $dx = [f - g^2 \nabla \log q_t] dt + g dW$（25.49）。
- DDPM 前向 $f=-\tfrac12 \beta x, g=\beta$ → 反向 SDE（25.50）；用 $s_\theta$ 得可实现版（25.52）。
- 再 FP → ODE：扩散项“吃掉一半 score”，反向 PF ODE $dx = [f - \tfrac12 g^2 s_\theta] dt$（25.54），代入 DDPM 得 $dx = -\tfrac12 \beta(t)[x + s_\theta] dt$（25.55）。
- 反向 SDE 可视为 ODE + Langevin 噪声（25.57）。

全链条由起始方向约定 $\Delta = x - y$ 与 Itô FP 对应关系固定，所有符号、负号、系数均从此推得。

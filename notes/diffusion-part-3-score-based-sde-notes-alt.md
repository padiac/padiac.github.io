This note walks through the chain in Probabilistic Machine Learning ch.25: **CK → Kramers–Moyal → Fokker–Planck → forward/reverse SDE → Probability Flow ODE → Murphy’s DDPM formulas**, making it self-contained.

## 0. Notation

- Write a single coordinate $x$; in higher dims replace $\partial_x$ with $\nabla_x$, Laplacian with $\Delta_x$.
- Density $p_t(x)$ denotes the density of $X_t$.
- Forward Itô SDE: $dx_t = a(x_t,t) dt + b(x_t,t) dW$.
- For DDPM:  
  - Forward SDE: $dx_t = f(x_t,t) dt + g(t) dW$  
  - Common form: $dx_t = -\tfrac12 \beta(t) x_t dt + \sqrt{\beta(t)} dW$, i.e. $g(t)=\sqrt{\beta(t)}$, $g^2(t)=\beta(t)$ (used below).
- In Kramers–Moyal use $\Delta = x - y$ (new position minus old) so the FP first-order sign is $- \partial_x [A_1 p]$.

## 1. CK → Kramers-Moyal Expansion (weak / $\phi$ method)

### 1.1 Chapman-Kolmogorov Equation

Transition kernel $T(x,t+\Delta t \mid y,t)$, Chapman-Kolmogorov:

$$
p(x,t+\Delta t) = \int_{R} T(x,t+\Delta t \mid y,t) p(y,t) dy
$$

### 1.2 Multiply by a Test Function and Swap Integrals

Take any smooth, compactly supported test function $\phi(x)$. Multiply both sides by $\phi(x)$ and integrate over $x$:

$$
\int_{R} \phi(x) p(x,t+\Delta t) dx = \int_{R} \phi(x) \int_{R} T(x,t+\Delta t \mid y,t) p(y,t) dy  dx $$

Swap the order of integration to get:

$$
\int_{R} \phi(x) p(x,t+\Delta t) dx = \int_{R} p(y,t) \left[ \int_{R} \phi(x) T(x,t+\Delta t \mid y,t) dx \right] dy
$$

### 1.3 Taylor Expand $\phi$ at $y$

Define the increment $\Delta := x-y$, i.e. $x=y+\Delta$. For fixed $y$, expand $\phi(x)=\phi(y+\Delta)$ around $y$:

$$
\phi(y+\Delta) = \sum_{n=0}^{\infty} \frac{\Delta^n}{n!} \phi^{(n)}(y)
$$

Substitute into the inner integral and interchange summation and integration:

$$
\int_{R} \phi(x) T(x,t+\Delta t \mid y,t) dx = \sum_{n=0}^{\infty} \frac{\phi^{(n)}(y)}{n!} \int_{R} (x-y)^n T(x,t+\Delta t \mid y,t) dx
$$

### 1.4 Define Conditional Moments $m_n$ and Obtain the Conservative Form

Define the conditional moments (integrating over the endpoint variable):

$$
m_n(y,t;\Delta t) := \int_{R} (x-y)^n T(x,t+\Delta t \mid y,t) dx
$$

Then the above can be written as:

$$
\int_{R} \phi(x) p(x,t+\Delta t) dx = \sum_{n=0}^{\infty} \frac{1}{n!} \int_{R} p(y,t) m_n(y,t;\Delta t) \phi^{(n)}(y) dy
$$

Integrate by parts $n$ times on the RHS (assuming boundary terms vanish):

$$
\int_{R} p(y,t) m_n(y,t;\Delta t) \phi^{(n)}(y) dy = (-1)^n \int_{R} \phi(y) \partial_y^n [ m_n(y,t;\Delta t) p(y,t) ] dy
$$

Substitute back and use the arbitrariness of $\phi$ to get the strong form:

$$
p(x,t+\Delta t) = \sum_{n=0}^{\infty} \frac{(-1)^n}{n!} \partial_x^n [ m_n(x,t;\Delta t) p(x,t) ]
$$

Note that $m_0(x,t;\Delta t)=1$. Drop the zeroth-order term and divide by $\Delta t$. Define:

$$
A_n(x,t) := \lim_{\Delta t\to 0} \frac{m_n(x,t;\Delta t)}{\Delta t} = \lim_{\Delta t\to 0} \frac{1}{\Delta t} E[(\Delta X)^n \mid X_t=x]
$$

This yields the 1D Kramers-Moyal expansion:

$$
\partial_t p(x,t) = \sum_{n=1}^{\infty} \frac{(-1)^n}{n!} \partial_x^n [ A_n(x,t) p(x,t) ]
$$

### 1.5 Diffusion-Scaling Assumption → Truncate to 2nd Order → Fokker-Planck

If the diffusion scaling assumption holds:

- $E[\Delta X]=O(\Delta t)$,
- $E[(\Delta X)^2]=O(\Delta t)$,
- $E[(\Delta X)^n]=O((\Delta t)^{n/2})$, $n\ge 3$,

then $A_1,A_2$ are finite and $A_{n\ge3}=0$, so the Kramers-Moyal expansion truncates to:

$$
\partial_t p(x,t) = -\partial_x [ A_1(x,t) p(x,t) ] + \frac12 \partial_x^2 [ A_2(x,t) p(x,t) ]
$$

i.e. the 1D Fokker-Planck equation.

### 1.6 Relation to Random Walks: a Special Case of CK

The CK → Kramers-Moyal → FP chain above is the same construction as in the [random-walk notes](https://padiac.github.io/post.html?slug=diffusion-detailed-balance-random-walks-to-mcmc) (see also [this one](https://padiac.github.io/post.html?slug=diffusion-random-walks-diffusion-mcmc-and-dmc)); only the transition kernel differs.

The one-step random-walk rule

$$ p(x,t+\Delta t) = p(x-\Delta x,t) T_+ + p(x+\Delta x,t) T_- $$

looks like a discrete sum over the two neighbouring sites, but it *is* the CK equation, with the kernel taken to be a pair of deltas:

$$ T(x \mid y) = T_+ \delta(x-y-\Delta x) + T_- \delta(x-y+\Delta x) $$

Substituting into $\int T(x\mid y) p(y,t) dy$, the deltas pick out two points and recover the line above. So "two discrete neighbours" and "integrate over $dy$" are the same equation; a continuous kernel simply cannot be written site by site, so the integral form is kept.

The technique also differs by one layer. With a two-delta kernel one can Taylor expand $p(x \pm \Delta x)$ directly; for a general kernel one cannot, which is why we first multiply by a test function $\phi$, expand, and integrate by parts back to the strong form -- the weak method in this section's title.

**The real difference is $m_0$.** Section 1.4 used $m_0 = 1$, which is equivalent to assuming probability conservation. The random-walk note carries a reaction term $\mu$, so the total transition probability out of $y$ is

$$ m_0 = \int T(x\mid y) dx = 1 - \mu(y) \Delta t \neq 1 $$

The zeroth-order term then no longer cancels, and after dividing by $\Delta t$ it leaves

$$ \frac{m_0 p - p}{\Delta t} = -\mu p $$

which is exactly where the $-\mu p$ of the diffusion-reaction equation comes from. In one line: $m_0 = 1$ gives pure diffusion (FP), $m_0 = 1 - \mu \Delta t$ gives diffusion-reaction.

Finally, the diffusion-scaling assumption $E[(\Delta X)^2] = O(\Delta t)$ of section 1.5 is $(\Delta x)^2 = 2D\Delta t$ in the random-walk notes and $\beta_t = \beta(t)\Delta t$ in DDPM. All three are the same condition: make the second-order term survive at $O(1)$ after dividing by $\Delta t$, neither diverging nor vanishing.


## 2. Fokker–Planck and Itô SDE

Consider the 1D Itô SDE

$$
dX_t = a(X_t,t)\,dt + b(X_t,t)\,dW_t.
$$

Below we start from the SDE, compute its conditional moments step by step, and plug them into the Kramers–Moyal coefficients of Section 1.

**Step 1: meaning of the SDE.** The notation above means that over a small step $\Delta t$ the increment satisfies

$$
\Delta X = a(X_t,t)\,\Delta t + b(X_t,t)\,\Delta W + (\text{higher order}),
\qquad \Delta X := X_{t+\Delta t} - X_t,\quad \Delta W := W_{t+\Delta t} - W_t .
$$

**Step 2: properties of $\Delta W$.** From the definition of Brownian motion:

- mean zero;
- variance $\Delta t$: increments over non-overlapping intervals are independent, so variances add and the variance is proportional to the interval length (see the diffusion scaling in Section 1.2 of the random-walk note);
- independent of $X_t$: $X_t$ depends only on the noise before $t$, while $\Delta W$ is the noise after $t$.

Hence

$$
\Delta W = \sqrt{\Delta t}\,\varepsilon, \qquad \varepsilon \sim \mathcal N(0,1).
$$

**Step 3: first conditional moment.** Take the conditional expectation of Step 1 given $X_t=x$. Then $a,b$ are evaluated at $x$ and are constants; $\Delta W$ is independent of $X_t$ with mean zero:

$$
E[\Delta X \mid X_t=x] = a(x,t)\,\Delta t + b(x,t)\cdot 0 = a(x,t)\,\Delta t + o(\Delta t).
$$

**Step 4: second conditional moment.** Square Step 1 and take the expectation. The cross term is linear in $\Delta W$ and has zero mean; the noise term gives the variance $\Delta t$:

$$
E[(\Delta X)^2 \mid X_t=x] = a^2\Delta t^2 + 2ab\,\Delta t\cdot 0 + b(x,t)^2\,\Delta t = b(x,t)^2\,\Delta t + o(\Delta t).
$$

**Step 5: third order and higher.** Every term in the expansion is at least of order $\Delta t^{3/2}$; the leading one is $b^n E[(\Delta W)^n] = b^n \Delta t^{n/2} E[\varepsilon^n]$, so

$$
E[(\Delta X)^n \mid X_t=x] = O(\Delta t^{n/2}), \qquad n \ge 3 .
$$

**Step 6: Kramers–Moyal coefficients.** By definition

$$
A_n(x,t) := \lim_{\Delta t\to 0} \frac{1}{\Delta t} E[(\Delta X)^n\mid X_t=x],
$$

and Steps 3 to 5 give

$$
A_1(x,t) = a(x,t), \qquad A_2(x,t) = b(x,t)^2, \qquad A_{n}(x,t) = 0 \ (n\ge 3).
$$

Note that the vanishing of the higher coefficients is not an extra assumption here; it follows directly from $\Delta W \propto \sqrt{\Delta t}$: the SDE satisfies exactly the diffusion scaling of Section 1.5. Kramers–Moyal truncates at second order and gives the 1D Fokker–Planck equation:

$$
\partial_t p(x,t) = -\partial_x\big[a(x,t) p(x,t)\big] + \frac12 \partial_x^2 \big[b(x,t)^2 p(x,t)\big].
$$

This links an Itô SDE with its FP:

- Drift $a(x,t)$ ↔ first-order term in FP
- Diffusion $b(x,t)$ ↔ second-order term
- Note this is the forward FP; the reverse FP is

$$
-\partial_t p(x,t) = \partial_x\big[a(x,t) p(x,t)\big] + \frac12 \partial_x^2 \big[b(x,t)^2 p(x,t)\big].
$$



## 3. Continuity Equation and Probability Flow ODE

Consider particles in $\mathbb{R}^d$ following deterministic ODE
$$
\frac{dX_t}{dt} = h(X_t,t),
$$
with smooth velocity field $h(x,t)$. The spatial distribution induces a time-varying density $p_t(x)$. Goal: derive the continuity equation for the density:

$$
\partial_t p_t(x) = - \nabla_x \cdot \bigl(h(x,t) p_t(x)\bigr),
$$
expressing conservation of “mass” (probability).

---

### 3.1 **Mass and Flux in a Region**

For any bounded region $B \subset \mathbb{R}^d$, mass is
$$
M_B(t) := \int_B p_t(x)dx.
$$

Particles only cross boundary $\partial B$, so the change in $M_B(t)$ is determined by boundary flux. With outward normal $n(x)$, flux out of $B$:
$$
\int_{\partial B} p_t(x) h(x,t)\cdot n(x) dS.
$$

“Time change of mass inside = negative outward flux”:
$$
\frac{d}{dt} \int_B p_t(x)dx
= - \int_{\partial B} p_t(x) h(x,t)\cdot n(x) dS.
$$

---

### 3.2 **Divergence Theorem**

Convert boundary integral to volume integral:
$$
\int_{\partial B} p_t h\cdot n dS
= \int_B \nabla_x \cdot (p_t h) dx.
$$

Substitute:
$$
\frac{d}{dt} \int_B p_t(x)dx
= - \int_B \nabla_x \cdot \bigl(p_t(x) h(x,t)\bigr) dx.
$$

---

### 3.3 **Move Time Derivative Inside Integral**

Under smoothness,
$$
\int_B \partial_t p_t(x) dx
= - \int_B \nabla_x \cdot \bigl(p_t(x) h(x,t)\bigr) dx.
$$

---

### 3.4 **$B$ Arbitrary ⇒ Integrands Equal**

Since true for any $B$, the integrands must match almost everywhere:
$$
\partial_t p_t(x)
= - \nabla_x \cdot \bigl(h(x,t) p_t(x)\bigr).
$$

This is the continuity (Liouville) equation, guaranteeing total mass conservation:
$$
\frac{d}{dt} \int_{\mathbb{R}^d} p_t(x) dx = 0.
$$

---

### 3.5 **Summary: Particle ODE ↔ Density PDE**

Overall,
$$
dx = h(x,t)dt
\Longleftrightarrow
\partial_t p_t(x) = - \nabla_x \cdot \bigl(h(x,t) p_t(x)\bigr).
$$

## 4. Probability Flow ODE of the Forward SDE (Murphy 25.47)

Forward SDE $dx_t = f(x_t,t) dt + g(t) dW$ has FP

$$
\partial_t p_t = -\nabla \cdot (f p_t) + \tfrac12 g(t)^2 \Delta_x p_t
$$

Using $\Delta_x p_t = \nabla \cdot (p_t \nabla \log p_t)$,

$$
\partial_t p_t = -\nabla \cdot \big[(f - \tfrac12 g^2 \nabla \log p_t) p_t\big]
$$

Thus the corresponding deterministic ODE is

$$
dx_t = \big[f(x_t,t) - \tfrac12 g(t)^2 \nabla_x \log p_t(x_t)\big] dt
$$


## 5. Time Reversal and the Reverse SDE (Murphy 25.49)

Starting from the forward SDE, there exists a “time-reversed” SDE whose drift contains an extra score-related correction term.

### 5.1 Forward SDE and Marginal Distributions

Consider the forward Itô SDE

$$
dx_t = f(x_t,t) dt + g(t) dW,
\qquad t \in [0,T].
$$

Denote the marginal density of the stochastic process by

$$
X_t \sim q_t(x), \qquad \text{也就是密度 } q_t(x) = \text{Prob}(X_t \in dx).
$$

We know that given an initial distribution $q_0$, the solution $X_t$ of the SDE has a corresponding density $q_t$ at each time $t$.

### 5.2 Definition of the Reverse-Time Process

Intuitively, “time reversal” means viewing the same trajectory backward. More formally:

Define a new process

$$
Y_\tau := X_{T - \tau}, \qquad \tau \in [0,T].
$$

This implies:

- When $\tau = 0$, we have $Y_0 = X_T$.
- When $\tau = T$, we have $Y_T = X_0$.

That is, $Y_\tau$ is the time-reversed version of $X_t$.

We want an SDE such that $Y_\tau$, as its solution, has marginals equal to the distribution of $X_{T-\tau}$, namely $q_{T-\tau}$.

To avoid introducing too many new symbols, we will still use $t$ to denote the “backward” time parameter below; just remember:

- The “forward SDE” is $t$ from $0$ to $T$.
- The “reverse SDE” is written on the same $t$ axis, but the sequence of marginals goes from $T$ back to $0$.

### 5.3 Discrete-Time Intuition

First imagine a discrete-time version with step size $\Delta t$, giving a Markov chain

$$
X_{k+1} \sim p(x_{k+1} \mid x_k), \qquad k = 0,1,\dots,N-1,
$$

with corresponding marginals $q_k(x)$. The forward evolution is

$$
q_{k+1}(x') = \int p(x' \mid x) q_k(x) dx.
$$

If we want to view the chain backward, i.e. generate $X_k$ from $X_{k+1}$, Bayes' rule gives the “reverse conditional distribution”:

$$
\tilde{p}(x \mid x') = \text{Prob}(X_k = x \mid X_{k+1} = x') = \frac{p(x' \mid x) q_k(x)}{q_{k+1}(x')}.
$$

We can see that the reverse transition kernel depends not only on the forward transition kernel $p(x' \mid x)$, but also on the marginals $q_k$ and $q_{k+1}$. This is why $\nabla_x \log q_t(x)$ appears in continuous time: the marginal density $q_t$ enters the expression for the “reverse dynamics”.

### 5.4 Continuous-Time Form from Anderson's Theorem

In the continuous-time limit, the above idea can be made rigorous via Anderson's time-reversal theorem. The conclusion is:

Suppose $X_t$ satisfies the forward SDE
 
$$
  dx_t = f(x_t,t) dt + g(t) dW, \qquad t \in [0,T],
$$
 
with marginal density $q_t(x)$. Then define the “time-reversal process” $Y_\tau = X_{T-\tau}$. One can prove that $Y_t$ also satisfies an Itô SDE of the form
 
 $$
  dx_t = \big[ f(x,t) - g(t)^2 \nabla_x \log q_t(x) \big] dt + g(t) dW,
 $$
 
where $W_t$ is the “reverse” Wiener process.

In other words, the reverse SDE and the forward SDE have the same diffusion coefficient $g(t)$, but the drift has an extra term $ -g(t)^2 \nabla_x \log q_t(x), $

which is the score correction term. Murphy Eq. 25.49 is exactly this result written directly.

### 5.5 Score-Network Approximation

In practice, we do not know the true data distribution $q_t(x)$, so we do not know its score

$$
\nabla_x \log q_t(x).
$$

Therefore we introduce a neural network $s_\theta(x,t)$ to approximate the score at each time $t$:

$$
s_\theta(x,t) \approx \nabla_x \log q_t(x).
$$

Thus, the “implementable” reverse SDE in practice is obtained by replacing $\nabla_x \log q_t(x)$ with $s_\theta(x,t)$.

### 5.6 Connection

Starting from the Chapman–Kolmogorov transition kernel, taking the Kramers–Moyal limit yields the Fokker–Planck equation (i.e. the infinitesimal generator), which is the **central object** in the whole chain.
The SDE and the probability-flow ODE are not derived from each other directly; instead, they are **two different realizations of the same Fokker–Planck generator**: the SDE describes the stochastic path-level realization, while the ODE describes deterministic transport of the density.

Therefore, the Fokker–Planck equation bridges CK, SDE, and ODE. When time reversal changes the probability current in FP, the corresponding reverse SDE must change; as reflected in the derivation above, the left-hand-side sign flips while the right-hand side stays the same, and the next section shows that the ODE is unchanged.

```mermaid
flowchart TD
    A["Transition kernel / Chapman–Kolmogorov"] --> B["Fokker–Planck equation (generator)"]
    B --> C["Stochastic differential equation (SDE)"]
    B --> D["Probability-flow ODE"]
    C -. Same marginals .- D
```

---
## 6. Apply to DDPM (25.50, 25.52, 25.53)

### 6.1 DDPM Forward SDE Form

Discrete DDPM noising converges to the continuous SDE

$$
dx_t = -\frac{1}{2} \beta(t) x_t dt + \sqrt{\beta(t)} dW.
$$

Here

- $f(x,t) = -\frac{1}{2} \beta(t) x$
- $g^2(t) = \beta(t)$

### 6.2 Reverse SDE (Murphy 25.50)

Plug $f,g$ into Anderson’s reverse SDE:

Forward:

$$
dx_t = -\frac{1}{2} \beta(t) x_t dt + \sqrt{\beta(t)} dW.
$$

With marginals $q_t(x)$, the reverse SDE is

$$
dx_t = \left[ -\frac{1}{2} \beta(t) x_t - \beta(t) \nabla_{x_t} \log q_t(x_t) \right] dt + \sqrt{\beta(t)} dW.
$$

Drift = original linear term $ -\tfrac12 \beta(t) x_t $ plus a score correction $ -\beta(t) \nabla_{x_t} \log q_t(x_t) $.

### 6.3 Approximate Score with $s_\theta$ (25.52)

Train $s_\theta(x,t)$ to approximate the score:

$$
s_\theta(x_t,t) \approx \nabla_{x_t} \log q_t(x_t).
$$

Replace the score to get the implementable reverse SDE:

$$
dx_t = \left[ -\frac{1}{2} \beta(t) x_t - \beta(t) s_\theta(x_t,t) \right] dt + \sqrt{\beta(t)} dW.
$$

Or compactly

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + 2 s_\theta(x_t,t) \big] dt + \sqrt{\beta(t)} dW.
$$

This is Murphy Eq. (25.52).

### 6.4 Euler–Maruyama Discretization (25.53)

For general SDE

$$
dx_t = \mu(x_t,t) dt + \sigma(t) dW,
$$

Euler–Maruyama with step $\Delta t$ gives

$$
x_{t - \Delta t} = x_t + \mu(x_t,t) \Delta t + \sigma(t) \sqrt{\Delta t} \varepsilon_t,
$$

with $\varepsilon_t \sim \mathcal{N}(0,I)$.

For DDPM reverse SDE, drift

$$
\mu(x_t,t) = -\frac{1}{2} \beta(t) [x_t + 2 s_\theta(x_t,t)],
$$

diffusion

$$
\sigma(t) = \sqrt{\beta(t)}.
$$

Plugging yields the discrete reverse update:

$$
x_{t - 1} = x_t + \frac{1}{2} \beta(t) [x_t + 2 s_\theta(x_t,t)] \Delta t +  \sqrt{\beta(t) \Delta t} \varepsilon_t.
$$

This is Eq. (25.53).

---

## 7. FP → ODE Again: Reverse Probability Flow ODE (25.54, 25.55)

Here the logic mirrors “forward SDE → FP → probability flow ODE,” but for the reverse SDE.

### 7.1 FP of the Reverse SDE

Start from the reverse SDE (with $s_\theta$):

$$
dx_t = \big[ f(x_t,t) - g(t)^2 s_\theta(x_t,t) \big] dt + g(t) dW.
$$

Write abstractly:

- Drift $\tilde{f}(x,t) = f(x,t) - g(t)^2 s_\theta(x,t)$
- Diffusion $g(t)$

Forward FP for this reverse SDE (note sign flip):

$$
\partial_t p_t(x) =  - \nabla_x \cdot \big( \tilde{f}(x,t) p_t(x) \big) - \frac{1}{2} g(t)^2 \Delta_x p_t(x).
$$

So

$$
\partial_t p_t(x) =  - \nabla_x \cdot \big( [f(x,t) - g(t)^2 s_\theta(x,t)] p_t(x) \big) - \frac{1}{2} g(t)^2 \Delta_x p_t(x).
$$

### 7.2 Write Diffusion Term as Divergence

Using

$$
\Delta_x p_t(x) = \nabla_x \cdot \big( \nabla_x p_t(x) \big),
$$

and

$$
\nabla_x p_t(x) = p_t(x) \nabla_x \log p_t(x),
$$

we get

$$
\Delta_x p_t(x) = \nabla_x \cdot \big( p_t(x) \nabla_x \log p_t(x) \big).
$$

Thus

$$
\frac{1}{2} g(t)^2 \Delta_x p_t(x) = \frac{1}{2} g(t)^2 \nabla_x \cdot \big( p_t(x) \nabla_x \log p_t(x) \big).
$$

### 7.3 Merge Drift and Diffusion

Substitute into FP:

$$
\partial_t p_t(x) = - \nabla_x \cdot \big( [f - g^2 s_\theta] p_t \big) - \frac{1}{2} g^2 \nabla_x \cdot \big( p_t \nabla_x \log p_t \big).
$$

Omitting explicit $(x,t)$ for brevity ($p_t=p_t(x)$, $f=f(x,t)$, $s_\theta=s_\theta(x,t)$, $g=g(t)$):

First term

$$
 {} - \nabla_x \cdot \big( [f - g^2 s_\theta] p_t \big),
$$

Second term

$$
\frac{1}{2} g^2 \nabla_x \cdot \big( p_t \nabla_x \log p_t \big).
$$

Combine as one divergence:

$$
\partial_t p_t = - \nabla_x \cdot \Big( [f - g^2 s_\theta] p_t + \frac{1}{2} g^2 p_t \nabla_x \log p_t \Big).
$$

Note the sign: writing the second term as

$$
+\frac{1}{2} g^2 \nabla_x \cdot(\cdots) = - \nabla_x \cdot\Big( \frac{1}{2} g^2 p_t \nabla_x \log p_t\Big),
$$

gives

$$
\partial_t p_t = - \nabla_x \cdot \Big( [f - g^2 s_\theta] p_t + \frac{1}{2} g^2 p_t \nabla_x \log p_t \Big).
$$

In the ideal case with the true score in drift,

$$
s_\theta(x,t) = \nabla_x \log p_t(x),
$$

the vector field simplifies:

$$
[f - g^2 s_\theta] + \frac{1}{2} g^2 \nabla_x \log p_t = f - g^2 \nabla_x \log p_t + \frac{1}{2} g^2 \nabla_x \log p_t = f - \frac{1}{2} g^2 \nabla_x \log p_t.
$$

Thus the reverse probability flow ODE uses drift

$$
f(x,t) - \frac{1}{2} g(t)^2 s_\theta(x,t),
$$

not $f - g^2 s_\theta$. The reverse probability flow ODE:

$$
dx_t = \big[ f(x_t,t) - \frac{1}{2} g(t)^2 s_\theta(x_t,t) \big] dt.
$$

### 7.4 Plug in DDPM’s $f,g$ to Get (25.55)

For DDPM,

$$
f(x,t) = -\frac{1}{2} \beta(t) x, \qquad g(t) = \sqrt{\beta(t)}.  $$

Then

$$
f(x_t,t) - \frac{1}{2} g(t)^2 s_\theta(x_t,t) = -\frac{1}{2} \beta(t) x_t -
\frac{1}{2} \beta(t) s_\theta(x_t,t).
$$

Many papers absorb $\beta(t)^2$ into a rescaled time; Murphy writes the simple form:

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] dt,
$$

the reverse diffusion ODE (Eq. 25.55). Euler discretization:

$$
x_{t - \Delta t} = x_t + \frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] \Delta t.
$$

This is the deterministic ODE sampling rule (no stochastic noise).

---

## 8. Reverse SDE = ODE + Langevin Noise (25.57)

The reverse SDE can be split into a probability-flow ODE part plus a score-aligned Langevin part.

### 8.1 From Eq. 25.52

Recall reverse SDE with $s_\theta$:

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + 2 s_\theta(x_t,t) \big] dt + \beta(t) dW.
$$

Expand:

$$
dx_t = -\frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] dt - \frac{1}{2} \beta(t) s_\theta(x_t,t) dt + \beta(t) dW.
$$

### 8.2 Identify ODE vs Langevin Parts

Split as:

- First term

  $$
  -\frac{1}{2} \beta(t) \big[ x_t + s_\theta(x_t,t) \big] dt
  $$

  is exactly the reverse probability-flow ODE drift.

- Remaining terms

  $$
  -\frac{1}{2} \beta(t) s_\theta(x_t,t) dt + \beta(t) dW
  $$

  form a Langevin step along the score direction plus Gaussian noise.

So the full SDE can be viewed as:

- Take a small ODE step along the probability-flow field,
- Then apply a bit of Langevin noise correction.

### 8.3 Sampling Strategies

Common options:

1. **Pure SDE sampling**  
   Use the full reverse SDE (25.52) with Euler–Maruyama; add noise every step → stochastic trajectories.

2. **Pure ODE sampling (deterministic)**  
   Drop the noise/Langevin part, keep only the reverse probability-flow ODE (25.55). Given the same $x_T$, solving the ODE yields the same $x_0$ deterministically.

3. **Hybrid (ODE + light Langevin)**  
   Use the split in 25.57: mostly ODE trajectory with occasional Langevin steps to “correct” the distribution.

Core idea: **The same set of marginals $q_t$ can be generated by a reverse SDE or a reverse ODE; the SDE can be decomposed into ODE + Langevin noise.**

With the earlier chain CK → Kramers–Moyal → FP → SDE → probability-flow ODE, we now connect Murphy’s Eqs. 25.49, 25.50, 25.52, 25.53, 25.54, 25.55, 25.57 into a single unified picture.

---

## 9. Summary: SDE ↔ FP ↔ ODE ↔ Time Reversal at a Glance

- CK: $p(x,t+\Delta t) = \int T(x,t+\Delta t \mid y,t) p(y,t) dy$
- Change variable $\Delta = x-y$, Taylor expand, define $M_n,A_n$
- Kramers–Moyal: $\partial_t p = \sum_{n\ge1} (-1)^n/n! \partial_x^n[A_n p]$
- Diffusion scaling, truncate high order → FP: $\partial_t p = -\partial_x[A_1 p] + \tfrac12 \partial_x^2[A_2 p]$
- Itô link: $A_1=a, A_2=b^2$ → SDE $dx = a dt + b dW$
- Continuity equation: $\partial_t p = -\nabla \cdot (h p)$ ↔ $dx = h dt$
- Forward SDE FP: $-\nabla \cdot (f p) + \tfrac12 g^2 \Delta p$, rewrite as PF ODE $dx = [f - \tfrac12 g^2 \nabla \log p] dt$ (25.47)
- Anderson time reversal: reverse SDE $dx = [f - g^2 \nabla \log q_t] dt + g dW$ (25.49)
- DDPM forward $f=-\tfrac12 \beta x, g=\beta$ → reverse SDE (25.50); replace by $s_\theta$ (25.52)
- FP→ODE again: diffusion “eats half the score,” reverse PF ODE $dx = [f - \tfrac12 g^2 s_\theta] dt$ (25.54), plug DDPM → $dx = -\tfrac12 \beta(t)[x + s_\theta] dt$ (25.55)
- Reverse SDE can be seen as ODE + Langevin noise (25.57)

Whole chain fixed by the initial sign convention $\Delta = x - y$ and the Itô FP correspondence; all signs and coefficients follow.

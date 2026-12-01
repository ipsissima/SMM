# Mathematical formulation of SMM-I

This guide records the assumptions, exact results, and numerical acceptance criteria of the 30 November 2026 foundational revision. It is not a substitute for the manuscript's full proofs or physiological interpretation.

## 1. Independent spatial operators

Let \(V=\{0,\ldots,N-1\}\). A neuronal interaction operator \(W_n\) may be directed; extracellular and glial transport are modeled by symmetric weighted Laplacians \(L_r=B_r\operatorname{diag}(w_r)B_r^\top\succeq0\), \(w_r\geq0\), with \(L_r\mathbf1=0\). Put \(E=D_eL_e,\ G=D_gL_g\). The identified quantity is the weighted operator, not the diffusivity and weights separately.

In the passive deviation model, with \(\phi_e,\phi_a,\kappa_e,\kappa_a>0,\ \kappa_N\geq0\),

$$
\phi_e\dot k=-[(\kappa_e+\kappa_N)I+E]k+\kappa_a a+u,\quad
\phi_a\dot a=\kappa_e k-(\kappa_a I+G)a .
$$

This model excludes neuronal feedback and direct glial forcing unless explicitly stated. The energy \(\mathcal E=(\kappa_e\phi_e\|k\|^2+\kappa_a\phi_a\|a\|^2)/2\) obeys

$$
\dot{\mathcal E}=-\|\kappa_e k-\kappa_a a\|^2-\kappa_e\kappa_N\|k\|^2-\kappa_e k^\top E k-\kappa_a a^\top G a
$$

in the unforced case. For positive clearance this gives strict decay outside the origin. At zero clearance conserved inventory modes can remain. This is not a stability result for a closed neuronal feedback loop.

## 2. Exact conditional recovery and conditioning

For \(s>0\), set \(P=(\phi_e s+\kappa_e+\kappa_N)I+E\), \(Q=(\phi_a s+\kappa_a)I+G\), \(c=\kappa_a\kappa_e\). Elimination of the glial state yields

$$
H=(P-cQ^{-1})^{-1},\qquad G=c(P-H^{-1})^{-1}-(\phi_a s+\kappa_a)I.
$$

Indeed \(Q\succ0\) and \(P-cQ^{-1}\succeq(\phi_e s+\kappa_N+\kappa_e\phi_a s/(\phi_a s+\kappa_a))I\succ0\). No exchange of operator order is used. Recovery requires exact full input–output transfer, known \(P,c,\phi_a,\kappa_a\), and the calibrated passive model. It does not follow from a partial observation matrix \(CHB\).

Differentiating yields \(\delta G=-c^{-1}QH^{-1}(\delta H)H^{-1}Q\). The exact induced Frobenius norm on symmetric perturbations is \(\|QH^{-1}\|_2^2/c\), attained by a rank-one perturbation along a leading right singular vector. For \(G\ne0\), relative local condition number

$$
\mathcal K(s)=\frac{\|QH^{-1}\|_2^2\|H\|_F}{c\|G\|_F}.
$$

This is worst-case sensitivity of the unrestricted inverse map, not an estimator variance or a statement about recoverability from noisy finite data.

## 3. Pathway order and uniform blindness

For zero initial deviations and constant extracellular drive \(u\), the passive generator expansion gives first possible terms \(\partial_{D_e}k=-L_eu\,t^2/(2\phi_e^2)+O(t^3)\) and \(\partial_{D_g}k=-\kappa_e\kappa_a L_gu\,t^4/(24\phi_e^2\phi_a^2)+O(t^5)\). A strictly downstream neuronal state adds one time power. Direct glial drive gives \(\partial_{D_g}k=-\kappa_a L_gv\,t^3/(6\phi_e\phi_a^2)+O(t^4)\). These are chemical path-length results; coefficients can vanish. Electrical migration can produce faster pathways. Homogeneous parameters and uniform inputs preserve the uniform subspace, where both Laplacians vanish.

## 4. Quantitative chemical mobility window

For connected \(G_i\) with spectral gaps \(\lambda_i>0\) on \(\mathbf1^\perp\), compare \(\mu G_i\) at identical \(E\), coefficients, initial state \((k_0,0)\), and \(\sup_{[0,T]}\|u\|\le U\). Define

$$
M_T=\sqrt{\kappa_e\phi_e}\|k_0\|+T\sqrt{\kappa_e/\phi_e}\,U,\quad K_T=M_T/\sqrt{\kappa_e\phi_e},
\quad C_T=\frac{TM_T\|G_1-G_2\|}{\phi_a\sqrt{\kappa_e\phi_e}}.
$$

Then the supremum of \(\|\Delta k\|\) over \([0,T]\) satisfies

$$
\|\Delta k\|_{\infty,T}\le\min\left(C_T\mu,\frac{\kappa_a\kappa_e K_T}{\kappa_e+\kappa_N}
\left[\frac1{\kappa_a+\mu\lambda_1}+\frac1{\kappa_a+\mu\lambda_2}\right]\right).
$$

Proof outline: in the energy-scaled coordinates the generator is symmetric dissipative and contractive. Duhamel's formula gives the first term. Projection onto \(\mathbf1^\perp\) gives \(\|a_{i,\perp}\|_{\infty,T}\le\kappa_e K_T/(\kappa_a+\mu\lambda_i)\). The spatial means are identical for both systems. The common extracellular semigroup has decay rate at least \((\kappa_e+\kappa_N)/\phi_e\), giving the second bound. The contrast is \(O(\mu)\) and \(O(\mu^{-1})\) at the endpoints. Continuity implies a positive intermediate maximum if the input and observation yield nonzero contrast. Disconnected graphs with different nullspaces are outside this conclusion.

## 5. Frozen-concentration electrical response

On \(H=\mathbf1^\perp\), let \(G_i,E_c\succ0\) be restricted conductance Laplacians, \(g_m>0\), and \(B_i(m)=[(mG_i)^{-1}+E_c^{-1}]^{-1}\). For a prescribed reversal-voltage perturbation \(e\), \(j=J_i(m)e\), with

$$
J_i=-g_m B_i(B_i+g_mI)^{-1}.
$$

By the inverse difference identity and \(B_i\preceq mG_i,\ B_i\preceq E_c\),

$$
\|J_1-J_2\|\le\|G_1^{-1}-G_2^{-1}\|\min\{m\|G_1\|\|G_2\|,\ m^{-1}\|E_c\|^2\}.
$$

The map \(J=-g_mI+g_m^2(B+g_mI)^{-1}\) is 1-Lipschitz in \(B\). For distinct \(G_i\), the operator-norm endpoint orders are sharp: \(J_1-J_2=-m(G_1-G_2)+O(m^2)\); at large \(m\), with \(Q_c=(E_c+g_mI)^{-1}\), the leading term is \(m^{-1}g_m^2 Q_c E_c(G_1^{-1}-G_2^{-1})E_cQ_c\). Both leading matrices are nonzero. A specific input/projection can annihilate the leading contrast. Uniform reversal shifts induce no axial current. In a uniform one-dimensional electrical approximation the length is \(\ell=[g_m((m\sigma_g)^{-1}+\sigma_e^{-1})]^{-1/2}\). Rescaling a physical graph is not equivalent to changing electrode spacing on fixed tissue. These are frozen-concentration results, not full EDNM theorems.

## 6. Objective and discrete sensitivity

The final protocol samples 15 time labels at seven sites in each of two channels per source. \(D^2=\sum (\Delta K/0.001\ {\rm mM})^2+(\Delta V/0.01\ {\rm mV})^2\). The scales are illustrative weighting conventions, not empirically estimated independent noise. For the twelve weights, \(x=(w-l)/(h-l)\); the optimized normalized objective is \(F=D^2/(2D^2_{\rm prior})\), with the original normalization retained in each case.

For the discrete residual \(R_n(y_n,y_{n-1},x)=0\), the implicit derivative is

$$
S_n=-(D_{y_n}R_n)^{-1}(D_{y_{n-1}}R_nS_{n-1}+D_x R_n).
$$

Gate updates are differentiated consistently. The final implementation reconstructs the compiled residual's actual lagged-state conventions, incorporates the extracellular volume constraint, checks off-manifold residual equivalence and uses extended-precision iterative refinement. It computes first derivatives via complex-step and directional second derivatives at two resolutions. Independent whole-trajectory Richardson checks use the unchanged forward model. The acceptance threshold \(10^{-7}\) is applied in the normalized coordinates; the Hessian is checked for positive curvature relative to numerical disagreement. See original [driver](ednm/validation/graph_extensions/smm_i_discrete_tangent.py) and [archive verification](../scripts/verify_smm_i.py).

The positive-curvature and near-stationary results give strong numerical evidence for local minima, not a mathematically certified global optimum or a proof of nonlinear nonrepresentability. The minimum over the whole rival family is bounded *above*, not below, by the achieved positive objective. The exact mathematical identification result pertains to the calibrated passive system, not the full nonlinear optimization.

<!-- Written on 2026-10-12 as a new topic note. Review status: draft; awaiting the user's physics and mathematics review. -->

# Interacting Spin Waves to Order $S^0$

Linear spin-wave theory keeps the Holstein–Primakoff Hamiltonian to quadratic order in the bosons. The next terms in the expansion contain three and four bosons, and they are smaller by powers of $S^{-1/2}$. Treated in perturbation theory about the LSWT vacuum, they give the ground-state energy through order $S^0$, the magnon energies through relative order $1/S$, the $1/S$ shift of the classical spin directions, and the magnon decay rate. This note derives the cubic and quartic boson terms of a bilinear spin Hamiltonian with exchange and Zeeman terms, states the perturbative formulas built from them, and lists where the expansion is not defined. Single-ion terms are excluded, for the reason given in Where the Expansion Is Not Defined.

## Holstein–Primakoff Expansion Beyond Quadratic Order

The exact Holstein–Primakoff representation in the local frame of site $I$ is

$$
\hat{\widetilde S}_I^+=\sqrt{2S_I-\hat n_I}\;\hat a_I,
\qquad
\hat{\widetilde S}_I^-=\hat a_I^\dagger\sqrt{2S_I-\hat n_I},
\qquad
\hat{\widetilde S}_I^0=S_I-\hat n_I .
$$

Expanding the square root, $\sqrt{2S_I-\hat n_I}=\sqrt{2S_I}\,\big(1-\hat n_I/4S_I\big)+O(S_I^{-3/2})$, and using $\hat n_I\hat a_I=\hat a_I^\dagger\hat a_I\hat a_I$, the laboratory spin operator of Spin Operator in the Local Circular Basis in research note *LSWT boson Hamiltonian* becomes

<!-- eq 1: eq-nlswt-spin-operator -->

$$
\hat{\mathbf S}_I
=\left(S_I-\hat n_I\right)\mathbf e_I^0
+\sqrt{S_I}\left(\mathbf e_I^-\hat a_I+\mathbf e_I^+\hat a_I^\dagger\right)
-\frac{1}{4\sqrt{S_I}}\left(\mathbf e_I^-\hat a_I^\dagger\hat a_I\hat a_I+\mathbf e_I^+\hat a_I^\dagger\hat a_I^\dagger\hat a_I\right)
+O(S_I^{-3/2}). \tag{1}
$$

Every term is normal ordered on its site, and operators on different sites commute, so the boson Hamiltonian obtained by inserting Eq. (1) into a bilinear spin Hamiltonian is normal ordered. To write it compactly, we use the transverse operators $\hat a_I^-\equiv\hat a_I$ and $\hat a_I^+\equiv\hat a_I^\dagger$, which accompany $\mathbf e_I^-$ and $\mathbf e_I^+$, and their cubic corrections $\hat A_I^-\equiv\hat a_I^\dagger\hat a_I\hat a_I$ and $\hat A_I^+\equiv\hat a_I^\dagger\hat a_I^\dagger\hat a_I$.

## Order Counting in $1/S$

Grouping the terms by the number $n$ of boson operators gives $\hat H=\sum_n\hat H_n$. We count the Zeeman coupling $\mathbf h_I$ as order $S$, so that the classical configuration does not depend on $S$; the physical spin is inserted only at the end. With this counting

$$
\hat H_n\propto S^{\,2-n/2}:
\qquad
\hat H_0\sim S^2,\quad \hat H_2\sim S,\quad \hat H_3\sim S^{1/2},\quad \hat H_4\sim S^0 .
$$

$\hat H_1$ vanishes at a stationary configuration (Stationarity of the Reference Configuration in research note *LSWT classical order*). The ground-state energy through order $S^0$ needs $\hat H_4$ at first order and $\hat H_3$ at second order, since $(S^{1/2})^2/S=S^0$; the magnon energies through order $S^0$, that is relative order $1/S$, need the same two pieces. Eq. (1) keeps exactly the leading power of $S$ in $\hat H_0$ through $\hat H_4$. The omitted $O(S^{-3/2})$ transverse terms first contribute to $\hat H_3$ at order $S^{-1/2}$ and to the energy at order $S^{-1}$.

## Cubic and Quartic Boson Terms

For a link $\ell=(I,J)$ with exchange matrix $\mathsf J_\ell$, the circular components $\widetilde J_\ell^{pq}=(\mathbf e_I^p)^{\mathsf T}\mathsf J_\ell\,\mathbf e_J^q$ are those of Circular Components of the Exchange Matrix in research note *LSWT boson Hamiltonian*. The cubic terms come from two sources. The product of the longitudinal fluctuation $-\hat n$ on one site with the leading transverse part on the other gives

<!-- eq 2: eq-nlswt-cubic-link -->

$$
\hat H_3^{(\ell)}
=-\sum_{q=\pm}\Big[\sqrt{S_J}\,\widetilde J_\ell^{\,0q}\,\hat n_I\,\hat a_J^{\,q}
+\sqrt{S_I}\,\widetilde J_\ell^{\,q0}\,\hat a_I^{\,q}\,\hat n_J\Big]. \tag{2}
$$

The cubic corrections of Eq. (1) multiply the classical parts of all other spins and the field. With $\mathbf H_I=-\partial E_{\mathrm{cl}}/\partial\mathbf S_I$ the local field of research note *LSWT classical order*, their sum at site $I$ is

$$
\frac{1}{4\sqrt{S_I}}\,\mathbf H_I\cdot\left(\mathbf e_I^-\hat A_I^-+\mathbf e_I^+\hat A_I^+\right)=0,
$$

because a stationary configuration has $\mathbf H_I\parallel\mathbf e_I^0$ and $\mathbf e_I^0\cdot\mathbf e_I^\pm=0$. The Zeeman term is linear in the spins, so it contributes to $\hat H_3$ and $\hat H_4$ only through this vanishing combination. $\hat H_3$ is therefore the sum of Eq. (2) over links. It contains only the mixed components $\widetilde J^{0\pm}$ and $\widetilde J^{\pm0}$; these vanish for a collinear state of a Hamiltonian invariant under rotations about the ordering axis, such as the Néel state of the Heisenberg antiferromagnet, so $\hat H_3=0$ there.

The quartic terms contain the longitudinal–longitudinal product and the cubic corrections multiplied by the leading transverse part of the other spin:

<!-- eq 3: eq-nlswt-quartic-link -->

$$
\hat H_4^{(\ell)}
=\widetilde J_\ell^{\,00}\,\hat n_I\hat n_J
-\frac14\sum_{p,q=\pm}\widetilde J_\ell^{\,pq}\left[\sqrt{\frac{S_J}{S_I}}\,\hat A_I^{\,p}\hat a_J^{\,q}
+\sqrt{\frac{S_I}{S_J}}\,\hat a_I^{\,p}\hat A_J^{\,q}\right]. \tag{3}
$$

The product of a cubic correction with $-\hat n$ on the other site has five operators and belongs to $\hat H_5$. Eqs. (2) and (3) hold for nonsymmetric exchange matrices, unequal spin lengths and links within one sublattice.

## Vertices in the Magnon Basis

The Bogoliubov transformation $\hat\Psi_{\mathbf k}=\mathsf T_{\mathbf k}\hat\Phi_{\mathbf k}$ of Paraunitary Diagonalization in research note *LSWT paraunitary diagonalization* expresses every $\hat a$ through the magnon operators $\hat b_{\mathbf kn}$ and $\hat b_{-\mathbf kn}^\dagger$. The real-space terms are normal ordered in $\hat a$, not in $\hat b$. Rewriting them in normal order with respect to $\hat b$ separates each into the pieces that enter at order $S^0$. We write $N_{\mathrm{uc}}$ for the number of magnetic unit cells and momenta, and a mode label $1=(\mathbf q_1,n_1)$ with energy $\varepsilon_1=\varepsilon_{n_1\mathbf q_1}$.

The cubic term becomes

<!-- eq 4: eq-nlswt-cubic-vertices -->

$$
\hat H_3
=\frac{1}{\sqrt{N_{\mathrm{uc}}}}\sum_{\mathbf q_1+\mathbf q_2+\mathbf q_3=0}s_{123}\,\hat b_1^\dagger\hat b_2^\dagger\hat b_3^\dagger
+\frac{1}{\sqrt{N_{\mathrm{uc}}}}\sum_{\mathbf q_1+\mathbf q_2=\mathbf k}d_{12;\mathbf kn}\,\hat b_1^\dagger\hat b_2^\dagger\hat b_{\mathbf kn}
+\text{h.c.}
+\hat H_1', \tag{4}
$$

where the source vertex $s_{123}$ is symmetric under all permutations of its three mode labels, the decay vertex $d_{12;\mathbf kn}$ is symmetric under $1\leftrightarrow2$, and the sums run over all band indices. $\hat H_1'$ collects the terms in which two operators of Eq. (2) are contracted in the LSWT vacuum. Translation invariance leaves only uniform terms,

$$
\hat H_1'=\sum_i\sum_\mu\left(\eta_\mu\,\hat a_{i\mu}^\dagger+\eta_\mu^*\,\hat a_{i\mu}\right)
=\frac12\sum_i\left(\boldsymbol\zeta^\dagger\hat\psi_i+\hat\psi_i^\dagger\boldsymbol\zeta\right),
\qquad
\hat\psi_i=\begin{pmatrix}\hat{\mathbf a}_i\\ \hat{\mathbf a}_i^{\dagger\mathsf T}\end{pmatrix},
\quad
\boldsymbol\zeta=\begin{pmatrix}\boldsymbol\eta\\ \boldsymbol\eta^*\end{pmatrix},
$$

with $\eta_\mu\sim S^{1/2}$. The quartic term becomes a constant $\langle\hat H_4\rangle$, a quadratic part, and a normal-ordered quartic part. The quadratic part is the Hartree–Fock decoupling of Eq. (3) with the vacuum contractions $\langle\hat a^\dagger\hat a\rangle$, $\langle\hat a\hat a\rangle$ and $\langle\hat a^\dagger\hat a^\dagger\rangle$; we write $\frac12\sum_{\mathbf k}\hat\Psi_{\mathbf k}^\dagger\,\delta\mathsf H^{\mathrm{HF}}_{\mathbf k}\hat\Psi_{\mathbf k}$ for it. The normal-ordered quartic part does not contribute at order $S^0$.

## The Tadpole and the $1/S$ Shift of the Classical Directions

The linear term $\hat H_1'$ is removed by a uniform condensate. Shifting $\hat a_{i\mu}\to\alpha_\mu+\hat a_{i\mu}$ and writing $\psi=(\boldsymbol\alpha,\boldsymbol\alpha^*)$, the energy per magnetic unit cell gains $\frac12\psi^\dagger\mathsf H_{\mathbf 0}\psi+\frac12(\boldsymbol\zeta^\dagger\psi+\psi^\dagger\boldsymbol\zeta)$, which is stationary at

<!-- eq 5: eq-nlswt-tadpole -->

$$
\psi=-\mathsf H_{\mathbf 0}^{-1}\boldsymbol\zeta,
\qquad
E_{\mathrm{tad}}=-\frac12\,\boldsymbol\zeta^\dagger\mathsf H_{\mathbf 0}^{-1}\boldsymbol\zeta . \tag{5}
$$

Since $\boldsymbol\zeta\sim S^{1/2}$ and $\mathsf H_{\mathbf 0}\sim S$, the condensate is $\alpha_\mu\sim S^{-1/2}$ and $E_{\mathrm{tad}}\sim S^0$. A classical Holstein–Primakoff amplitude $\alpha_\mu$ rotates the spin by $\delta\mathbf n_I=(\mathbf e_I^-\alpha_\mu+\mathbf e_I^+\alpha_\mu^*)/\sqrt{S_I}$, which is of order $1/S$. Eq. (5) is therefore the $1/S$ correction of the classical spin directions.

The linear coefficient has a direct meaning. Let $E_{\mathrm{zp}}(\boldsymbol\alpha)$ be the LSWT zero-point energy per magnetic unit cell of the configuration rotated uniformly by the classical amplitudes $\boldsymbol\alpha$. Then

<!-- eq 6: eq-nlswt-tadpole-gradient -->

$$
\eta_\mu=\frac{\partial E_{\mathrm{zp}}}{\partial\alpha_\mu^*}\bigg|_{\boldsymbol\alpha=0}, \tag{6}
$$

so the zero-point energy exerts a force on the classical directions, and $\mathsf H_{\mathbf 0}$ is the classical restoring matrix of a uniform deformation (Local Stability and the BdG Matrix in research note *LSWT classical order*). Eq. (5) is then the relaxation of the configuration in the potential $E_{\mathrm{cl}}+E_{\mathrm{zp}}$ to leading order. The same angle shift, written with the classical Hessian and the gradient of the zero-point energy, gives the rotation of the ordered moment in Magnon Observables in research note *LSWT magnon thermodynamics*. Eq. (6) is suggested by the following: shifting the bosons by $\boldsymbol\alpha$ changes the quadratic part of $\hat H_2+\hat H_3$ at first order in $\boldsymbol\alpha$ by an operator whose vacuum expectation is $\boldsymbol\eta^\dagger\boldsymbol\alpha+\boldsymbol\alpha^\dagger\boldsymbol\eta$. The equivalence of this shift with a rotation of the classical directions, to the order kept, is checked numerically rather than derived here; the check is listed under Checks.

## Ground-State Energy Through Order $S^0$

The ground-state energy per magnetic unit cell is

<!-- eq 7: eq-nlswt-energy -->

$$
E=E_{\mathrm{cl}}+E_{\mathrm{zp}}+\frac{\langle\hat H_4\rangle}{N_{\mathrm{uc}}}+E_3+E_{\mathrm{tad}}+O(S^{-1}),
\qquad
E_3=-\frac{6}{N_{\mathrm{uc}}^2}\sum_{\mathbf q_1,\mathbf q_2}\sum_{n_1n_2n_3}\frac{|s_{123}|^2}{\varepsilon_1+\varepsilon_2+\varepsilon_3}, \tag{7}
$$

with $\mathbf q_3=-\mathbf q_1-\mathbf q_2$. $E_{\mathrm{cl}}\sim S^2$ and $E_{\mathrm{zp}}\sim S$ are the classical and LSWT terms; the other three are of order $S^0$. $E_3$ is second-order perturbation theory in the source vertex: $\hat H_3|0\rangle$ contains three-magnon states, and the factor $6$ counts the pairings of the two sets of three operators for a symmetric $s_{123}$. The decay vertex annihilates the vacuum and does not contribute. $\langle\hat H_3\rangle=0$ because $\hat H_3$ has an odd number of operators.

## Magnon Energies Through Relative Order $1/S$

The magnon energy of band $n$ at momentum $\mathbf k$ through order $S^0$ is

<!-- eq 8: eq-nlswt-magnon-energy -->

$$
\widetilde\varepsilon_{n\mathbf k}
=\varepsilon_{n\mathbf k}
+\Big[\mathsf T_{\mathbf k}^\dagger\big(\delta\mathsf H^{\mathrm{HF}}_{\mathbf k}+\delta\mathsf H^{\mathrm{tad}}_{\mathbf k}\big)\mathsf T_{\mathbf k}\Big]_{nn}
+\operatorname{Re}\Pi^{(3)}_{n}(\mathbf k,\varepsilon_{n\mathbf k}), \tag{8}
$$

where $\delta\mathsf H^{\mathrm{tad}}_{\mathbf k}$ is the Nambu matrix of the quadratic part of Eq. (2) with one operator replaced by the condensate of Eq. (5). The static terms are first-order perturbation theory, because $[\mathsf T_{\mathbf k}^\dagger\mathsf M\mathsf T_{\mathbf k}]_{nn}$ is the first-order change of $\varepsilon_{n\mathbf k}$ for a Nambu perturbation $\frac12\hat\Psi^\dagger\mathsf M\hat\Psi$. The cubic self-energy is second order in $\hat H_3$,

<!-- eq 9: eq-nlswt-cubic-self-energy -->

$$
\Pi^{(3)}_{n}(\mathbf k,\omega)
=\frac{2}{N_{\mathrm{uc}}}\sum_{\mathbf q}\sum_{n_1n_2}\frac{|d_{12;\mathbf kn}|^2}{\omega-\varepsilon_1-\varepsilon_2+\mathrm i0^+}
-\frac{18}{N_{\mathrm{uc}}}\sum_{\mathbf q}\sum_{n_1n_2}\frac{|s_{(\mathbf kn)12}|^2}{\omega+\varepsilon_1+\varepsilon_2}, \tag{9}
$$

with $\mathbf q_1=\mathbf q$ and $\mathbf q_2=\mathbf k-\mathbf q$ in the decay term and $\mathbf q_2=-\mathbf k-\mathbf q$ in the source term. The decay term is the two-magnon intermediate state of $\hat H_3|\mathbf kn\rangle$: the matrix element is $2d_{12;\mathbf kn}/\sqrt{N_{\mathrm{uc}}}$ because the two created magnons can be paired in two ways, and the sum over ordered pairs counts each state twice, which leaves the factor $2$. The source term is the four-magnon intermediate state in which one of the three created magnons carries the quantum numbers of the external one; after the vacuum energy is subtracted, the factor $18=3\times3\times2$ counts the choice of that magnon in each of the two vertices and the pairing of the remaining two. Where $\varepsilon_{n\mathbf k}$ lies inside the two-magnon continuum, $\Gamma_{n\mathbf k}=-\operatorname{Im}\Pi^{(3)}_n(\mathbf k,\varepsilon_{n\mathbf k})$ is the half width of the magnon at this order; the decay kinematics and singularities are reviewed by Zhitomirsky and Chernyshev [@zhitomirskyColloquium2013].

Eq. (8) evaluates the self-energy at the LSWT energy. This is the strict expansion to relative order $1/S$; solving the pole equation self-consistently mixes in higher orders. The self-consistent Hartree–Fock resummation of the next section is a scheme of that kind for the static part only, and it is not a substitute for Eq. (8).

## Self-Consistent Hartree–Fock Resummation

The static Hartree–Fock term of Eq. (8) uses contractions taken in the LSWT vacuum. Near a field where an LSWT gap closes, as at the edges of a magnetization plateau, the boson numbers of that vacuum change quickly, and a resummation that recomputes the contractions in the corrected vacuum moves the point where the gap closes. In the self-consistent one-loop scheme we define

$$
\mathsf H^{\mathrm{SC}}_{\mathbf k}=\mathsf H_{\mathbf k}+\delta\mathsf H^{\mathrm{HF}}_{\mathbf k}\big[\langle\hat a^\dagger\hat a\rangle_{\mathrm{SC}},\langle\hat a\hat a\rangle_{\mathrm{SC}}\big],
$$

where $\delta\mathsf H^{\mathrm{HF}}_{\mathbf k}$ is the Hartree–Fock matrix of Eq. (8) with the contractions evaluated in the Bogoliubov vacuum of $\mathsf H^{\mathrm{SC}}_{\mathbf k}$ itself, and the two are iterated to a fixed point. A Bogoliubov vacuum is a Gaussian state, and the fixed point is a stationary point of the Gaussian energy $\langle\hat H_0+\hat H_2+\hat H_4\rangle$ over Bogoliubov vacua, since the derivative of the quartic expectation value with respect to the contractions is the Hartree–Fock matrix. The ground-state energy of the scheme is this Gaussian energy at the fixed point, and the magnon energies are the Bogoliubov energies of $\mathsf H^{\mathrm{SC}}_{\mathbf k}$. The first iteration reproduces the static Hartree–Fock shift of Eq. (8) when the tadpole vanishes; the fixed point contains terms of all higher orders in $1/S$ and is not controlled by the expansion.

The scheme is consistent only when the cubic term $\hat H_3$ of Eq. (2) vanishes. Otherwise the tadpole and $\operatorname{Re}\Pi^{(3)}$ shift the magnon energies at the same relative order $1/S$ as the Hartree–Fock term, and making only the Hartree–Fock part self-consistent treats terms of one order unequally. The cubic term vanishes when every circular component $\widetilde J_\ell^{0\pm}$ that mixes the longitudinal and transverse components is zero, as for collinear states whose spins lie along a rotation axis of the Hamiltonian, for example the up-up-down plateau of the triangular antiferromagnet in a field along that axis. For states with $\hat H_3\neq0$, Eq. (8) applies instead.

A mean-field treatment of $\hat H_3$ keeps its contraction with the Gaussian vacuum, which is a linear term, and discards the rest. The classical directions then become variables: together with $\hat H_1$ of the rotated configuration the contraction is a force on the condensate, and the directions are rotated until the force vanishes while $\mathsf H^{\mathrm{SC}}_{\mathbf k}$ is iterated. The resulting energy contains the tadpole energy but not the second-order cubic energy of Eq. (7), which is of the same order in $1/S$, because a Gaussian state has no three-magnon correlations. The magnon energies of this treatment lack $\Pi^{(3)}$, and for a Goldstone mode the omission is qualitative: at $\mathbf k=\mathbf 0$ the Hartree–Fock and tadpole terms cancel only against $\Pi^{(3)}$, so the mode acquires a spurious gap. Whether this happens depends on the symmetry of the self-consistent state, not on the zero modes of the classical configuration from which the iteration starts: a gap is spurious exactly when a continuous symmetry of the Hamiltonian rotates the spins of the state and $\hat H_3\neq0$. An accidental zero mode is not protected by a symmetry, and its gap is physical, although without $\Pi^{(3)}$ its size is not controlled in $1/S$. For the collinear antiferromagnet $\hat H_3=0$ and $\mathsf H^{\mathrm{SC}}_{\mathbf 0}$ is positive semidefinite; its Goldstone modes have energy zero in the scheme.

When the Hamiltonian conserves the total spin component along the field and the state is collinear along it, the Zeeman term is a constant plus $h$ times the conserved total spin component, which commutes with the quadratic Hamiltonian of $\mathsf H^{\mathrm{SC}}_{\mathbf k}$, so a change of field shifts the Bogoliubov energies without changing the vacuum; $\hat H_4$ does not depend on the field. A fixed point found at one field is then the fixed point at every field of the same state, until a Bogoliubov energy of $\mathsf H^{\mathrm{SC}}_{\mathbf k}$ reaches zero. Beyond that field $\mathsf H^{\mathrm{SC}}_{\mathbf k}$ is not positive definite, the vacuum does not exist, and the energies of the scheme are not defined there.

Four checks support the scheme. For the square-lattice Néel state the Hartree–Fock matrix is proportional to $\mathsf H_{\mathbf k}$, so the vacuum does not change and the fixed point equals the first iteration. For a polarized XYZ model on a $2\times2$ torus, the differences of the ground-state energy and of the gap from exact diagonalization, multiplied by $S$, converge for $S=1,\dots,8$, so the error is of relative order $1/S$. At the fixed point the gradient of the Gaussian energy is of order $10^{-8}$, against $10^{-2}$ in the LSWT vacuum. For the up-up-down plateau of the triangular antiferromagnet, the boson numbers satisfy $n_\downarrow=2n_\uparrow$, and as $S\to\infty$ the $1/S$ shifts of the plateau edges approach those of the strict one-loop expansion. At $S=1/2$ the scheme gives the plateau edges $h_{c1}=1.2665J$ and $h_{c2}=2.0517J$, against $1.25J$ and $2.15J$ at one loop.


## Where the Expansion Is Not Defined

The formulas above are perturbation theory about the LSWT vacuum, so they inherit every condition of LSWT and add some of their own.

- **Non-stationary configurations.** If $\hat H_1\neq0$ at order $S^{3/2}$, the vacuum is not an expansion point, and the cancellation of the field terms in Eq. (2) fails.

- **Boson numbers larger than the spin.** Where $\langle\hat n_I\rangle>S_I$ in the LSWT vacuum, the ordered moment would reverse, and the expansion about the configuration is not controlled. The corrections of order $S^0$, which are expectation values in that vacuum, are then not defined as corrections. The LSWT ground-state energy per site remains a finite number, but it is not an estimate with a known error.

- **Zero modes on the momenta used.** Eqs. (7) and (9) divide by magnon energies, and the Hartree–Fock contractions need $\mathsf T_{\mathbf k}$, which does not exist at a zero mode. The momenta must avoid Goldstone points; whether the integrals converge in the thermodynamic limit is a property of the model, observed below for the triangular lattice.

- **A tadpole along a zero mode of $\mathsf H_{\mathbf 0}$.** If $\boldsymbol\zeta$ has a component along a null vector of $\mathsf H_{\mathbf 0}$, Eq. (5) has no solution and the energy decreases without bound along that direction at this order. By Eq. (6) that component is the derivative of $E_{\mathrm{zp}}$ along a classically flat direction. For a zero mode generated by a symmetry of the Hamiltonian, $E_{\mathrm{zp}}$ is invariant along the direction and the component vanishes. For an accidental classical degeneracy, it vanishes only at a stationary point of $E_{\mathrm{zp}}$ on the degenerate manifold: quantum fluctuations select the state (order by disorder), and the expansion is defined only about a configuration so selected.

- **Single-ion terms.** The coherent-state rule of Single-Ion Term in research note *LSWT boson Hamiltonian* fixes the quadratic order of a single-ion term only. Its cubic and quartic orders, which require the same-site products of Eq. (1) with the $(1-1/2S)$ renormalization, are not derived here, so the formulas of this note apply to exchange and Zeeman terms only.

- **Goldstone modes folded to the magnetic zone centre.** In a noncollinear state, Goldstone modes at the ordering wave vectors fold to the centre of the magnetic zone, as the $\pm\mathbf Q$ modes of the $120^\circ$ state. Near such a mode the static terms of Eq. (8) and $\operatorname{Re}\Pi^{(3)}$ each grow as $1/|\mathbf k-\mathbf k_0|$, while their sum vanishes as $|\mathbf k-\mathbf k_0|$ and only renormalizes the velocity. Each is a momentum sum, and its discretization error on an $N\times N$ mesh is amplified in $\widetilde\varepsilon_{n\mathbf k}$ by the ratio $\rho=\max(|\delta\varepsilon^{\mathrm{static}}|,|\operatorname{Re}\Pi^{(3)}|)/\varepsilon_{n\mathbf k}$. The cancellation is exact on the mesh only when $\mathbf k-\mathbf q$ lies on the same momentum set for every $\mathbf q$ of the mesh, that is, for $\mathbf k=\sum_a j_a\mathbf b_a/N_a$ with the mesh of Momentum Meshes. For other $\mathbf k$ with $\rho$ comparable to the mesh size, the mesh does not determine $\widetilde\varepsilon_{n\mathbf k}$, and we treat the value as undefined. For the triangular antiferromagnet at $S=1/2$ on a $24\times24$ mesh, the ratio $\widetilde\varepsilon/\varepsilon$ near the $\pm\mathbf Q$ modes was $0.4$ to $3.3$ off the grid of such $\mathbf k$, while on that grid the velocities agree within $2\%$ with the $1/S$ velocity renormalizations of Chernyshev and Zhitomirsky [@chernyshevSpin2009].

- **Bands inside the decay continuum without broadening.** When $\varepsilon_{n\mathbf k}$ lies inside the two-magnon continuum, the decay term of Eq. (9) at $\omega=\varepsilon_{n\mathbf k}$ has poles inside the integration region, and $\operatorname{Re}\Pi^{(3)}$ is the principal value of the continuum integral. A mesh sum with $0^+$ replaced by zero passes near these poles and does not converge to the principal value: for the triangular antiferromagnet at $S=1/2$ and $\mathbf k$ halfway along $\Gamma$–K, the mesh value was $1.0885$ against the principal value $1.1778$, and at another momentum the meshes $24$ and $48$ gave $0.87$ and $1.18$. The principal value is the Hilbert transform of the decay density in Magnon Spectral Function. The Goldstone mode of the $120^\circ$ state at $\mathbf k\to0$ falls in this case, because it can decay into a pair of $\pm\mathbf Q$ magnons. A mesh value at zero broadening for a band inside the continuum is therefore not a value of Eq. (8), and only bands below the continuum have a converged mesh value.

- **Degeneracies in the spectrum.** Eq. (8) is nondegenerate perturbation theory. At a crossing of bands $n$ and $m$ it must be replaced by the diagonalization of the corresponding $2\times2$ block, and at a threshold where $\varepsilon_{n\mathbf k}$ meets the edge of the two-magnon continuum, $\Pi^{(3)}$ can be singular.

## Accidental Zero Modes and the Pseudo-Goldstone Gap

When the classical energy has a continuous degeneracy that is not a symmetry of the Hamiltonian, $\mathsf H_{\mathbf 0}$ has a zero mode: the coordinate $x$ along the flat direction costs no classical energy, while its conjugate $p$ has a finite stiffness $K$, so that the uniform part of $\hat H_2$ along this pair is $\frac12Kp^2$. At a configuration selected as in the previous section, the zero-point energy adds $\frac12E_{\mathrm{zp}}''x^2$, and the mode acquires the pseudo-Goldstone gap

<!-- eq 10: eq-nlswt-pseudo-goldstone -->

$$
\Delta^2=K\,E_{\mathrm{zp}}''=\frac{C_\phi}{\chi}+O(S^0), \tag{10}
$$

where, for a flat global rotation by the angle $\phi$ generated by a spin component $\hat L=\sum_I\hat{\mathbf S}_I\cdot\hat{\mathbf c}$, $C_\phi$ is the curvature of the zero-point energy per site with respect to $\phi$, and $\chi$ is the classical uniform susceptibility of $\hat L$ per site, so that the classical energy cost of a uniform $L$ is $L^2/2N_{\mathrm{site}}\chi$. The leading term is of order $S$, so $\Delta\sim S^{1/2}$ while the other magnons are of order $S$. Eq. (10) is the leading order of the pole equation $\det[\omega\Sigma_3-\mathsf H_{\mathbf 0}-\Pi(\omega)]=0$ at $\mathbf k=0$, with $\Sigma_3$ the Nambu metric and $\Pi=\Pi_1+\Pi_2+\dots$ the Nambu self-energy ordered by loops. The one-loop part $\Pi_1\sim S^0$ enters through its static $xx$ element, which equals $E_{\mathrm{zp}}''$ by Eq. (6) applied along the flat direction. Rau, McClarty and Moessner [@rauPseudoGoldstone2018] discuss the order-by-quantum-disorder origin of such gaps.

The next order of $\Delta^2$, of order $S^0$, needs the one-loop self-energy beyond its static $xx$ element and the static two-loop element $\Pi_2^{xx}(0)\sim S^{-1}$. When that correction is not small compared with the leading term at the physical spin, the $1/S$ series does not determine the gap or the selected direction. This happens for the NBCP model at $S=1/2$, where the ratio of the next-order to the leading term is about $-20$ to $-27$ (research note in the NBCP repository and decision record D47).

## Decay Rate Without Broadening

The half width $\Gamma_{n\mathbf k}=-\operatorname{Im}\Pi^{(3)}_n(\mathbf k,\varepsilon_{n\mathbf k})$ of Eq. (9) is the golden rule for the decay of one magnon into two,

<!-- eq 11: eq-nlswt-decay-rate -->

$$
\Gamma_{n\mathbf k}
=\pi\int\!\frac{d^2q}{A_{\mathrm{BZ}}}\sum_{n_1n_2}2\,|d_{12;\mathbf kn}|^2\,
\delta\big(\varepsilon_{n\mathbf k}-\varepsilon_{n_1\mathbf q}-\varepsilon_{n_2,\mathbf k-\mathbf q}\big), \tag{11}
$$

the limit $0^+$ of Eq. (9) with the momentum sum replaced by the average over the magnetic Brillouin zone. On a finite mesh the decay term of Eq. (9) is a sum of poles, and a broadening $\eta$ turns it into a Lorentzian-weighted sum that depends on $\eta$ and on the mesh together. The package therefore evaluates Eq. (11) directly: the zone is divided into triangles of an $N_1\times N_2$ grid, the energy difference and the weight $2|d|^2$ are interpolated linearly on each triangle, and the delta function is integrated exactly for that interpolation, as in the tetrahedron method in three dimensions. The rate is then exactly zero where $\varepsilon_{n\mathbf k}$ lies below the two-magnon continuum, and it converges with the grid without a broadening parameter.

Eq. (11) is the Born approximation at relative order $1/S$. It needs $\varepsilon_{n\mathbf k}$ inside the continuum, whose lower edge is $\min_{\mathbf q,n_1,n_2}(\varepsilon_{n_1\mathbf q}+\varepsilon_{n_2,\mathbf k-\mathbf q})$. Two cautions apply.

- **The kinematic condition is necessary, not sufficient.** Momentum is conserved modulo the reciprocal lattice of the magnetic cell. If a translation combined with a spin rotation is a symmetry of the state, the momentum of the unfolded zone is also conserved, and a channel that is open in the magnetic zone can have a vanishing vertex. The canted square-lattice antiferromagnet in a field is an example: the folded upper band lies far above the continuum edge and has $\Gamma=0$.

- **Edges of the continuum.** Near a point where $\varepsilon_{n\mathbf k}$ meets the edge, the self-energy can be singular and the Born approximation fails [@zhitomirskyColloquium2013]. There the decay region can also be narrower than a grid step, and the triangle integration then returns zero; the grid must be refined to resolve it.

## Magnon Spectral Function

Off the mass shell, the cubic self-energy of Eq. (9) is a pair of Hilbert transforms of two-magnon densities,

<!-- eq 12: eq-nlswt-spectral-self-energy -->

$$
\Pi^{(3)}_n(\mathbf k,\omega)=\int dx\,\frac{\rho^{\mathrm{dec}}_{n\mathbf k}(x)}{\omega-x+\mathrm i0^+}-\int dx\,\frac{\rho^{\mathrm{src}}_{n\mathbf k}(x)}{\omega+x+\mathrm i0^+},
\qquad
A_{n\mathbf k}(\omega)=-\frac1\pi\operatorname{Im}\frac{1}{\omega-\varepsilon_{n\mathbf k}-\delta\varepsilon_{n\mathbf k}-\Pi^{(3)}_n(\mathbf k,\omega)}, \tag{12}
$$

where $\rho^{\mathrm{dec}}$ is the density of Eq. (11) without the factor $\pi$ at energy $x$, $\rho^{\mathrm{src}}$ the same construction with $18|s|^2$ and the pair at $\mathbf q$ and $-\mathbf k-\mathbf q$, and $\delta\varepsilon$ the static shift of Eq. (8). The package samples both densities on an energy grid by the triangle integration of Eq. (11) and evaluates the transforms exactly for the piecewise-linear interpolant, so no broadening enters the self-energy.

The strict expansion to relative order $1/S$ is the on-shell form: a Lorentzian at $\widetilde\varepsilon_{n\mathbf k}$ of Eq. (8) with half width $\Gamma_{n\mathbf k}$. This is the default. The Dyson form of Eq. (12) resums the self-energy and gives line shapes, the weight moved into the continuum and the pinning of a peak at a continuum edge, but it is not controlled in $1/S$. Its check is the sign of the weight below $\omega=0$: for a boson, $A_{n\mathbf k}(\omega<0)=-\sum_m|\langle m|b_{n\mathbf k}|0\rangle|^2\delta(\omega+E_m)\le0$, and the total weight is $\langle[b,b^\dagger]\rangle=1$. For the triangular $120^\circ$ state at $S=5$ the total weight is $1$ within $10^{-2}$ and the negative-frequency weight is negative. At $S=1/2$ the static shift and $\operatorname{Re}\Pi^{(3)}$ of the folded bands at the continuum edge are larger than the LSWT energy, and the Dyson form produces a pole with positive weight below $\omega=0$. The package reports this weight so that such a result can be recognized.

The self-energy is used band diagonal: the off-diagonal elements change the energies only at higher order. Within an exactly degenerate group of bands the diagonal elements depend on the basis, and Eq. (8) is replaced by degenerate perturbation theory. With $P$ the projector on the group and $\varepsilon$ its LSWT energy, the corrections are the eigenvalues of $P\big[\delta\varepsilon+\Pi^{(3)}(\varepsilon)\big]P$, where both terms are matrices in the group, and the self-energy of the Dyson form is taken in the eigenbasis of this matrix. The eigenvalues are complex when the group decays, so the matrix is not Hermitian; we write $V$ for its right eigenvectors.

The interactions therefore split a degenerate level into branches $j$ with different energies, and each branch carries its own part of the one-magnon weight. If $a^\alpha_n$ denotes the LSWT amplitude of $S^\alpha_{\mathbf q}$ for band $n$ of the group, the weight of branch $j$ is

$$
W_j^{\alpha\beta}=\Big(\sum_na^\alpha_nV_{nj}\Big)\Big(\sum_n(V^{-1})_{jn}\,a^{\beta*}_n\Big),
\qquad
\sum_jW_j^{\alpha\beta}=\sum_na^\alpha_na^{\beta*}_n .
$$

Only the sum on the right is fixed by LSWT; the weights of individual degenerate bands depend on the basis and have no meaning by themselves. For two decoupled layers with equal $JS$ and different $S$, whose LSWT bands coincide, the branches are the magnons of the separate layers, and each has the energy and weight of its own layer.

The dynamical structure factor assembled from these pieces is $\sum_nW_{n\mathbf q}A_{n\mathbf q}(\omega)+S_2(\mathbf q,\omega)$, with the LSWT one-magnon weights $W$ and the non-interacting longitudinal continuum $S_2$ of Two-Magnon Continuum in research note *LSWT spin correlations*. It is not the complete order-$S^0$ structure factor: the $1/S$ corrections of the one-magnon weights and, in noncollinear states, the interference between one- and two-magnon terms mixed by $\hat H_3$ are of the same order and are not included. The next section adds them.

## Dynamical Structure Factor Through Order $S^0$

The zero-temperature structure factor $S^{ab}(\mathbf q,\omega)=\sum_f\langle0|S^a_{\mathbf q}|f\rangle\langle f|S^{b\dagger}_{\mathbf q}|0\rangle\,\delta(\omega-E_f)$, with the per-site Fourier convention of research note *LSWT spin correlations*, has an order-$S$ part, the LSWT one-magnon weights, and an order-$S^0$ part. To obtain the order-$S^0$ part, the spin operator is expanded with the same Holstein–Primakoff truncation as the Hamiltonian and about the same condensate $\boldsymbol\alpha$ of Eq. (5):

<!-- eq 13: eq-nlswt-spin-operator -->

$$
S^a_{\mathbf q}=\langle S^a\rangle\,\delta_{\mathbf q,\mathbf G}+\sum_\mu\big(\mathsf A+\delta\mathsf A\big)_{a\mu}\,\psi_{\mu\mathbf q}+L^a_{\mathbf q}+\dots,
\qquad
L^a_{\mathbf q}=-\frac{1}{\sqrt N}\sum_i n^a_i\,a_i^\dagger a_i\,e^{-\mathrm i\mathbf q\cdot\mathbf r_i}. \tag{13}
$$

Here $\mathsf A\psi$ is the LSWT one-magnon operator, of order $S^{1/2}$, and $L^a$ is the longitudinal two-magnon operator of order $S^0$. The correction $\delta\mathsf A$ is of order $S^{-1/2}$ and has two sources. The cubic term $-a^\dagger aa/(4S)$ of $s^+$ contributes its Hartree–Fock contraction $-(2\langle a^\dagger a\rangle a+\langle aa\rangle a^\dagger)/(4S)$, which reduces the transverse amplitude. The condensate in $-n^a a^\dagger a$ contributes the linear term $-n^a(\alpha^*a+\alpha a^\dagger)$, which is the $1/S$ rotation of the ordered moment seen by the transverse fluctuation.

With $\mathsf a=\mathsf A\mathsf T_{\mathbf q}$, $\delta\mathsf a=\delta\mathsf A\mathsf T_{\mathbf q}$ and $g_\mu(z)=1/(z-\varepsilon_\mu)$ for particle columns and $-1/(z+\varepsilon_\mu)$ for hole columns, the retarded function $\chi^{ab}(z)=\langle\langle S^a_{\mathbf q};S^{b\dagger}_{\mathbf q}\rangle\rangle_z$ through order $S^0$ is

<!-- eq 14: eq-nlswt-chi-s0 -->

$$
\chi=\mathsf a\,g\,\mathsf a^\dagger+\delta\mathsf a\,g\,\mathsf a^\dagger+\mathsf a\,g\,\delta\mathsf a^\dagger+\mathsf a\,g\,\mathsf M(z)\,g\,\mathsf a^\dagger+\mathsf a\,g\,\mathsf T^\dagger\sigma_3\mathsf K(z)+\widetilde{\mathsf K}(z)\sigma_3\mathsf T\,g\,\mathsf a^\dagger+\chi_{LL}(z), \tag{14}
$$

with $\mathsf M=\mathsf T^\dagger(\delta\mathsf H+\sigma_3\Pi\sigma_3)\mathsf T$, the static and cubic self-energies of Eqs. (8) and (9) in their full Nambu form. The functions $\Pi$, $\mathsf K=\langle\langle j;L^\dagger\rangle\rangle$, $\widetilde{\mathsf K}=\langle\langle L;j^\dagger\rangle\rangle$ and $\chi_{LL}$ are the blocks of one free two-magnon bubble of the operators $(j,L)$, $j=[\psi,\hat H_3]$. The mixed terms follow from the equation of motion $\langle\langle\psi;L^\dagger\rangle\rangle=G_0\sigma_3\langle\langle j;L^\dagger\rangle\rangle$. Read as a sum over final states, Eq. (14) gives two kinds of weight.

- **One magnon.** For a band, or an exactly degenerate group $g$ of bands, at energy $\varepsilon$, the pole moves to $\varepsilon+d_j$, where $d_j$ are the eigenvalues of $\mathsf M_{gg}(\varepsilon)$ with projectors $P_j$. Its residue is $\mathsf a_gP_j\mathsf a_g^\dagger$ plus the order-$S^0$ terms $\tfrac12\mathsf a_g\{P_j,\mathsf M'_{gg}\}\mathsf a_g^\dagger$ (the quasiparticle residue), $\delta\mathsf a_gP_j\mathsf a_g^\dagger+\text{h.c.}$ (the operator corrections), $\mathsf a_gP_j\sum_{\nu\notin g}\mathsf M_{g\nu}g_\nu(\varepsilon)\mathsf a_\nu^\dagger+\text{h.c.}$ (the rotation of the eigenvector by the interband and anomalous self-energy) and $\mathsf a_gP_j(\mathsf T^\dagger\sigma_3\mathsf K)_g+\text{h.c.}$ (the interference with the two-magnon operator).
- **Two magnons.** A pair $P$ has weight $\tfrac12|c_L(P)+\mathsf a\,g(E_P)\,\mathsf T^\dagger\sigma_3X(P)|^2$, where $c_L$ is the longitudinal amplitude of the non-interacting continuum and the second term is the transverse operator acting through a virtual magnon and the cubic vertex. The cross term is the one-/two-magnon interference, and the square of the second term is the off-shell tail of the magnon in the continuum.

On a finite torus whose momenta are all gapped, these weights are exact Rayleigh–Schrödinger perturbation theory in $1/S$. In the thermodynamic limit the bubble is the Cauchy transform of matrix two-magnon densities sampled by the triangle integration of Eq. (11), and the second term above is resonant where a magnon lies inside the continuum. The package therefore separates the poles from the rest. It subtracts from the strict expression its pole parts at each $\varepsilon$, which leaves a finite remainder, and evaluates that remainder at zero broadening and positive frequency, where only two-magnon states contribute. It then adds each pole resummed, $R_j/(z-\varepsilon-d_j)$. For a magnon in the continuum, $d_j$ has the imaginary part $-\Gamma$ of Eq. (11) and $R_j$ becomes complex; its imaginary part makes the line asymmetric (a Fano profile). Everywhere else the result is the strict order-$S^0$ spectrum.

The residue of a decaying magnon needs one more choice. Inside the continuum $\mathsf M'(\varepsilon+i0)$ follows the van Hove structure of the two-magnon density, which is sharper than the line itself, so the strict residue changes by up to $20\%$ between triangle grids and does not converge. The line averages the self-energy over its width, so the package evaluates the derivative, the off-diagonal self-energy and $\mathsf K$ at $\varepsilon+i\Gamma$ for the reported weight and for the one-magnon line, and keeps $\mathsf M_{gg}(\varepsilon+i0)$ for the position and width. The two choices differ by terms of order $\Gamma\,\partial^2\Pi$, beyond the accuracy of a $1/S$ calculation. The total spectrum is still the strict expression, and the continuum is reported as the total minus the line, so the split between line and continuum within a few $\Gamma$ of a decaying magnon is a convention. The continuum in that window also depends on the grid at the level of a few percent of the line weight, and is resolved only as far as the grid resolves the van Hove structure.

The truncation sets the scope. The pair energies are the LSWT ones, so two-magnon interactions and bound states are of higher order. Only zero temperature is treated. Where the order-$S^0$ weight becomes comparable to the LSWT weight, for example at $S=1/2$ near a decay threshold, the expansion is not controlled, and a negative residue or a negative spectrum beyond the broadening signals it. The complex residue of a decaying magnon also leaves a slowly decaying dispersive tail at frequencies far from the peak, an artifact of evaluating the self-energy on shell.

## Momentum Meshes

The three-magnon sums require $\mathbf q_3=-\mathbf q_1-\mathbf q_2$ to lie on the same momentum set, and the Goldstone points must be avoided. The mesh $\mathbf q=\sum_a(n_a+\tfrac13)\mathbf b_a/N_a$, with $\mathbf b_a$ the reciprocal vectors of the magnetic cell and $n_a=0,\dots,N_a-1$, has both properties: the sum of two offsets $\tfrac13+\tfrac13$ equals $-\tfrac13$ modulo $1$, and no point has an integer coordinate, so $\Gamma$ is excluded. The mesh is not closed under $\mathbf q\to-\mathbf q$, so quantities that should agree in the thermodynamic limit can differ on a coarse mesh. On a finite torus whose allowed momenta are all gapped, the same formulas are exact Rayleigh–Schrödinger perturbation theory in $1/S$ for that cluster.

## Checks

The script `code-space/examples/verification/lswt_nonlinear_vertices_check.py` checks the derivations of this note; the package tests check the full energies.

1. **Cubic and quartic terms.** For a two-sublattice model with random nonsymmetric exchange on inter- and same-sublattice links, spins $S=1$ and $3/2$, a random field and a stationary configuration, Eqs. (2) and (3) agree with the package expansion monomial by monomial to $3\times10^{-16}$, including the cancellation of the field terms.

2. **Tadpole as a force.** For the same model, $2\operatorname{Re}\eta_\mu$ and $2\operatorname{Im}\eta_\mu$ agree with the numerical derivatives of $E_{\mathrm{zp}}$ under uniform rotations to $5\times10^{-11}$ on a $12\times12$ mesh. On a $6\times6$ mesh they differ by $2\times10^{-5}$; the two sides are different quadratures of the same Brillouin-zone integral.

3. **Square-lattice Heisenberg antiferromagnet.** $\hat H_3=0$ for the Néel state, and $\langle\hat H_4\rangle/N_{\mathrm{site}}=-0.012474\,J$ reproduces the $S^0$ term of $E/N_{\mathrm{site}}=-2JS^2-0.315895\,JS-0.012474\,J$ [@hamerThirdorder1992].

4. **Triangular-lattice Heisenberg antiferromagnet.** For the $120^\circ$ state, the $S^0$ energy per site is $-0.0080112$, $-0.0080123$ and $-0.0080125\,J$ on $12\times12$, $18\times18$ and $24\times24$ meshes. The Hartree–Fock and cubic parts separately still change by about $10^{-3}$ between the last two meshes ($0.0917$ and $-0.0998\,J$ at $24\times24$), and only their sum is converged; the tadpole vanishes by symmetry. Chernyshev and Zhitomirsky [@chernyshevSpin2009, Eqs. (39)–(42)] write the $S^0$ term as $-\tfrac32J(I_4+2I_3)/4$ with the Hartree–Fock constant $I_4=-0.254293$ and the source-vertex integral $I_3=0.13785(1)$, and quote $I_4+2I_3=0.02141$, that is, $-0.0080288\,J$. Their formulas evaluated independently in the rotating frame give $I_4=-0.2542933$, in agreement, and $I_4+2I_3=0.0213668$, so $I_3=0.137830$ and the $S^0$ energy is $-0.00801256\,J$. On the mesh $(n+\tfrac13)/N$ of the primitive zone, the momenta $\mathbf k$, $\mathbf q$ and $-\mathbf k-\mathbf q$ lie on one mesh, the sum is the $S^0$ energy of one twisted cluster, and it converges as $N^{-3}$ (change $3\times10^{-9}$ between $N=96$ and $144$), while $I_4$ and $I_3$ separately converge only as $N^{-1}$. The package value approaches the same number ($-0.0080125394\,J$ on a $36\times36$ mesh of the magnetic cell). The difference from the published coefficient therefore lies in the published value of $I_3$, which is $2\times10^{-5}$ larger, twice its stated uncertainty; because $I_4+2I_3$ is a near cancellation of two terms of size $0.27$, this difference becomes $0.2\%$ of the $S^0$ energy. The check is the script `code-space/examples/verification/lswt_triangular_s0_energy_check.py`.

5. **Large-$S$ exact diagonalization.** For a two-spin cluster with random exchange in a random field, a noncollinear configuration with nonzero cubic and tadpole terms, the $S^0$ coefficient extracted from exact energies at $S=8,\dots,24$ agrees with Eq. (7) within $10^{-6}$, and the $1/S$ corrections of both magnon energies agree with Eq. (8) within $2\times10^{-4}$ (package test `test_finite_torus_is_exact_large_s_perturbation_theory`).

6. **Decay rates.** The triangle integration reproduces $\int du\,dv\,\delta(\cos2\pi u-c)=1/(\pi\sqrt{1-c^2})$, and Eq. (11) agrees within $10\%$ with $-\operatorname{Im}\Pi^{(3)}$ at $\eta=0.1$ on a $24\times24$ mesh for the canted square-lattice antiferromagnet at $h=0.9\,h_c$, $h_c=8JS$. In that state the Goldstone branch becomes convex along the diagonal at $h=0.755929\,h_c$ (equal to $2/\sqrt7$ within $10^{-6}$, found numerically from the LSWT dispersion), consistent with the onset of spontaneous decays at $h^*\approx0.76\,h_c$ reported by Zhitomirsky and Chernyshev (Phys. Rev. Lett. 82, 4536 (1999)); the package finds $\Gamma=0$ at $h=0.7$ and $0.74\,h_c$ and $\Gamma>0$ at $0.9\,h_c$. For the triangular $120^\circ$ state, the rate vanishes for every band below the continuum edge and changes by less than $5\%$ between $48\times48$ and $96\times96$ grids (package tests in `test_magnon_decay.py`).

7. **Spectral function.** The Hilbert transform reproduces the semicircle result $2(\omega-\sqrt{\omega^2-1})$ within $2\times10^{-3}$, and the on-shell rate equals Eq. (11) within $1\%$, the interpolation error of the sampled density. For a triangular band at the continuum edge, $\operatorname{Re}\Pi^{(3)}$ is $-1.6564$, $-1.6492$ and $-1.6528$ on triangle grids $48$, $96$ and $160$, while the mesh sum of Eq. (9) gives $-1.597$, $-1.633$, $-1.639$ and $-1.661$ on meshes $12$ to $48$: the mesh sum converges slowly toward the triangle value because the integrand is singular at the edge (package tests in `test_magnon_spectral.py`).

8. **Structure factor through order $S^0$.** For the two-spin cluster of check 5, the order-$S^0$ weights of both one-magnon states agree with the $1/S$ expansion of exact diagonalization at $S=10,\dots,31$ within $3\times10^{-4}$ (the corrections themselves are $0.04$ to $0.11$). The weights of all three two-magnon states agree within $10^{-4}$, at $\mathbf q=0$ and at a reciprocal vector, where the sublattice phases differ. For the Néel state, the zone average of the order-$S^0$ one-magnon correction equals $-\delta^2-\langle(a^\dagger a)^2\rangle_c$, with $\delta=\langle a^\dagger a\rangle$, to $10^{-12}$. This is the sum rule $\sum_a\langle S^aS^a\rangle=S(S+1)$ at order $S^0$, because the Hartree–Fock terms only rescale $\mathsf H(\mathbf k)$ and $\delta$ has no $1/S$ correction. The ferromagnet has no correction. The Néel continuum integrates to the non-interacting longitudinal continuum within $3\%$. For the canted square-lattice antiferromagnet at $h=0.5\,h_c$, where nothing decays at the momentum used, the thermodynamic-limit weights and continuum agree with the mesh sums within $2\%$. For the triangular $120^\circ$ state at $S=5$, the pole energies and widths equal those of Eq. (12) on shell, and the one-magnon weights fall by $10$ to $15\%$ at $\mathbf q=(1.3,0.4)$. There the width-averaged weight of the decaying band at $\varepsilon=11.75$ ($\Gamma\approx0.078$) stays between $0.886$ and $0.908$ of the LSWT weight on grids from $48\times48$ to $96\times96$, while the strict residue at $\varepsilon+i0$ ranges from $0.79$ to $0.90$; the integrated total spectrum between $10.5$ and $13$ changes by $3\%$ over the same grids (package tests in `test_structure_factor_s0.py`).

## References

### Internal Documents

- Holstein–Primakoff Expansion, Real-Space Boson Hamiltonian and Momentum-Space BdG Hamiltonian in research note *LSWT boson Hamiltonian*: the leading spin operator, the circular exchange components, the BdG matrix $\mathsf H_{\mathbf k}$ and the single-ion rule whose quadratic order only is fixed.

- Stationarity of the Reference Configuration and Local Stability and the BdG Matrix in research note *LSWT classical order*: the local field $\mathbf H_I$, the torque condition used in the cancellation of the field terms, and $\mathsf H_{\mathbf 0}$ as the classical Hessian of a uniform deformation.

- Magnon Observables in research note *LSWT magnon thermodynamics*: the $1/S$ rotation of the ordered moment, which is the condensate of Eq. (5) written in classical angles.

- Paraunitary Diagonalization in research note *LSWT paraunitary diagonalization*: $\mathsf T_{\mathbf k}$, the magnon operators and the zero-point energy.

- Notation and Conventions in research note *LSWT conventions*: indices, system sizes and the Nambu metric $\Sigma_3$.

- `code-space/examples/verification/lswt_nonlinear_vertices_check.py`: checks 1 and 2.

- Decision records D46 (nonlinear spin-wave expansion), D47 (next order of the pseudo-Goldstone gap), D57 (decay rate without broadening), D58 (spectral function), D59 (structure factor through order $S^0$), D69 (cancellation near folded Goldstone modes), D71 (bands inside the continuum without broadening) D72 (self-consistent one-loop resummation, with its source Keselman et al., arXiv:2512.02150, whose bibliography key is not yet in the shared library), D73 (cubic vertices in mean field, after Bader et al., arXiv:2512.08768), D74 (degenerate bands), D75 (boson numbers above the spin) and D76 (branch weights of a degenerate level; symmetry criterion of the spurious gap) in research note *Toolkit decisions and references*.

### External Sources

- [@holsteinField1940]: the exact boson representation expanded in Eq. (1).

- [@hamerThirdorder1992]: the $S^0$ term $-0.012474\,J$ of the square-lattice ground-state energy per site used in check 3.

- [@chernyshevSpin2009]: cubic source and decay vertices of a noncollinear state, their second-order self-energies, and the ground-state energy coefficient $0.02141$ of Eq. (42) used in check 4.

- [@zhitomirskyColloquium2013]: kinematics of two-magnon decays, the singularities of the cubic self-energy and the field-induced decays of the square-lattice antiferromagnet used in check 6.

- [@rauPseudoGoldstone2018]: pseudo-Goldstone gaps produced by quantum order by disorder.

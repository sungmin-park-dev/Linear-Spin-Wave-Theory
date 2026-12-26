# 코멘트 · 노트 LSWT example: square-lattice antiferromagnet
<!-- rw-source: workbench/topics/worked-examples/lswt-example-square-antiferromagnet/note.md -->

> 연구 작업대 앱의 기록. 질문에 답할 때는 그 질문 아래에 `### 답 · <이름> · YYYY-MM-DD HH:MM`과 답을 적고, 끝에 `- 상태: 답함`을 덧붙인다. 다른 기록은 고치지 않는다.

## c-20261226-2321 · 하이라이트 · L54
<!-- rw: {"color":"yellow","line":54,"prefix":"rty of the harmonic theory.\n\n## ","suffix":"\n\n## Numerical Check\n\nFor $J=1$ ","quoteMultiline":true,"src":"user"} -->
> "Ground-State Energy
> 
> The zero-point correction per site is evaluated in the same example of research note *LSWT boson Hamiltonian*,
> 
> <!-- eq 5: eq-ex-afm-energy -->
> 
> $$
> \frac{E_{\mathrm{GS}}}{N}=-2JS^2-2JS\,C=-2JS\,(S+C),
> \qquad
> C=1-\Big\langle\sqrt{1-\gamma_{\mathbf k}^2}\Big\rangle=0.157947, \tag{5}
> $$
> 
> where $\langle\cdot\rangle$ is the average over the Brillouin zone. The integrand is smooth up to the cusps at the Goldstone points, so the average converges quickly with the mesh. Equation (5) is the LSWT energy of [@andersonApproximate1952] and the leading two terms of the $1/S$ series of [@zhengSpinwave1993]. At $S=1/2$ it gives $E_{\mathrm{GS}}/N=-0.657947\,J$, and at $S=1$ it gives $-2.315895\,J$.
> 
> ## Reduced Ordered Moment
> 
> In the magnon vacuum, the boson number of the single-sublattice problem is $\langle\hat n\rangle=\frac12\langle A_{\mathbf k}/\varepsilon_{\mathbf k}-1\rangle$ (Boson Number and Anomalous Average in research note *LSWT paraunitary diagonalization*). The two combinations of Néel State and BdG Blocks contribute equally, so each sublattice carries
> 
> <!-- eq 6: eq-ex-afm-moment -->
> 
> $$
> S-\langle\hat S\rangle=\langle\hat n\rangle
> =\frac12\Big\langle\frac{1}{\sqrt{1-\gamma_{\mathbf k}^2}}\Big\rangle-\frac12=0.196602. \tag{6}
> $$
> 
> The reduction does not depend on $S$, so it is a correction of relative order $1/S$ to the classical moment. At $S=1/2$ the LSWT moment is $\langle\hat S\rangle=0.303398$, about sixty percent of the classical value [@andersonApproximate1952]. The integrand of (6) diverges as $1/|\mathbf k|$ at the Goldstone points. The singularity is integrable in two dimensions, but on a uniform mesh of $n\times n$ momenta that avoids the singular points the average converges only as $1/n$. Two meshes $n$ and $2n$ then extrapolate as $2\,\langle\cdot\rangle_{2n}-\langle\cdot\rangle_n$, which is how the value in (6) is obtained. At $T>0$ the thermal part of the boson number diverges logarithmically at the Goldstone modes, as described under Zero Modes in research note *LSWT magnon thermodynamics*, so (6) is a zero-temperature result."

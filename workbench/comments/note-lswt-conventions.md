# 코멘트 · 노트 LSWT conventions
<!-- rw-source: workbench/topics/fundamental-theory-of-spin-wave-theory/lswt-conventions/note.md -->

> 연구 작업대 앱의 기록. 질문에 답할 때는 그 질문 아래에 `### 답 · <이름> · YYYY-MM-DD HH:MM`과 답을 적고, 끝에 `- 상태: 답함`을 덧붙인다. 다른 기록은 고치지 않는다.

## c-20261227-1707 · 질문 · 전체
<!-- rw: {"by":"claude-code"} -->
> "At each momentum, the band index orders the positive magnon energies,"
- 상태: 대기

**정할 것:** 띠 번호 순서가 노트와 코드에서 다릅니다. 어느 쪽을 맞출까요?

- **노트:** $\varepsilon_{1\mathbf k}\le\varepsilon_{2\mathbf k}\le\cdots$, 오름차순입니다. $\mathsf E_{\mathbf k}$와 $\mathsf T_{\mathbf k}$의 열도 이 순서를 따릅니다.
- **코드:** `LSWTResult.eigenvalues`와 `eigenvectors`의 입자 부분은 내림차순(Colpa 순서)입니다(`code-space/spintoolkit/methods/lswt/run.py`의 docstring). `LSWTResult.bands()`는 오름차순이라 노트와 같습니다.

띠 전체의 합은 순서와 무관합니다. `eigenvalues`나 `eigenvectors`의 열을 노트의 띠 번호로 바로 읽을 때 어긋납니다.

1. **둘 다 두고 노트에 한 문장을 더한다 (추천).** 코드의 배열이 내림차순이고 `bands()`가 노트의 순서라고 적습니다. 공개 API가 바뀌지 않습니다.
2. **코드를 오름차순으로 바꾼다.** 공개 배열의 순서가 바뀌므로, 이 순서에 기대는 관측량 코드와 테스트를 먼저 조사해야 합니다.
3. **그대로 둔다.**

근거: 2026-12-02 일지의 노트·코드 대조, 2026-12-27 docstring 재확인.

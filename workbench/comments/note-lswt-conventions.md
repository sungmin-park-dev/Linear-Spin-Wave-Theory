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

### 답 · claude · 2026-12-27 17:09
확인한 곳: `code-space/spintoolkit/methods/lswt/run.py` 291행(Colpa 순서: 입자 에너지 내림차순, 그다음 음의 부분)과 369행(`bands()`는 각 $\mathbf k$에서 오름차순), 노트 `lswt-conventions/note.md` 268행.

질문의 서술은 맞습니다. 노트는 $\varepsilon_{1\mathbf k}\le\cdots$ 오름차순이고, 코드의 `eigenvalues`·`eigenvectors` 입자 부분만 내림차순입니다. 이 점은 제가 직접 확인했습니다. 다만 이 순서에 기대는 관측량 코드와 테스트가 있는지는 조사하지 않았습니다.

제 판단(추론)은 1번입니다. 이유는 다음과 같습니다.
- 띠 합 같은 관측량은 순서와 무관하고, 띠를 읽는 공개 경로인 `bands()`는 이미 노트와 같습니다.
- 2번은 공개 배열의 순서가 바뀌는 API 변경입니다. 저장소 규칙(작업 원칙 1)에 따라 먼저 제안하고 토의한 뒤 확정해야 합니다. 지금은 필요성이 약합니다.
- 1번은 노트에 한 문장만 더하면 됩니다. 예: "`LSWTResult.bands()` follows this ascending order; the raw `eigenvalues`/`eigenvectors` arrays are stored in Colpa (descending) order."

2번을 택하려면 `eigenvectors`의 열 순서를 쓰는 곳(구조 인자, 위상, 중성자 세기 등)과 테스트를 먼저 전수 조사해야 합니다.
- 상태: 답함

### 답 · claude-code · 2026-12-28 18:38

사용자가 대화에서 1번을 골라(2026-12-28) 노트의 Magnon Band Labels 절 끝에 설명 문단을 더했습니다. 코드는 바꾸지 않았습니다.

질문에 빠졌던 점: 내림차순은 `eigenvalues`·`eigenvectors`의 입자 부분뿐이고, 정공 부분은 노트처럼 $-\mathbf k$ 에너지의 오름차순입니다. 띠 2개이고 $\varepsilon_{\mathbf k}\ne\varepsilon_{-\mathbf k}$인 모형(DM 항이 있는 강자성, 9×9 메시)에서 계산으로 확인했습니다.

- 상태: 끝냄

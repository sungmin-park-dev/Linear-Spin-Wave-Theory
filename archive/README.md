# 보존본

더 고치지 않는 것을 둔다. 이 안의 문서에 적힌 경로는 쓸 때의 위치 그대로다. 지금 위치는 아래 표로 찾는다.

| 폴더 | 내용 |
|---|---|
| [`2026-10-08-lswt-markdown/`](2026-10-08-lswt-markdown/README.md) | LSWT 일반 이론 Markdown, 2026-10-08 상태 (옛 `docs/lswt`). 지금 정본은 연구노트 `workbench/topics/*/lswt-*` |
| [`2026-10-08-development-beamer/`](2026-10-08-development-beamer/README.md) | 패키지 개발 설계와 결정 기록 Beamer, 2026-10-08 상태 (옛 `docs/development`). 지금 정본은 `dev-*` 연구노트 |
| [`2026-10-11-lswt-latex-notes/`](2026-10-11-lswt-latex-notes/) | Markdown 전환 직전의 LaTeX 이론 연구노트와 변환 도구 |
| [`legacy/`](legacy/) | 원본 legacy 코드(`modules/`, `scripts/`)와 과거 연구노트. 테스트 몇 개가 legacy 수치와 대조한다 |
| [`government/`](government/) | 옛 GOVERNMENT의 닫힌 이슈·인계 기록, 형식 규칙(frontmatter·이름·폴더 안내)과 서식, map 문서, User-Constitution(원칙은 연구 공통 규칙 6·7번으로 옮김), 2026-10-15에 옮긴 TASK-QUEUE·roadmap·제안 |
| [`2026-11-11-flow/`](2026-11-11-flow/README.md) | 옛 흐름 점 67개와 그 기록, 끝나지 않은 맡긴 일 8개, 2026-11-11 상태 (옛 `workbench/flow/`, `workbench/tasks/`). 사람이 판단한 것이 없는 기록이라 옮겼고, 새 일은 `workbench/problems/` 아래에서 한다 |

**나중에 더한 것 (2026-12-27).** `2026-11-11-flow/flow/su3.yaml`(「SU3 곱상태와 사슬 변조 검증」, 2026-10-25). 폴더를 옮길 때 다른 맥에만 있어 빠졌던 흐름 점이다. 브랜치 `backup/macbook-2026-11-20`의 `workbench/flow/su3.yaml`을 그대로 가져왔고, 폴더 README의 67개에는 들어 있지 않다. 파일이 가리키는 보고서와 재현 ZIP은 이 저장소에 없다.

## 옛 경로 → 새 경로 (2026-10-13)

연구 저장소 폴더 표준(research-workspace 결정 "연구 저장소 폴더", 2026-10-13)에 맞춰 옮겼다. 살아 있는 파일(코드, 테스트, README·AGENTS, 노트, 규칙, 열린 할 일)의 경로는 함께 고쳤고, 기록(일지, 코멘트, 결정, 닫힌 기록, 이 폴더 안, `data-space/`)은 그대로 두었다.

| 옛 경로 | 새 경로 |
|---|---|
| `examples/` | `code-space/examples/` |
| `model/` | `code-space/model/` |
| `docs/sources/00-primary-source/`, `01-editable-notes/`, `README.md` | `sources/` 아래 같은 이름 |
| `docs/sources/03-verification-notes/` | `docs/verification-notes/` |
| `docs/archive/<이름>/` | `archive/<이름>/` |
| `legacy/` | `archive/legacy/` |
| `workbench/notes/<노트>/` | `workbench/topics/<주제>/<노트>/` (주제는 아래 표, `note.yaml` `topics:`의 첫째) |
| `workbench/research.yaml`의 주제 정보 | `workbench/topics/<주제>/topic.yaml` (순서는 `research.yaml` `topics:`) |
| `GOVERNMENT/Court-Precedents/<날짜-이름>.md` | `workbench/decisions/<날짜-이름>.md` |
| `GOVERNMENT/Court-Precedents/map-decisions.md` | `archive/government/Court-Precedents/map-decisions.md` |
| `GOVERNMENT/Agents-Bylaws/policies/lswt-writing-style.md` | `workbench/rules/lswt-writing-style.md` |
| `GOVERNMENT/Agents-Bylaws/procedures/lswt-canonical-document-lifecycle.md` | `workbench/rules/lswt-canonical-document-lifecycle.md` |
| `GOVERNMENT/Agents-Bylaws/` (그 밖) | `archive/government/Agents-Bylaws/` |
| `GOVERNMENT/Working-Pad/issue-notes/closed/`, `handoff/closed/`, `inbox/`, `vault-staging/` | `archive/government/Working-Pad/` 아래 같은 이름 |
| `GOVERNMENT/User-Constitution/` (10/13 공통 규칙 뒤) | `archive/government/User-Constitution/`. 단일 정본 원칙은 개인 저장소 `rules/research.md` 6·7번 |

## 옛 경로 → 새 경로 (2026-10-15)

남은 `GOVERNMENT/Working-Pad/`를 옮기고 `GOVERNMENT/`를 지웠다(research-workspace 결정 "연구 저장소 폴더" 5단계). 열린 일은 작업 파일(앱 작업 탭)이 되었고, 옛 머리말은 각 작업 파일 본문 첫 줄에 남겼다.

| 옛 경로 (`GOVERNMENT/Working-Pad/` 아래) | 새 경로 |
|---|---|
| `issue-notes/open/261012-batch-review-ledger.md` | `workbench/tasks/2026-10-13-batch-review.md` |
| `issue-notes/open/260809-lswt-documentation-audit.md` | `workbench/tasks/2026-08-09-lswt-documentation-audit.md` |
| `issue-notes/open/260802-topology-thermal-hall-real-space-volume-bug.md` | `workbench/tasks/2026-08-02-thermal-hall-real-space-volume.md` |
| `issue-notes/open/260810-lswt-implementation-backlog.md` | `workbench/tasks/2026-08-10-lswt-implementation-backlog.md` |
| `handoff/open/260607-solver-seam-spike.md` | `workbench/tasks/2026-06-07-solver-seam-spike.md` |
| `TASK-QUEUE.md`의 12번(공개 배포) | `workbench/tasks/2026-10-15-release-0-2-0.md` |
| `issue-notes/open/261001-lswt-draft-physics-review-guide.md` | `docs/reviews/2026-10-01-lswt-draft-physics-review-guide.md` |
| `project-review/` | `docs/reviews/` |
| `TASK-QUEUE.md`, `roadmap.md`, `map-working-pad.md`, `handoff/map-handoff.md`, `issue-notes/map-issue-notes.md` | `archive/government/Working-Pad/` 아래 같은 이름. 작업 순서는 작업 파일의 `priority`가 대신한다 |
| `idea-proposals/` | `archive/government/Working-Pad/idea-proposals/`. 모두 구현되었고 결정은 `dev-decisions`, 설계는 `dev-design` 연구노트가 정본이다(2026-10-08 결정) |

| 주제 | 노트 |
|---|---|
| `fundamental-theory-of-spin-wave-theory` | `lswt-boson-hamiltonian`, `lswt-classical-order`, `lswt-paraunitary-diagonalization`, `lswt-spin-hamiltonian` |
| `spin-wave-observables` | `lswt-magnon-thermodynamics`, `lswt-magnon-topology`, `lswt-spin-correlations` |
| `beyond-linear-spin-waves` | `lswt-nonlinear-spin-waves` |
| `worked-examples` | `lswt-example-honeycomb-topological-ferromagnet`, `lswt-example-square-antiferromagnet`, `lswt-example-square-ferromagnet`, `lswt-example-triangular-antiferromagnet` |
| `toolkit-development` | `dev-decisions`, `dev-design`, `dev-verification` |

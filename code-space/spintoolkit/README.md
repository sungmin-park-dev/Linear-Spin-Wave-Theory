# spintoolkit 패키지의 기능별 구성

2D 스핀계 계산 도구의 공통 패키지다. 관례 별칭은 `import spintoolkit as stk`이다.
2026-09-29에 패키지 이름을 `lswt`에서 `spintoolkit`으로 바꿨다.

| 위치 | 담당 기능 |
| --- | --- |
| `system/` | 공통 모델, 교환행렬, 실공간 격자와 Brillouin zone 기하. 옛 `SpinSystem`은 0.2에서 사용 중단, 0.3에서 제거(D43) |
| `system/model.py` | 공통 모델 `SpinModel`(`Site`, `Term`)과 전달 규약 검증, `fingerprint`. 모든 값은 계수의 에너지 단위 E0 기준 무차원 |
| `system/conditions.py` | 외부 조건 `ExternalConditions`: 무차원 장 `field = μ_B B/E0`와 온도 `temperature = k_B T/E0` |
| `system/geometry.py` | 계산격자 조건 `CalculationGeometry`: 열역학 극한 또는 유한 토러스 |
| `system/conversion.py` | 공통 모델·상태와 기존 `SpinSystem` 사이의 양방향 변환(결합 변위 `d = r_source − r_target`, D13) |
| `states/` | 정합 자기구조 `SpinState`와 단일 Q 나선 `IncommensurateStructure`(회전틀 LSWT는 `methods/lswt/spiral.py`) |
| `states/spin_state.py` | 고전 스핀 배열 `SpinState`: 정수 초격자와 (사이트, 셀)별 단위 벡터, 상태 검증 |
| `methods/base.py` | `AbstractSolver`와 `SolverResult` 공통 인터페이스 |
| `methods/optimization.py` | 기존 `SpinSystem` 기반 고전 스핀상태 탐색(`SpinOptimizer`, 사용 중단(D43); 새 코드는 `classical_search`) |
| `methods/classical.py` | `SpinModel`의 항만 읽는 고전 에너지·국소장·토크, 전역 탐색 `classical_search` |
| `methods/lswt/` | 새 진입점 `solve_lswt`(D24), 보손 해밀토니안, Colpa 대각화, 에너지 평가(이전 `methods/spin_wave/`). 기존 `LSWTSolver`는 사용 중단(D30) |
| `methods/nlswt/` | 비선형 스핀파 `solve_nlswt`(D46): HP 4차 전개, O(S⁰) 바닥 에너지, 1/S 마그논 에너지; `pseudo_goldstone_gap`(D47): 유사 Goldstone gap의 다음 차수; `NLSWTResult.decay_rates`(D57): 넓힘 없는 두 마그논 붕괴율(황금률, 삼각형 적분); `NLSWTResult.spectral_function`(D58): 마그논 스펙트럼 함수(on-shell 기본, Dyson 선택); `solve_scswt`(D72, D73): 자기무모순 one-loop; `structure.py`(D59): O(S⁰) 스핀 연산자 전개와 상관함수 |
| `methods/stability.py` | 고전 상태의 국소 안정성 `local_stability`(D51): 연속 k에서 `H(k)`의 최소 고유값과 영모드 둘레 강성 ρ(해석적 2차 전개). 판정 `stable`·`unstable`·`marginal`·`not stationary`. 2차가 못 정하는 영모드는 고차 판정(D54): 접은 셀에서 우연 영모드 방향 고전 에너지, 평평한 강성 방향의 `H(k)` 고차 항. 고전 축퇴 다양체는 `marginal`. 단일 Q 나선(`IncommensurateStructure`)은 회전틀 H(k)로(D55) |
| `definitions/` | 물리상수, 수치 기본값, 스핀 기저 변환 규약 |
| `models/` | 표준 벤치마크 해밀토니안(사각·삼각격자 하이젠버그)과 해석적 기준 스핀 배열 |
| `observables/` | 보스 통계, 열역학, 위상, 상관함수. `two_magnon.py`: 상호작용 없는 종방향 두 마그논 연속체(O(S⁰), t = 0 D56, 유한 온도 D60)와 두 마그논 연속체 아래 끝 `two_magnon_threshold`(D57). `interacting_spectrum.py`: 입은 한 마그논 봉우리 + 두 마그논 연속체 S(q,ω)(D58), 완전한 O(S⁰) S(q,ω) `structure_factor_s0`와 유한 토러스 최종 상태 `structure_factor_states`(D59) |
| `visualization/` | 스핀 배열과 계산 결과 표시 |

`definitions/constants.py`에는 물리상수, `defaults.py`에는 계산 기본값과
허용오차, `spin_basis.py`에는 기존 기저 변환 행렬을 둔다. 수치와 정규화는
이번 이동에서 변경하지 않았다. 단위·출처를 포함하는 별도 데이터 파일은
후속 설계 범위다.

모델 고유 구성은 저장소의 `code-space/model/<name>/`에 둔다. 향후 ED·TN 구현은
`methods/`의 독립 하위 패키지로 추가한다. 빈 구현 폴더는 만들지 않는다.

## 공개 경로

최상위 `spintoolkit`은 모델·상태 자료형과 주 진입점(`solve_lswt`, `solve_nlswt`,
`solve_spiral_lswt`, `pseudo_goldstone_gap`, `solve_ed`, `classical_search`,
`compare_states`, `magnetization_curve`, `local_stability`)을 내보낸다. 관측량은
`spintoolkit.observables`에서 한 번에 가져온다(예: `structure_factor`,
`neutron_intensity`, `thermal_quantities`, `thermal_hall`, `two_magnon_continuum`,
`structure_factor_s0`).

```python
import spintoolkit as stk
from spintoolkit.models import triangular_heisenberg, state_120
from spintoolkit.observables import structure_factor

model = triangular_heisenberg(J=1.0, S=0.5)
result = stk.solve_lswt(model, state_120(model))
```

옛 `SpinSystem`·`LSWTSolver`·`SpinOptimizer`·`EnergyFunction`과 SI 단위 Hall
API(`Topology.compute_thermal_Hall`)는 0.2에서 DeprecationWarning을 내고 0.3에서
지운다(D43). 옛 이름은 `code-space/lswt/` 호환 패키지가 소유한다. `import lswt`는
DeprecationWarning을 내고, `lswt.<경로>`를 같은 `spintoolkit` 모듈 객체로
연결한다(`methods.spin_wave`는 `methods.lswt`). 2026-09-23 이전의 `lswt.core`,
`lswt.solvers`, `lswt.config`도 같은 곳에서 연결한다. 호환 패키지는 계산 코드를
복제하지 않으며, 모듈의 실제 `__module__`과 `__file__`은 새 위치를 가리킨다.
옛 경로로 저장한 pickle도 이 연결로 복원된다.

설계와 결정 기록(D01–D76)은 `workbench/topics/toolkit-development/` 연구노트에 있다.

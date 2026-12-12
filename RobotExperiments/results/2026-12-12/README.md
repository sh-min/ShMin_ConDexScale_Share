# 로봇 실험 결과와 접촉점

[실험 절차](../../UNIFIED.md) | [13개 구간 결과표](results.tsv) | [실행 설정과 구간별 판정](summary.json)

2026년 12월 12일 실행한 `batch-oy0c1ws0`의 결과다. 네 시연 모두 원본 가중치와 시드 17을 사용했다. 그리퍼 2개와 라운드팁 1개를 요구하고 지지할 부품의 세 번째 예측을 아래쪽 표면으로 제한했다. **13개 구간에서 물리 실행에 진입한 횟수는 0회다.** `passed`가 비어 있는 구간은 물리 성공률 계산에서 제외한다.

## 책상 조립

각 열은 시연에 기록된 다리 삽입 순서다. 구간을 독립적으로 검사했다. 아래 표의 링크는 입력에서 중단된 구간의 판정 기록 또는 예측까지 진행한 구간의 3D 파일이다.

| 시연 | 삽입 1 | 삽입 2 | 삽입 3 | 삽입 4 |
|---|---|---|---|---|
| S1-A-2 | [상판 파지 불가 (3D)](S1-A/insertion-01/GGP/contacts.html) | [메시 오차](S1-A/insertion-02/observation_rejection.json) | [메시 오차](S1-A/insertion-03/observation_rejection.json) | [상판 파지 불가 (3D)](S1-A/insertion-04/GGP/contacts.html) |
| S1-B-2 | [메시 오차](S1-B/insertion-01/observation_rejection.json) | [메시 오차](S1-B/insertion-02/observation_rejection.json) | [상판 파지 불가 (3D)](S1-B/insertion-03/GGP/contacts.html) | [상판 파지 불가 (3D)](S1-B/insertion-04/GGP/contacts.html) |
| S1-C-2 | [상판 파지 불가 (3D)](S1-C/insertion-01/GGP/contacts.html) | [상판 파지 불가 (3D)](S1-C/insertion-02/GGP/contacts.html) | [접촉 부족](S1-C/insertion-03/observation_rejection.json) | [접촉 부족](S1-C/insertion-04/observation_rejection.json) |

- 메시 오차가 발생한 4개 구간은 최근 0.25초 동안 손 접촉과 물체 표면의 거리 조건 1 mm를 만족하는 관측을 찾지 못했다. 2개 구간에서는 엄지와 다른 두 손 부위가 동시에 접촉하는 입력이 부족했다. 이 6개 구간에는 예측점이 없다.
- 나머지 6개 구간은 상판 아래쪽 지지점까지 예측했다. 검사한 모든 조합에서 목표 크기 상판에 그리퍼 두 패드를 놓을 수 있는 표면을 찾지 못했다. 3D 파일에는 각 부품의 Net2 순차 예측점이 표시된다.

## S2 경첩 상자 열기

[접촉점 3D 파일](S2/GGP/contacts.html) | [후보별 검사 기록](S2/summary.json)

48개 접촉 조합을 보정해 얻은 목표 형상 159개가 모두 여러 자세의 하중 검사를 통과했다. 이 중 초기 로봇 배정을 검사한 24개가 모두 통과했다. 이후 같은 접촉과 같은 팔 배정을 유지하며 다음 자세까지 연결했다.

| 결과 | 후보 수 | 해석 |
|---|---:|---|
| 자세 연결 중단 | 12 | 열기 후반 자세에서 간섭 검사를 통과하지 못했다. |
| 궤적 최적화 미통과 | 4 | 시작 자세에서 다음 자세로 이어지는 첫 구간에서 최적화 해가 승인되지 않았다. |
| 최적화 미시도 | 8 | 최적화 시도 상한 4개에 도달했다. 이 8개의 실행 가능 여부는 미확인이다. |

[시도 7](S2/GGP/replay-007/motion.json) / [시도 8](S2/GGP/replay-008/motion.json) / [시도 9](S2/GGP/replay-009/motion.json) / [시도 11](S2/GGP/replay-011/motion.json)에서 각 궤적의 중단 사유를 확인할 수 있다. 같은 폴더의 `unaccepted.npz`로 끝나는 파일은 최적화 도중의 값이다. 진단 로그에서는 참고 코드의 로컬 절대 경로를 저장소 이름으로 줄였다.

## 3D 파일 열기

GitHub에서 HTML 파일을 내려받아 브라우저로 연다. 드래그로 회전하고 휠로 확대한다. 파란색은 Net2 예측점이다. S2에서는 원본 크기에서 보정한 점, 목표 크기에서 보정한 점과 CAD 반대 패드도 비교할 수 있다. 화면의 자세는 시연에서 가져온 목표 자세다. 이번 실행에서는 로봇의 실제 접촉이나 운동을 기록한 영상이 생성되지 않았다.

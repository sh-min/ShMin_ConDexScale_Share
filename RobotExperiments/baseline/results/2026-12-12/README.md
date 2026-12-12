# 원본 Net1과 Net2를 사용한 로봇 실험

![세 접근의 단계별 비교](baseline_pipeline.png)

[보고서용 PDF](baseline_pipeline.pdf)

기준은 2026년 12월 12일 배치 `batch-cpf81fo8`에서 [동일 조건 실행](../../run_original.sh)에 해당하는 original 네 행이다. 기존 설명 그림에 있던 원래 크기 상자와 바닥 지지 팁 실험은 제외했다. 실험 결과 파일은 로컬 저장소의 `runs/remaining_demos/batch-cpf81fo8/` 아래에 있다.

## 논문과 GitHub의 출발점

Contact_contraction_MS_TRO_v4.pdf의 Fig. 1과 III-A~E는 양손 접촉을 줄여 원본 물체에 적용하고, 목표 크기에서 도구와 팔을 배정하는 과정을 설명한다. Fig. 2에서 PRN은 손 부위들을 기능별로 어떻게 묶을지 평가하고 CAN은 앞서 선택한 점을 고려해 각 그룹의 표면점을 제안한다. 그룹 하나가 양손의 접촉을 포함할 수 있지만 대상 링크는 하나다. 대표점 하나는 로봇의 접촉 역할 하나에 대응하며 그리퍼의 두 패드 좌표를 뜻하지 않는다. III-B에서는 외력에 대한 여유를 고려해 후보를 보정한다. III-C와 III-D에서는 목표 크기에서 힘과 로봇 자세를 다시 구하고 작업 전체에 사용할 도구와 팔을 선택한다. IV에서는 키프레임 사이의 접촉과 운동을 함께 최적화한다.

[참고 코드의 실행 범위](https://github.com/overjs94/scale-aware-contact-transfer/blob/9f42d939c031835cecb5735c0a935d27bb62f29f/docs/full-scenario-implementation.md)와 [전체 계획 코드](https://github.com/overjs94/scale-aware-contact-transfer/blob/9f42d939c031835cecb5735c0a935d27bb62f29f/src/contact_transfer/full_pipeline.py)는 주어진 기능 그룹에서 시작한다. 원본 표면 보정과 목표 물체의 힘 재계산, 도구와 팔 선택, 구간 최적화, 독립 검사와 MuJoCo 실행을 다룬다. 자체 물체와 작업 시퀀스에서 얻은 결과여서 우리 시연에 대한 성능 기준으로 직접 대입할 수 없다.

## 공통 추론

[학습 모델 추론](../../learning/predict.py)의 predict와 decode_partition을 사용한다. Dexonomy Shadow로 학습한 Stage1Net과 Stage2CondNet을 한 손과 한 부품에 각각 적용한다. Net1은 관측과 일치하는 세 그룹 분할에 점수를 준다. Net2는 부품별 2,048개 표면 샘플 중 해당 그룹의 허용 영역에서 한 점씩 순차 선택한다. 분할별로 중간 조합 최대 8개를 유지하고 마지막 점을 조합마다 최대 8개까지 확장한다. Net1 분할과 Net2 조건부 로그 확률을 더해 정렬한다. 이 순위에 로봇 실행 결과는 들어가지 않는다. 부품별 점 세 개가 그대로 로봇 세 대를 뜻하지 않는다.

## S1-A-2, S1-B-2, S1-C-2

1. [실험 진입점](../../table_assembly/run.py)과 [관측 선택](../../table_assembly/contact_selection.py)에서 다리 삽입별로 상판과 다리의 접촉을 읽는다. 0.25초 범위에서 접촉과 메시 간 거리 1 mm 기준을 적용한다. S1-C의 상판을 내리는 전체 동작은 평가 범위에 포함하지 않는다.
2. [파지 구성](../../table_assembly/grasp.py)의 _grippers는 점수순으로 중복점을 제외한다. _opposing_pad는 예측점에서 표면 안쪽으로 광선을 보내 반대쪽 표면과 만나는 점을 구한다. 폭과 법선 검사를 통과한 첫 파지를 각 부품에서 선택한다. 다른 두 예측점을 반대 패드로 쓰지 않는다.
3. [로봇 계획](../../table_assembly/robot.py)의 _track_segment는 선택된 파지를 고정하고 손목 방향과 두 팔의 역기구학, 충돌, 궤적 추종을 검사한다. 초기 자세에서 막혀도 다음 순위의 파지 조합을 전부 다시 탐색하지 않는다.
4. [물리 검증](../../table_assembly/physics.py)은 계획이 있는 구간만 두 손목과 수동 부품으로 독립 실행한다. 양쪽 파지 유지 비율 90% 이상과 마지막 연속 안착 조건 등을 검사한다. 팔 전체 토크 제어와 네 다리 연속 조립은 범위 밖이다.

| robot_plan.json 중단 원인 | A | B | C | 합계 |
|---|---:|---:|---:|---:|
| 다리 접촉과 메시 오차 | 2 | 2 | 0 | 4 |
| 엄지와 다른 두 손가락의 동시 접촉 부족 | 0 | 0 | 2 | 2 |
| 초기 로봇 자세 구성 실패 | 2 | 2 | 2 | 6 |

따라서 12개 중 물리 실행에 진입한 구간은 0개다. 실행 후 안착 성공률은 측정되지 않았다.

## S2 열기 시작부터 최종 유지까지

1. [후보 구성](../../../s2_contact_transfer/condex_proposals.py)은 오른손과 몸통, 왼손과 뚜껑을 독립 처리한다. 같은 부품의 동일한 세 점 후보 안에서 두 점을 골라 두 패드에 대응시킨다. 나머지 한 점은 미배정이다. 총 그리퍼 두 개이며 바닥 팁은 없다. CAD는 패드가 놓이는 면과 폭을 검사한다.
2. [실행 조건](../../../s2_contact_transfer/run.py)은 원본 모델 사용 시 위치 보정 반경을 0으로 설정한다. [표면 전이](../../../s2_contact_transfer/transfer.py)는 원래 크기 검사에 실패하면 출발 후보의 표면 인덱스를 그대로 사용한다. 시작 자세 54개 전부 원본에서 no_admissible_grasp_patch였다. 1.25배는 시연 메시의 균일 확대이며 참고 프로젝트의 별도 URDF로 교체한 결과가 아니다.
3. [하중 검사](../../../s2_contact_transfer/refine.py)는 몸통 1 kg, 뚜껑 0.1 kg에서 힘과 모멘트 및 경첩축 토크를 함께 검사한다. [로봇 검사](../../../s2_contact_transfer/robot.py)는 통과 후보에 팔 자세와 관절 토크 제약을 추가한다. 무게중심은 중력 계산에 사용한다.
4. [시퀀스 검사](../../../s2_contact_transfer/sequence.py)는 같은 팔과 접촉을 유지하며 5개 자세를 이어야 한다. 연결이 가능해야 [궤적 최적화](../../../s2_contact_transfer/motion.py)의 solve_cito와 [물리 실행](../../../s2_contact_transfer/replay.py)으로 진행한다.

open_start.json에서 목표 크기 54개 중 42개가 정적 하중과 로봇 검사를 통과했다. 팔 배치까지 구분한 63건과 분모가 다르다. opening.json에서 약 30.5°의 54개 모두 하중 해를 찾지 못했다(PrimalInfeasible). 이 각도에서는 역기구학과 충돌 검사에 도달하지 않았다. 고정한 후보와 하중 조건에서 얻은 결과이며 모든 가능한 파지가 불가능함을 의미하지 않는다.

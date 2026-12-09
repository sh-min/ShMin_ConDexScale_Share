# S2 로봇 베이스라인 | 그리퍼 두 개와 밑면 지지 팁으로 상자 열기

`demo_share_261127/4_S2`에서 사람이 상자를 여는 시연 하나를 Panda 로봇팔 세 대에 옮겼다. 한 그리퍼가 몸통을 잡고, 다른 그리퍼가 뚜껑을 연다. 세 번째 팔은 구형 팁으로 몸통 밑을 받친다. 이 베이스라인에서 비교하는 것은 **두 그리퍼가 같은 곳을 잡았을 때 밑면 지지가 몸통의 움직임을 얼마나 줄이는가**이다.

[MuJoCo 비교 영상 보기](results/S2_learned_grippers_underside_tip.mp4) · [실험 수치와 체크포인트 정보](results/summary.json)

영상 왼쪽은 세 팔의 목표 자세, 가운데는 두 그리퍼만 접촉한 결과, 오른쪽은 밑면 팁까지 접촉한 결과다. 가운데와 오른쪽에서 뚜껑이 열리는 동안 **몸통이 얼마나 기울고 밀리는지** 비교하면 된다.

## 접촉점은 어떻게 정했나

![S2 시연에서 두 그리퍼의 접촉점을 예측하고 밑면 지지를 계산해 MuJoCo로 검증하는 과정](figures/s2_underside_tip_flow.png)

| 역할 | 무엇을 입력으로 쓰나 | 로봇에서 쓰는 접촉점 |
|---|---|---|
| 몸통 그리퍼 (arm0) | 오른손과 몸통 사이의 접촉 기록, 몸통 표면점 2,048개 | Net2가 예측한 표면점 105번에 한 패드를 놓고, 메시 반대편에서 다른 패드의 위치를 구했다. 두 패드 간격은 32 mm다. |
| 뚜껑 그리퍼 (arm2) | 왼손과 뚜껑 사이의 접촉 기록, 뚜껑 표면점 2,048개 | 같은 방식으로 표면점 1315번을 선택했다. 두 패드 간격은 24 mm다. |
| 밑면 구형 팁 (arm1) | 몸통과 뚜껑을 합친 무게중심, 몸통 그리퍼의 중심, 몸통 밑면 CAD | 수평면에서 무게중심을 기준으로 몸통 파지 중심의 반대편을 찾는다. 그 위치에서 반지름 25 mm인 팁이 가장자리를 벗어나지 않도록 밑면 안으로 옮긴다. |

Net1은 시연에서 접촉한 손가락을 세 그룹으로 묶는 방법을 제안한다. Net2는 각 그룹이 대신 접촉할 물체 표면점을 예측한다. 두 모델 모두 Dexonomy Shadow로 학습한 가중치를 그대로 사용했다. 그리퍼에는 예측 후보 중 패드 두 개를 마주 놓을 수 있고 로봇팔이 도달 가능한 위치를 채택했다. 이 시연에서 샘플링된 몸통 밑면의 349개 점 중 Net2의 선택 범위 안에 든 점은 0개였다. 그래서 **다섯 접촉 위치 중 두 곳은 학습된 그리퍼 기준점, 두 곳은 메시에서 찾은 반대편 패드, 한 곳은 무게중심으로 계산한 밑면 지지점**이다. [실제로 선택된 그리퍼 후보](results/robot_transfer.json) · [몸통 밑면 검사](results/body_underside_mask.json)

## 무엇을 성공으로 보는가

몸통과 뚜껑의 질량은 각각 1.0 kg과 0.1 kg이다. 두 조건에서 세 번째 팔의 시작 자세, 목표, 질량, 제어기는 같다. OFF에서는 팁과 물체 사이의 충돌만 끈다. ON에서는 팁이 밑면을 누르고 접촉력이 발생한다. 몸통은 자유롭게 움직이고 뚜껑의 경첩은 수동이다.

| 같은 시연에서 바꾼 조건 | 최종 뚜껑 각도 | 몸통 최대 이동 | 몸통 최대 회전 | 판정 |
|---|---:|---:|---:|---|
| 밑면 지지 OFF | 85.95° | 66.48 mm | 34.44° | 실패 |
| 밑면 지지 ON | 85.28° | 1.36 mm | 0.35° | 성공 |

성공하려면 마지막 0.20초 내내 뚜껑이 80° 이상 열리고 목표 각도 85.94°와의 오차가 5° 이하여야 한다. 전체 구간에서 몸통 이동은 10 mm 미만, 회전은 5° 미만이어야 한다. 두 그리퍼 각각은 열고 유지하는 구간의 90% 이상에서 양쪽 패드 접촉을 유지해야 한다.

두 조건 모두 뚜껑을 열었고 양쪽 패드 접촉도 유지했다. OFF에서 실패한 이유는 몸통이 허용 범위를 넘어 움직였기 때문이다. ON에서 팁은 열림 구간 내내 접촉했고 평균 법선력은 5.19 N이었다. 별도 대조에서는 팁이 받친 상태로 뚜껑 그리퍼의 접촉을 끄자 뚜껑이 닫힌 채 유지됐다. 이 수치는 **S2 시연 한 건의 접촉 동역학**에 해당한다. 팔 관절 궤적은 54개 시점에서 역기구학과 간섭을 따로 검사했다. 실물 구동과 전체 팔 관절 토크는 평가 범위 밖이다. [MuJoCo 원본 결과](results/opening_point_support_physics.json) · [두 그리퍼 기준 결과](results/opening_physics.json)

## 어떻게 다시 실행하는가

아래 명령은 저장소 루트 기준이다. 원래 실행 환경은 Python 3.11과 MuJoCo 2.3.7이다. 각 출력 경로에는 새 폴더 이름을 지정한다. 저장된 로봇 계획으로 ON/OFF를 다시 비교하려면 다음 두 줄을 실행한다.

```bash
python -m pip install -r RobotExperiments/baseline/replay/requirements.txt
python RobotExperiments/baseline/replay/run.py --output-dir runs/s2_replay
```

접촉점을 새로 예측해서 계획까지 다시 만들려면 다음 순서로 실행한다. 마지막 줄은 방금 만든 로봇 계획을 입력으로 사용한다.

```bash
base=RobotExperiments/baseline
python -m pip install -r "$base/learning/requirements.txt" -r "$base/planning/requirements.txt" -r "$base/replay/requirements.txt"
python "$base/learning/predict.py" --output runs/s2_network/predictions.json
python "$base/planning/run.py" --predictions runs/s2_network/predictions.json --output-dir runs/s2_plan
python "$base/replay/run.py" --plan-dir runs/s2_plan --output-dir runs/s2_new_replay
```

[학습 모델과 추론 입력](learning/) · [그리퍼와 밑면 팁 배치 코드](planning/) · [저장된 로봇 계획](inputs/) · [접촉 동역학 코드](replay/)

## 참고 구현과 이 베이스라인의 관계

세 Panda 팔의 역할, 설치 위치, 구형 팁 모델과 접촉 직후의 0.2 mm 누름 설정은 `scale-aware-contact-transfer`의 `free_box_lid` 시나리오를 참고했다. 여기에 S2 시연의 손가락 접촉, ConDexScale의 Net1과 Net2 예측, S2 몸통 밑면의 지지점 계산을 연결했다. 참고 프로젝트의 Robustness ON/OFF는 **접촉 후보를 보정하는 단계**를 비교한다. 위 표의 ON/OFF는 **이미 결정된 밑면 팁에서 실제 접촉력을 허용하는지**를 비교한다. [참고한 시나리오 설정](https://github.com/overjs94/scale-aware-contact-transfer/blob/9f42d939c031835cecb5735c0a935d27bb62f29f/src/contact_transfer/scenarios/free_articulated/free_box_lid.json)

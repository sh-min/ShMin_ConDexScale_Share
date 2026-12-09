# S2 접촉 예측에서 로봇 배치까지

이 단계는 S2 본체와 뚜껑에 대해 저장된 접촉 후보를 받아, 두 그리퍼와 밑면 구형 팁이 함께 배치될 수 있는 여는 동작을 계산합니다. 같은 시연의 CAD, 좌표 정합, 경첩 기록, 로봇 충돌 메시를 포함했습니다.

## 실행

저장소 루트에서 Python 3.11 환경으로 실행합니다. 결과는 새 디렉터리 또는 비어 있는 디렉터리에 저장합니다.

```bash
python -m pip install -r RobotExperiments/baseline/planning/requirements.txt
python RobotExperiments/baseline/planning/run.py --output-dir /tmp/s2-underside-plan
```

기본 입력은 보관된 [Net1과 Net2 출력](data/predictions.json)입니다. 같은 S2 시연에서 다시 추론한 결과로 바꾸려면 `--predictions /path/to/predictions.json`을 추가합니다. 출력 루트의 `reach_two_grippers.json`은 두 그리퍼의 접촉점과 역기구학 해를, `opening_plan.json`은 여는 궤적을, `point_support_plan.json`은 밑면 구형 팁의 배치와 간섭 검사를 담습니다. 후보 탈락 사유는 하위 `mesh_opposing_pad/robot_transfer.json`에 남습니다.

## 어떤 점을 고르는가

1. Net2가 예측한 표면점 하나를 그리퍼의 한쪽 패드에 배정합니다. 해당 점에서 표면 안쪽으로 광선을 쏘아 같은 부품을 빠져나가는 첫 면을 반대편 패드로 삼습니다. 예측 순위, 최대 턱 폭 85 mm, 법선 오차 15°, 역기구학, 충돌, 궤적 속도 조건을 차례로 확인합니다. 기록된 기준 실행은 본체 점 105번과 뚜껑 점 1315번을 채택했습니다. [후보 처리 코드](scripts/s2_learned_robot.py)
2. 원래 실행과 같은 순서로, 먼저 별도의 학습 접촉점에 구형 팁을 둘 수 있는 조합에서 두 그리퍼 자세를 선택합니다. 그 다음 그 두 자세를 고정하고, 구형 팁만 실제 본체 밑면으로 옮깁니다. 본체와 뚜껑의 합성 무게중심을 수평면에 투영한 다음, 이 점을 중심으로 본체 그리퍼의 접촉 중점을 반사합니다. 목표가 밑면 경계에 너무 가까워지면 팁 반지름만큼 여유를 둔 위치까지 이동 거리를 줄입니다. [밑면 계산 코드](scripts/s2_point_support.py)
3. 시연에 기록된 경첩 각도로 뚜껑의 이동 목표를 만들고, 54개 시각에서 팔이 닿는지와 로봇 및 물체 사이에 간섭이 있는지 검사합니다. 이 결과가 다음 단계의 MuJoCo 접촉 실험 입력입니다. [궤적 생성 코드](scripts/s2_opening_plan.py)

## 입력 출처

- `data/reach.json`은 동일 시연의 시작 시점에서 저장한 접촉 관측, VR 좌표 정합과 팔 배치를 담습니다. `data/opening_frames.json`은 `demo_share_261127/4_S2`의 `open_start`부터 `open_done`까지 중복된 물리 시각을 합친 경첩과 부품 자세 기록입니다. `data/meshes`는 두 부품의 원래 축척을 적용하기 전 로컬 CAD 표면입니다.
- 셀의 팔 배치와 구형 도구는 `scale-aware-contact-transfer`의 `free_box_lid` 설정을 사용합니다. 배포본에 로봇 설명과 출처별 라이선스를 함께 넣었습니다. [셀 설정](https://github.com/overjs94/scale-aware-contact-transfer/blob/9f42d939c031835cecb5735c0a935d27bb62f29f/src/contact_transfer/scenarios/free_articulated/free_box_lid.json) [라이선스와 로봇 파일](assets/)
- Panda 충돌 메시는 Isaac Sim URDF importer가 배포한 `franka_description` 0.7.1의 link0–7입니다. Robotiq 충돌 메시와 관절 및 패드 형상은 MuJoCo Menagerie의 2F-85 모델에서 가져왔습니다. [Panda 패키지](assets/panda_collision/package.xml) [Robotiq 모델](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/robotiq_2f85)

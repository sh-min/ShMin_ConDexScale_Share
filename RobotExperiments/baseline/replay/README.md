# S2 접촉 물리 재생

저장된 S2 파지와 열기 궤적을 MuJoCo에서 재생한다. 먼저 본체와 뚜껑을 잡은 두 그리퍼의 기준 결과를 계산한다. 이어서 세 번째 팔의 구형 팁을 같은 위치에 둔 채 물체와의 충돌만 끄고 켠다. 뚜껑 그리퍼 패드의 뚜껑 접촉을 끈 대조군과 시간 간격을 절반으로 줄인 수치 검증도 포함한다. 기본 시간 간격은 0.5 ms다.

저장소 루트에서 Python 3.11 환경으로 실행한다. `--output-dir`에는 새 폴더 경로를 지정한다.

```bash
python -m pip install -r RobotExperiments/baseline/replay/requirements.txt
python RobotExperiments/baseline/replay/run.py --output-dir runs/s2_baseline_01
```

기본 입력은 [기록된 계획 3개](../inputs)다. 새로운 계획을 비교할 때는 같은 상자와 스케일에 대해 만든 `reach_two_grippers.json`, `opening_plan.json`, `point_support_plan.json`을 담은 폴더를 `--plan-dir`에 지정한다.

출력 폴더에는 사용한 입력 사본과 두 결과 파일이 생긴다. `opening_physics.json`에는 두 그리퍼 기준 시험이, `opening_point_support_physics.json`에는 팁을 추가한 `support_off`, `support_on`, `support_on_no_lid_contact` 시험이 기록된다. 각 시험의 `passed`는 열기 작업의 성공 여부다. 보고서의 `validation.passed`는 대조군의 접촉력, 시간 간격에 대한 민감도 등 검증 항목의 통과 여부다.

## 형상과 출처

- `assets/object_collision.json`에는 S2 본체와 뚜껑의 질량, 관성, 질량중심 및 충돌 상자를 저장했다. 0.4배 OBJ로 계산한 충돌 상자는 본체 10개, 뚜껑 2개다. 각 항목의 `source_sha256`은 사용한 원본 OBJ의 해시다.
- 두 그리퍼의 패드 크기, 마찰계수와 관절 운동학은 Robotiq 2F-85 모델에서 읽는다. 패드 위치는 저장된 파지별 관절값으로 복원한다. [원본 모델](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/robotiq_2f85), [모델 라이선스](assets/LICENSE.robotiq)
- 구형 팁 형상과 장착 위치는 `assets/spherical_tip.urdf`에서 읽는다. 세 팔의 배치와 팁 프리로드는 참조 시나리오를 따른다. [참조 구현](https://github.com/overjs94/scale-aware-contact-transfer/tree/9f42d939c031835cecb5735c0a935d27bb62f29f), [저작 자산 라이선스](assets/LICENSE.authored), [프레임워크 라이선스](assets/LICENSE.framework)

실험에 사용한 원본 OBJ를 보유한 경우 아래 명령으로 충돌 형상 파일을 다시 계산할 수 있다. 이 단계는 배포된 입력을 재생할 때에는 생략한다.

```bash
python -m pip install trimesh==4.12.2 rtree==1.4.1
python RobotExperiments/baseline/replay/export_collision_geometry.py \
  --mesh-dir /path/to/4_S2/meshes \
  --reach RobotExperiments/baseline/inputs/reach_two_grippers.json \
  --output object_collision.json
```

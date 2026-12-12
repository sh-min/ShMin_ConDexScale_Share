# 책상 다리 조립 베이스라인

한 그리퍼가 상판을 들고 다른 그리퍼가 다리를 소켓에 끼우는 작업이다. 다리마다 접근 시점의 손 접촉과 각 부품의 표면을 입력으로 사용한다. 상판을 반대 손에 넘긴 뒤에는 실제 시연에 기록된 손 역할을 따른다. 모든 케이스는 각자의 시연을 입력으로 같은 모델과 판정 코드를 실행한다.

| 케이스 | 시연 입력 | 현재 사용 가능한 자료 |
|---|---|---|
| [S1-A](S1-A/) | `demo_share_261127/1_S1-A-2` | 다리 삽입 4개 구간의 기록과 `demo_share_261127_assets/S1_table_leg_kit`의 부품 메시 5종 |
| [S1-B](S1-B/) | `demo_share_261127/2_S1-B-2` | 받침대 위에 뒤집어 둔 상판을 들어 다리를 끼우는 시연과 받침대를 포함한 부품 메시 6종 |
| [S1-C](S1-C/) | `demo_share_261127/3_S1-C-2` | 거치대에 세워 둔 상판을 들어 수평으로 눕힌 뒤 다리를 끼우는 시연과 부품 메시 7종 |
| [S2-A](S2-A/) | 실행 시 `--episode-dir`로 지정 | 실제 시연의 위치와 ID 확인 대기. 입력이 없으면 다른 시나리오를 대신 선택하지 않는다. |

## 세 단계에서 무엇을 측정하나

1. **시연 검사 (`inspect`)**. 기록의 시나리오 ID, 손, 부품, 다리의 PEG와 상판 소켓의 HOLE을 확인한다. 접근 이전 0.25초 안에서 엄지와 다른 두 손 부위 이상에 동시에 양의 접촉력이 기록된 가장 최근의 물리 스텝을 찾는다. 각 다리의 접근 시각과 이후 사람이 다리를 끼운 시각은 따로 저장한다. 이 단계는 CAD 없이 실행할 수 있다.
2. **파지와 로봇 배치 (`plan`)**. Dexonomy Shadow로 사전 학습한 원래 Net1과 Net2를 시드 17로 사용한다. Net1은 관측한 손 부위의 배정안을, Net2는 배정안에 맞는 표면점을 제안한다. 상판과 다리를 각각 처리한다. 각 그리퍼에서 첫 패드는 예측점에, 반대 패드는 그 점에서 부품 안쪽으로 향한 선이 처음 빠져나오는 면에 놓는다. 너비 85 mm와 대향 법선 오차 15°를 통과한 첫 후보에 대해, 실제 Panda와 Robotiq 형상으로 접근부터 시연의 삽입까지 추적할 수 있는지 검사한다. 팔 간 간섭, 패드 접촉, 관절 속도, 로봇 자세에서 재구성한 PEG–HOLE 오차를 기록한다.
3. **MuJoCo 접촉 실험 (`physics`)**. 로봇 배치가 가능한 삽입 구간에서 그리퍼 패드가 상판과 다리를 잡고 움직이도록 한다. 부품의 위치와 삽입 판정은 시뮬레이션의 실제 접촉으로 계산한다. 시연에 기록된 성공은 비교값이다. 각 다리는 당시의 조립 상태에서 독립적으로 시작하므로 네 구간의 통과 수와 손 교대를 포함한 연속 조립의 성공은 구별해 해석한다.

## 실행

현재 외장하드에서 S1-A의 전체 파이프라인을 한 번 실행하는 명령이다. 시연의 `meshes/`에는 배포된 PLY를 부품 좌표와 삼각형을 보존해 변환한 OBJ가 있다. `collision/`에는 MuJoCo용 충돌 형상이 있다.

```bash
cd /media/robin/shMin/ShMin_ConDexScale_Share
task=RobotExperiments/baseline/table_assembly
episode=/media/robin/shMin/Shmin_ConDexScale/data/demo_share_261127/1_S1-A-2
bash "$task/run_case.sh" --case S1-A --stage physics \
  --episode-dir "$episode" --collision-dir "$episode/collision"
```

기본 접촉 선택 방식은 `--contact-policy latest`이다. 각 손의 최신 관측을 원본 메시와 대조했을 때 양손이 모두 표면 오차 1 mm 이내인 구간은 4개 중 1개다. 별도 비교 옵션 `--contact-policy latest-mesh-valid`를 추가하면 가장 최근 관측이 기준을 벗어난 손에 한해 같은 삽입 구간의 접근 시점 직전 0.25초에서 더 이른 관측을 찾는다. 매번 같은 손과 부품의 동시 접촉점 전체를 사용한다. S1-A에서는 마지막 삽입에서 다리를 쥔 손의 관측을 12 ms 앞당겨 4개 중 2개 구간이 입력 검사를 통과한다. 실제 로봇 삽입 성공 여부는 이후 단계에서 평가한다.

기본 `inspect`는 Python 3.11 이상의 표준 라이브러리만 사용한다. 새 메시와 시연 접촉의 일치 여부까지 확인하려면 다음과 같이 프로젝트 파이썬 환경을 사용한다.

```bash
cd /media/robin/shMin/ShMin_ConDexScale_Share
task=RobotExperiments/baseline/table_assembly
bash "$task/run_case.sh" --case S1-A --stage inspect --contact-policy latest-mesh-valid
```

S2-A 시연을 받으면 그 폴더를 명시한다. 프레임과 접촉 로그, 키프레임이 같은 시연에서 나온 것인지 확인한 뒤 처리한다. 입력 형식은 `demo_share`의 `*.frames.jsonl.gz`, `*.contacts.jsonl.gz`, 시연 JSON, `keyframes/**/*.keyframes.json`이다.

```bash
python3 "$task/run.py" --case S2-A --stage inspect --episode-dir "/path/to/S2-A"
```

파지와 로봇 배치는 해당 시연의 **축척 적용 전, 오른손 부품 좌표계, 미터 단위 OBJ**가 필요하다. S1-A에서는 상판 `SM_KitTopClean.obj`, 다리 `SM_KitLeg.obj`를 사용한다. 소켓 `SM_KitSocket22.obj`가 있으면 운동학 단계에서도 소켓과 로봇의 간섭을 검사한다. 실제로 검사된 부품은 `robot_plan.json`의 `collision_parts`에서 확인할 수 있다. S1-A의 부품 축척 0.3은 로그에서 읽어 한 번 적용한다. S2-A는 자신의 시연 헤더에서 파일명과 축척을 읽는다.

```bash
bash "$task/run_case.sh" --case S1-A --stage plan --episode-dir "$episode"
```

S2-A도 계획과 물리 실험을 지원한다. 실제 S2-A 시연을 받으면 `--case S2-A --episode-dir "/path/to/S2-A"`와 그 시연에 해당하는 메시를 지정한다. 이번 묶음의 `S2_box_lid`는 경첩 상자 작업이다.

### S1-B 베이스라인

```bash
cd /media/robin/shMin/ShMin_ConDexScale_Share
episode=/media/robin/shMin/Shmin_ConDexScale/data/demo_share_261127/2_S1-B-2
bash RobotExperiments/baseline/table_assembly/run_case.sh \
  --case S1-B --stage physics --collision-dir "$episode/collision"
```

상판은 소켓이 위로 오도록 받침대에 올려 둔 상태에서 시작한다. 시연의 첫 삽입은 `leg4 → sock1`이다. 베이스라인은 상판과 다리를 이미 잡고 소켓에 접근하는 시점부터 평가한다. 받침대에서 상판을 들어 올리는 동작은 원본 시연 `S1B2_success_pip_keyframes.mp4`에서 볼 수 있다. 출력은 `runs/table_assembly/S1-B/`에 저장한다.

### S1-C 베이스라인

```bash
cd /media/robin/shMin/ShMin_ConDexScale_Share
episode=/media/robin/shMin/Shmin_ConDexScale/data/demo_share_261127/3_S1-C-2
bash RobotExperiments/baseline/table_assembly/run_case.sh \
  --case S1-C --stage physics --collision-dir "$episode/collision"
```

원본 Net1·Net2, 두 그리퍼와 1 mm 접촉 표면 기준을 적용한다. 물리 실험의 입력은 상판을 이미 눕힌 뒤 각 다리가 소켓에 접근하기 시작할 때의 자세다. 거치대에서 상판을 꺼내 눕히는 동작은 `S1C2_success_pip_keyframes.mp4`의 처음 약 7초에서 볼 수 있다. 실행 출력 경로는 `runs/table_assembly/S1-C/`다.

### 삽입 동작을 영상으로 먼저 보기

`preview`는 삽입 한 구간만 계산하고 `preview.mp4`를 저장한다. 아래 명령은 첫 번째 다리 `leg4 → sock4`를 선택하고 저장한 영상을 연다.

```bash
cd /media/robin/shMin/ShMin_ConDexScale_Share
bash RobotExperiments/baseline/table_assembly/run_case.sh --case S1-A --stage preview --open-video
```

이 모드에서는 Net1·Net2가 고른 파지로 패드를 배치하고, 시연에 기록된 부품 움직임을 두 그리퍼 손목의 목표 궤적으로 사용한다. 물체의 실제 이동과 접촉은 MuJoCo가 중력과 패드 힘을 적용해 계산한다. 영상에서 물체가 미끄러지거나 다리가 빠지는 것도 관찰할 수 있다. Panda 팔 전체의 도달 가능성과 링크 간섭은 이 모드의 평가 범위에서 제외한다.

시연 접촉점과 메시 표면의 허용 거리는 이 모드에서만 1.5 mm다. 삽입 번호는 `--preview-insertion 1`부터 `4`까지, 이 허용 거리는 `--preview-gap-mm`로 지정할 수 있다. 정규 `physics` 단계는 원래 1 mm 기준과 로봇 배치 검사를 수행한다. 미리보기 결과는 실행별 `*-preview-*/preview.json`에 `baseline: false`로 기록한다.

상판을 구형 팁으로 받치고 다리를 그리퍼로 잡는 조건도 같은 시연에서 볼 수 있다.

```bash
bash RobotExperiments/baseline/table_assembly/run_case.sh \
  --case S1-A --stage preview --tabletop-tool tip --open-video
```

첫 삽입에서는 왼쪽의 구형 팁이 상판을 받치고 오른쪽의 Robotiq 2F-85가 다리를 잡는다. 다리 파지는 Net1·Net2가 정하고, 상판의 받침 위치는 메시에서 계산한다. 구형 팁을 따라가도록 만드는 것은 손목의 목표 위치이며, 상판은 자유 물체로 두고 지지력을 실제 접촉에서 계산한다. `preview.json`에 팁의 지지 접촉 유지 비율과 다리 그리퍼의 양쪽 접촉 유지 비율이 기록된다.

같은 구간에서 접촉 위치를 예상하는 Net1을 비교하려면 위 명령에 `--net1 shared-contact`를 추가한다. 이전 학습의 60에폭 체크포인트에서 배정 점수를 얻고 원본 Net2로 표면점을 고른다. 바뀐 배정 점수와 실제 그리퍼 패드 위치는 `grasps.json`에서 비교할 수 있다. [수정 Net1 학습과 평가 기록](../../../Net1/shared_contact_prior/)

### 소켓의 구멍과 접촉 실험

S1-A에서는 파지 예측과 팔 배치에 원본 표면을 쓰고, 물리 접촉 계산에는 볼록 조각으로 근사한 형상을 쓴다. 상판과 다리는 배포 FBX에 포함된 충돌 조각을 사용한다. 소켓은 단일 볼록 껍질을 씌우면 다리가 들어갈 구멍이 막힌다. 그래서 원본 소켓을 구멍의 네 벽을 따라 나눈 뒤 볼록 조각을 만들고, 축척 적용 전 폭 22 mm인 사각 통로 전체가 비어 있는지 확인한다. 각 부품의 `collision/<메시 이름>/manifest.json`에 원본 해시, 생성 방식, 검증 수치가 남는다.

다른 CAD를 사용하는 경우 볼록한 원본이나 축에 평행한 평면으로 구성된 형상은 코드가 직접 처리한다. 자체 분할한 OBJ 조각은 `--collision-dir` 아래 부품별 `manifest.json`에 `source_sha256`과 `pieces`로 등록한다. 이 형식은 `manifold3d`로 조각 합집합과 원본 체적을 대조한다. 충돌 형상을 확인할 수 없는 삽입은 미평가로 기록한다.

배포 메시를 변환하는 코드는 [prepare_assets.py](prepare_assets.py), S1-A 물리 실험용 충돌 형상을 준비하는 코드는 [prepare_collision_assets.py](prepare_collision_assets.py)다. S1-A 소켓은 총 91개 조각이며, 근사한 체적이 원본보다 0.7984% 크다. 시연 축척 0.3을 적용한 사각 통로 너비는 6.6 mm다.

각 물리 실험은 접근 시점에 이미 쥔 상태에서 시작한다. 상판과 당시 붙어 있던 소켓·다리는 한 조립체로, 이번에 끼울 다리는 독립된 자유 물체로 둔다. 두 손목이 계획 궤적을 따라갈 때 패드가 힘으로 부품을 움직인다. 마지막 판정 구간에는 PEG–HOLE의 정렬, 다리와 소켓의 양의 접촉력, 네 패드 측의 유효 접촉을 함께 확인한다. 접근 이후 전체 추적·유지 구간에서도 두 그리퍼 각각 90% 이상 양측 접촉을 유지해야 한다. 이 베이스라인에서는 이미 잡은 물체를 움직이는 부분을 시험하며 최초 집기와 중간 손 교대 동작은 별도 구간이다.

기본 셀은 첫 접근 시 상판 원점을 `[0, 0, 0.50]` m에 놓고 좌우에 Panda 팔을 0.48 m씩 떨어뜨려 설치한 가상 배치다. 한 시연 안에서 이 배치를 고정한다. 실제 설치에 맞출 때는 두 팔의 바닥 위치와 Z축 회전, 시연에서 로봇 월드로의 변환을 `--cell cell.json`으로 지정한다. `world_from_demo`는 미터 단위 위치와 xyzw 쿼터니언이다.

```json
{
  "world_from_demo": [0, 0, 0, 0, 0, 0, 1],
  "mounts": {
    "left":  {"position_m": [0, 0.48, 0], "yaw_deg": -90},
    "right": {"position_m": [0, -0.48, 0], "yaw_deg": 90}
  }
}
```

## 결과 읽기

각 실행은 `runs/table_assembly/<케이스>/` 아래에 새 폴더를 만든다. `--output-root`로 저장 위치를 바꿀 수 있다.

| 파일 | 확인할 내용 |
|---|---|
| `summary.json`, `episode.json` | 케이스, 원본 시연 ID와 파일 해시, 손 교대, 다리와 소켓, 접촉 관측, 시연에 기록된 삽입 |
| `contact_selection.json` | `latest-mesh-valid`에서 손별 원래 관측과 선택된 관측, 표면까지의 최대 거리, 입력 검사를 통과한 삽입 구간 수 |
| `grasps.json` | 사용한 체크포인트, 두 부품의 예측점과 반대편 패드, 후보를 얻지 못한 이유 |
| `robot_plan.json` | 다리별 추적 가능 여부, 처음 실패한 시점, 팔의 자세와 PEG–HOLE 오차 |
| `physics.json` | 운동학을 통과해 실제로 시험한 구간, 부품 접촉과 삽입 판정, 생략한 구간의 이유 |

S1-A 시연에서 다리가 끼워졌다는 기준은 PEG–HOLE 거리 1 mm와 축 오차 8° 안에서 0.5초간 유지하는 것이다. 다른 시연은 자신의 로그에 기록된 기준을 사용한다. [기존 경첩 상자 열기 베이스라인](../README.md)

물리 결과에서는 전체 삽입 구간 수(`insertions_total`), 수치적으로 유효하게 끝난 시험 수(`insertions_valid`), 그중 성공한 수(`independent_insertions_passed`)를 함께 본다. 각 결과 JSON에는 작업명, 케이스, 원본 시연 ID와 원본 기록 해시가 들어간다.

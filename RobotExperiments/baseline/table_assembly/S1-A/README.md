# 책상 조립 베이스라인 · S1-A

공유본 `demo_share_261127/1_S1-A-2`의 성공 시연이다. 사람이 상판을 왼손에 들고 오른손으로 다리 두 개를 끼운 다음, 상판을 오른손으로 넘기고 왼손으로 나머지 두 개를 끼운다.

| 시연 순서 | 삽입한 다리와 소켓 | 상판을 쥔 손 |
|---|---|---|
| 1 | leg4 → sock4 | 왼손 |
| 2 | leg3 → sock2 | 왼손 |
| 3 | leg1 → sock3 | 오른손 |
| 4 | leg2 → sock1 | 오른손 |

이 표는 사람이 수행한 시연의 기록이다. 로봇 결과는 실행 후 다리별로 생성한다. 시연의 손 역할과 소켓은 코드가 해당 기록에서 읽는다.

저장소 루트에서 현재 공유본을 검사하는 명령이다. Python 3.11 이상에서 실행할 수 있다.

```bash
python3 RobotExperiments/baseline/table_assembly/run.py --case S1-A --stage inspect \
  --demo-root /media/robin/shMin/Shmin_ConDexScale/data/demo_share_261127
```

배포된 메시 5종은 외장하드의 시연 폴더 `1_S1-A-2/meshes/`에 준비되어 있다. 상판과 다리의 로봇 파지를 계산할 때는 원본 부품 좌표계의 `SM_KitTopClean.obj`, `SM_KitLeg.obj`를 사용한다. 물리 실험은 같은 시연의 `collision/`에 준비한 상판과 다리의 충돌 형상, 삽입 구멍을 보존한 소켓 형상을 사용한다. [전체 실행 명령과 접촉 관측 선택 옵션](../README.md#실행)

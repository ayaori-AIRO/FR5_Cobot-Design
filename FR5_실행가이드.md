# FR5 실행 가이드

**평소 실행 순서**는 터미널 1에서 FR5와 RViz 시작 → 터미널 2에서 카메라 시작 → 터미널 3에서 스캔 → 3D 재구성 → 파지 미리보기 → 실물 실행입니다. 처음 사용하거나 작업 영역이 바뀌었다면 스캔 전에 [작업 영역과 정면 등록](#작업-영역과-정면-등록)을 확인하세요.

## 터미널 1 · FR5 드라이버, MoveIt, RViz

```bash
cd ~/FR5_Cobot-Design
source /opt/ros/humble/setup.bash
source install/local_setup.bash
ros2 launch fairino5_v6_moveit2_config demo.launch.py
```

RViz에서 FR5의 현재 자세와 AG95 개도를 확인합니다. **Plan**은 경로를 표시하고 **Execute**와 **Plan & Execute**는 실물 로봇을 움직입니다. [FR5 웹 제어 화면](http://192.168.58.2/login.html)도 사용할 수 있습니다.

## 터미널 2 · D435i 3대 동시 실행

```bash
cd ~/FR5_Cobot-Design
source /opt/ros/humble/setup.bash
source install/local_setup.bash
ros2 launch ./python/camera_live/d435i.launch.py
```

시작할 때 연결된 카메라만 실행합니다. 로그의 **D435i 카메라 시작 결과**에서 RGB, 정렬 깊이, 점군 수신 상태를 확인하세요. 스캔에는 **worktable과 wrist의 RGB 및 정렬 깊이**가 필요합니다. 적재함 카메라는 연결하지 않아도 됩니다.

| 위치 | ROS 이름 | 시리얼 | RViz PointCloud2 토픽 |
| --- | --- | --- | --- |
| 물체 작업대 뒤 | worktable | 263622079700 | `/camera/worktable/depth/color/points` |
| 로봇 손목 | wrist | 332322073999 | `/camera/wrist/depth/color/points` |
| 적재함 뒤 | loading_box | 263622079687 | `/camera/loading_box/depth/color/points` |

이미 실행 중인 노드는 기존 설정을 유지합니다. RGB만 켜 둔 경우 해당 드라이버를 종료한 뒤 동시 실행 명령을 다시 사용하세요. **터미널 1과 2는 작업 중 계속 열어 둡니다.**

## 터미널 3 · 스캔부터 파지까지

새 터미널을 열 때마다 아래 세 줄을 먼저 실행합니다. 이후 명령은 한 단계씩 실행하세요.

```bash
cd ~/FR5_Cobot-Design
source /opt/ros/humble/setup.bash
source install/local_setup.bash
```

> **실물 이동 전** 그리퍼가 비어 있고 완전히 열렸는지, 팔이 저장된 스캔 정면 자세인지 확인하세요. 작업대와 기둥 일부는 충돌 검사에 포함되지 않습니다. 경로에 사람·케이블·장애물이 없고 현장에서 비상정지를 조작할 수 있을 때만 진행하세요.

### AG95 그리퍼 수동 열기·닫기 (선택)

터미널 1에서 FR5 드라이버를 실행하고 터미널 3에서 위 환경 설정을 마친 뒤 사용하세요. **명령을 보내면 실물 그리퍼가 움직입니다.** 자동 파지 중에는 사용하지 마세요. 손가락이 움직일 공간을 비우고, 물체를 잡고 있다면 내려놓은 뒤 여세요.

**완전히 열기 (개도 100%)**

```bash
ros2 service call /fairino_remote_command_service fairino_msgs/srv/RemoteCmdInterface "{cmd_str: 'MoveGripper(1,100,20,20)'}"
```

**닫기 (목표 개도 0%)**

```bash
ros2 service call /fairino_remote_command_service fairino_msgs/srv/RemoteCmdInterface "{cmd_str: 'MoveGripper(1,0,20,20)'}"
```

### 1. 다각도 스캔

```bash
python3 python/grasp/scanning.py
```

1. 두 카메라 영상이 보이면 **스캔 창**에서 `P`를 눌러 RViz 경로를 확인합니다.
2. 계획이 성공한 뒤 **스캔 창에서 `A`를 누르면 실물 이동과 촬영이 시작됩니다.** `Q`는 중단 요청입니다.
3. 작업대 고정 카메라 1개 시점과 손목 카메라 4개 시점(정면·우측·좌측·상단)을 저장합니다. 우측에서 좌측으로 갈 때 정면을 경유합니다.
4. 터미널에 **5개 시점 저장 및 정면 복귀 완료**가 나오면 다음 단계로 진행합니다.

결과는 `python/grasp/result/scan_*/`에 저장됩니다. 이후 파지가 끝날 때까지 물체와 매트 위치를 유지하세요.

### 2. 3D 재구성과 파지점 확인

```bash
python3 python/grasp/reconstruction.py
```

최신 스캔을 사용합니다. 터미널에서 물체 번호, 손끝 중심, 닫힘축, 폭, 바닥 여유를 확인합니다. 이 단계에서는 로봇이 움직이지 않습니다.

| 3D 창 키 | 표시 내용 |
| --- | --- |
| `1` | 촬영 시점별 색상 |
| `2` | RGB 점군 |
| `3` | 표면 메시 |
| `4` | 파지 후보가 생성된 경우 파지점 표시 |
| `Q` | 창 닫기 |

창 없이 계산만 하려면 `python3 python/grasp/reconstruction.py --no-view`를 사용합니다. 촬영이 누락된 경우 부분 재구성만 확인할 수 있으므로 다시 스캔하세요.

### 3. 파지 미리보기

아래에서 원하는 명령 하나를 선택합니다. `--id 2`의 숫자는 **이번 스캔의 물체 번호**로 바꾸세요.

```bash
# 저장된 좌표와 순서만 확인
python3 python/grasp/pick_one.py --all --offline

# RViz에서 전체 경로 확인
python3 python/grasp/pick_one.py --all

# RViz에서 2번 물체만 확인
python3 python/grasp/pick_one.py --id 2
```

`--all`과 `--id`를 모두 생략하면 최고 점수 물체 하나를 선택합니다. `--all`은 누운 육각기둥에 ±30° 경사 파지를 먼저 시도합니다. 경사 후보가 없거나 경로 계획에 실패하면 같은 물체의 복원 파지점을 검사합니다. 다른 물체는 처음부터 복원 파지점을 사용합니다. `--offline`은 저장된 일반 파지 좌표만 표시합니다. 단일 `--id`는 기본적으로 일반 파지이며 경사 우선은 5절을 참고하세요.

### 4. 파지 실물 실행

**전체 물체를 점수순으로 한 번씩 처리**

```bash
python3 python/grasp/pick_one.py --all --execute
```

**특정 물체 하나만 처리**

```bash
python3 python/grasp/pick_one.py --id 2 --execute
```

경로를 확인하고 **터미널에서 `A` 입력 후 Enter**로 실행합니다. Enter만 누르면 취소합니다. 각 물체를 잡아 50 mm 들어 올리고 제자리에 내려놓은 뒤 그리퍼를 열고 접근 방향을 따라 상공으로 후퇴합니다. 기본 `--all`은 후퇴 자세에서 다음 물체 상공으로 이동하고 마지막 물체를 처리한 뒤에만 정면으로 복귀합니다. 연결 경로를 계획할 수 없으면 전체 동작을 시작하지 않습니다.

> **기본 실행은 저장된 스캔만 사용합니다.** 작업대와 손목 카메라로 물체 이동이나 새 장애물을 확인하지 않습니다. 스캔 당시 배치와 다르면 실행을 취소하고 다시 스캔·재구성하세요. 실행 중에도 물체가 밀리거나 주변이 바뀌면 작업을 중지하세요.

기존 카메라 재검사가 필요하면 실물 실행 명령에 `--live-check`를 추가합니다. 이 모드에서는 손목 카메라의 촬영 자세를 맞추기 위해 매번 정면으로 복귀합니다.

```bash
python3 python/grasp/pick_one.py --all --execute --live-check
```

`--all`과 `--id N --tilt-execute`에서 수직 파지 경로를 계획할 수 없거나 `--live-check` 사용 중 정면에서 열린 패드 영역을 확인하지 못하면 같은 물체의 다음 후보를 찾습니다. 저장 파지점에서 시작해 같은 닫힘축으로 윗면 기준 파지 깊이를 30 → 25 → 20 mm 순으로 줄입니다. 저장 깊이가 25 mm이면 20 mm만 추가 검사합니다. 각 깊이에서 양쪽 접촉점과 파지 폭을 다시 계산하고 전체 개폐 시 바닥 여유가 10 mm 이상인지 확인합니다. 그래도 경로가 없으면 닫힘축 ±5° 회전, 패드 면을 따라 중심 ±2 mm 이동, 다른 접촉면을 검토합니다. 각 후보는 양쪽 접촉과 바닥·주변 여유 검사를 통과해야 합니다.

처음 승인한 경로가 바뀌면 정면에서 멈춘 채 RViz에 새 경로를 표시합니다. 변경된 경로를 확인한 후 다시 `A`와 Enter로 승인하세요. Enter만 누르면 취소합니다. `--live-check`를 사용하면 승인 후 깊이를 다시 확인합니다. 동기화 실패가 계속되거나 작업 장면이 바뀌면 중단합니다. 이동을 시작한 물체는 자동으로 다시 잡지 않습니다.

### 5. 누운 육각기둥 한 개 자동 선택 · 경사 우선, 복원 파지점 대체

일반 파지와 육각기둥 파지의 저장 점군 충돌 검사는 복원 창의 `2`번 RGB 화면과 같은 `object_XX_shape.ply`를 사용합니다. `4`번 화면은 표시용으로 점을 더 줄입니다. 정제 파일이 없으면 `python3 python/grasp/reconstruction.py --no-view`로 다시 복원하세요. 최신 작업대 영상 검증은 `--live-check`를 지정한 경우에만 수행합니다.

아래 명령은 ±30° 경사 파지를 우선 검토합니다. 경사 후보가 없거나 양쪽 손목 방향 모두 경로를 계획할 수 없으면 같은 스캔의 `grasp_points.json`에서 해당 물체의 손끝 좌표, 닫힘축, 폭을 그대로 사용해 일반 수직 파지를 검토합니다. 육각기둥 판정이나 저장 파지점이 없으면 중단합니다. 수직 파지 후보도 모두 검사에 실패하면 움직이지 않습니다.

```bash
# 최신 스캔의 육각기둥 후보와 패드 접촉 예상 이미지 확인
python3 python/grasp/hex_tilt_preview.py

# 후보 중 2번의 접근과 복귀 경로 확인
python3 python/grasp/pick_one.py --id 2 --tilt-preview
```

**실물 실행**에서는 경로를 다시 계획합니다. 터미널에 표시된 파지 방식(±30° 경사 또는 복원 파지점), 예상 폭과 RViz 경로를 다시 확인한 후 `A`와 Enter를 누릅니다. 실물 이동 전 수직 파지 후보 변경 시 4절의 재승인 절차가 적용됩니다.

```bash
python3 python/grasp/pick_one.py --id 2 --tilt-execute
```

## 작업 영역과 정면 등록

기존 설정이 유효하면 매번 등록할 필요가 없습니다. 터미널 3의 환경 설정을 사용합니다.

**흰 테이프 안쪽 작업 영역 등록 또는 확인**

```bash
python3 python/grasp/main.py
```

기존 영역이 있으면 자동으로 불러옵니다. 새로 등록할 때는 매트를 비우고 기존 영역이 있으면 `R`을 누릅니다. 흰 테이프 안쪽 모서리 네 곳을 둘레 순서로 클릭하고 `S`를 누릅니다. 우클릭하면 마지막 점을 취소합니다. 빈 매트 15장 등록이 끝나면 물체를 올립니다. `1`은 RGB, `2`는 물체 ID, `Q`는 종료입니다.

**스캔 정면 기준 변경**

```bash
python3 python/grasp/scanning.py --record-front
```

현재 정지 자세를 새 정면으로 덮어씁니다. **이 명령은 로봇을 정면으로 이동시키지 않습니다.** 설정은 `python/grasp/config/workspace.json`과 `python/grasp/config/scan_poses.json`에 각각 저장됩니다.

## 문제가 생겼을 때

| 증상 | 확인할 내용 |
| --- | --- |
| 영상이 없거나 깊이 수집 지연 | 터미널 2의 수신 결과를 확인하고 아래 명령으로 정렬 깊이가 계속 들어오는지 확인합니다. |
| 저장한 정면 자세에서 시작하라는 메시지 | 실제 자세를 확인합니다. 임의의 자세에서 `--record-front`로 기준을 바꾸지 마세요. |
| `--live-check` 물체 수·표면·중심 불일치 | 가림이나 물체 이동을 확인하고 다시 스캔한 후 재구성합니다. 물체 번호를 다시 확인하세요. |
| 파지 도중 중단 | 자동 해제나 자동 복귀를 기대하지 마세요. 물체가 잡혀 있는지와 팔의 위치를 먼저 확인하세요. `--all`을 다시 실행하면 처음부터 처리할 수 있습니다. |

각 수신 확인 명령은 `Ctrl+C`로 종료합니다.

```bash
ros2 node list
ros2 topic hz /camera/worktable/aligned_depth_to_color/image_raw
ros2 topic hz /camera/wrist/aligned_depth_to_color/image_raw
```

ROS 드라이버를 끄고 카메라 컬러 영상만 한 창에서 확인할 때는 `python3 python/camera_live/d435i_view.py`를 사용합니다.

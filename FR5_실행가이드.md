# FR5 로봇팔 및 카메라 실행 가이드
http://192.168.58.2/login.html?v=1797054807001
## 1. 새 터미널을 열 때마다

아래 세 줄을 먼저 실행합니다. 이후의 모든 상대 경로는 저장소 루트 기준입니다.

```bash
cd ~/FR5_Cobot-Design
source /opt/ros/humble/setup.bash
source install/local_setup.bash
```

## 2. 로봇 드라이버와 RViz 실행 · 터미널 1

```bash
ros2 launch fairino5_v6_moveit2_config demo.launch.py
```

이 터미널을 열어 둡니다. RViz에서 실제 FR5와 AG95의 상태를 확인할 수 있습니다. AG95 피드백 노드는 함께 시작됩니다. XYZ 화살표로 반투명 목표 팔을 옮기고 **Plan**을 누르면 궤적을 확인할 수 있습니다. **Execute**는 계획한 궤적으로 실제 로봇을 움직입니다.

## 2-1. 연결된 D435i 드라이버 한 번에 실행

```bash
cd ~/FR5_Cobot-Design
source /opt/ros/humble/setup.bash
ros2 launch ./python/camera_live/d435i.launch.py
```

물체 작업대(`worktable`), 손목(`wrist`), 적재함(`loading_box`) 중 시작할 때 연결된 카메라만 실행합니다. 각 카메라의 RGB와 깊이 영상은 640×480, 30 fps이며 컬러 정렬 깊이와 포인트클라우드도 켭니다.

이미 실행 중인 같은 이름의 노드는 기존 설정을 사용합니다. RGB 전용으로 실행한 드라이버는 해당 터미널에서 먼저 `Ctrl+C`로 종료하세요. 통합 실행 터미널에서 `Ctrl+C`를 누르면 이번에 시작한 드라이버가 함께 종료됩니다. 추가 연결한 카메라는 명령을 다시 실행하면 인식합니다.

## 2-2. 물체 작업대 카메라 드라이버 · 별도 터미널

새 터미널에서 1절의 환경 설정 후 물체 작업대 뒤에 설치한 D435i를 실행합니다.

```bash
ros2 launch realsense2_camera rs_launch.py \
  camera_name:=worktable serial_no:=_263622079700 \
  enable_color:=true enable_depth:=true \
  align_depth.enable:=true pointcloud.enable:=true \
  depth_module.depth_profile:=640x480x30 rgb_camera.color_profile:=640x480x30
```

이 터미널을 열어 둡니다. RViz의 **Displays → Add → PointCloud2**에서 **Topic**을 `/camera/worktable/depth/color/points`로 설정합니다. 파지 코드가 사용하는 컬러 정렬 깊이 영상은 `/camera/worktable/aligned_depth_to_color/image_raw`로 발행됩니다.

## 3. 카메라 캘리브레이션 · 터미널 2와 3

터미널 1을 실행한 상태에서 아래 두 절차 중 사용할 카메라 하나를 선택합니다. 터미널 2에서는 카메라를 켜 두고, 터미널 3에서는 해당 카메라의 보정 프로그램을 실행합니다.

### 손목 D435i · Eye-in-Hand

ChArUco 보정판을 작업대에 고정하고 손목 카메라에서 보이도록 합니다.

터미널 2에서 손목 카메라를 실행합니다.

```bash
ros2 launch realsense2_camera rs_launch.py camera_name:=wrist serial_no:=_332322073999 enable_depth:=false rgb_camera.color_profile:=640x480x30
```

터미널 3에서 자동 보정을 실행합니다.

```bash
python3 python/calibration/eye_in_hand/wrist_handeye.py --auto
```

최신 결과는 `python/calibration/eye_in_hand/result/result.json`입니다. 손목 플랜지 기준 컬러 카메라 좌표 변환이 저장됩니다.

### 적재함 고정 D435i · Eye-to-Hand

ChArUco 보정판을 로봇 플랜지 또는 그리퍼에 단단히 고정하고 적재함 카메라에서 보이도록 합니다.

터미널 2에서 적재함 카메라를 실행합니다.

```bash
ros2 launch realsense2_camera rs_launch.py camera_name:=loading_box serial_no:=_263622079687 enable_depth:=false rgb_camera.color_profile:=640x480x30
```

터미널 3에서 자동 보정을 실행합니다.

```bash
python3 python/calibration/loading_box/loading_box_handeye.py --auto
```

최신 결과는 `python/calibration/loading_box/result/result.json`입니다. 로봇 베이스 기준 컬러 카메라 좌표 변환이 저장됩니다.

### 캘리브레이션 창 조작

- **자동** — 영상 창을 클릭하고 보정판 검출 상태와 주변 여유 공간을 확인한 뒤 소문자 `a`를 누릅니다. 이때부터 실제 로봇이 움직입니다. 유효 샘플 24개를 저장하면 자동 계산합니다. 터미널에 `Result saved`가 표시되면 이번 실행의 결과가 저장된 것입니다. `Collection incomplete`는 샘플 부족으로 종료했다는 뜻입니다.
- **수동** — 위의 파이썬 명령에서 `--auto`를 빼고 실행합니다. 서로 다른 자세에서 로봇이 정지한 뒤 영상 창에서 스페이스바로 한 샘플씩 저장합니다. 12개 이상 모았을 때 소문자 `c`로 계산합니다.
- **종료** — 영상 창에서 소문자 `q`를 누릅니다. 각 실행의 샘플은 시작 시 터미널에 출력된 실행별 폴더의 `samples.jsonl`에 기록됩니다.

### 기존 자세로 다시 촬영하기

자동 보정 명령의 `--auto` 대신 `--replay`와 **같은 카메라로 저장한** 샘플 파일의 실제 경로를 지정합니다. 아래의 `/path/to/...`를 교체하세요. 영상 창에서 소문자 `a`를 누르면 저장된 관절 자세를 따라 실제 로봇이 움직이며 새 영상을 촬영합니다.

```bash
# 손목
python3 python/calibration/eye_in_hand/wrist_handeye.py --replay /path/to/wrist_run/samples.jsonl

# 적재함
python3 python/calibration/loading_box/loading_box_handeye.py --replay /path/to/loading_box_run/samples.jsonl
```

적재함 **재생 모드**는 MoveIt에 등록된 작업 공간과 공구 형상을 확인합니다. 등록할 때는 `scene_bounds.json`의 빈 값을 실측한 최소·최대 XYZ(mm)로 채운 다음, 터미널 1이 실행 중일 때 아래 명령을 사용합니다. 하부 프로파일과 기둥은 `base_link`, 공구 외곽은 `fairino_flange` 기준입니다.

```bash
python3 python/calibration/loading_box/register_scene.py python/calibration/loading_box/scene_bounds.json
```

## 4. D435i 최대 3대의 컬러 영상을 한 창에 보기

```bash
source /opt/ros/humble/setup.bash
python3 python/camera_live/dual_d435i_view.py
```

손목 `332322073999`, 물체 작업대 `263622079700`, 적재함 `263622079687` 순서로 실행 시 연결된 카메라만 왼쪽부터 표시합니다. 카메라를 추가 연결하면 뷰어를 다시 실행하세요.

실행 중인 ROS 드라이버의 컬러 영상을 우선 사용합니다. 나머지 카메라는 `rs-enumerate-devices`로 확인하고 USB로 직접 엽니다. 영상 창에서 `q` 또는 `Esc`를 누르면 종료합니다.

## 5. 직접 실행할 필요가 없는 파이썬 파일

| 파일 | 사용하는 곳 |
| --- | --- |
| `python/calibration/eye_in_hand/handeye_motion.py` | 두 보정 프로그램이 자동 자세 생성과 MoveIt 이동에 사용합니다. |
| `python/calibration/loading_box/profile_scene.py` | 적재함 재생 모드가 장애물·공구 등록 상태와 자세 유효성을 확인할 때 사용합니다. |

## 전체 물체 순차 파지

기본 ROS 환경 설정 후 로봇 드라이버와 작업대 카메라를 켭니다. 최신 스캔의 모든 물체에 파지 후보가 있어야 합니다. 한 번 실행할 때마다 점수순으로 각 ID를 한 번 처리합니다. 이전 실행의 완료 기록은 이어받지 않습니다.

```bash
# 저장된 좌표와 작업 순서 확인
python3 python/grasp/pick_one.py --all --offline

# RViz 경로 미리보기
python3 python/grasp/pick_one.py --all
```

정면이 아닌 자세에서 미리보기는 저장된 정면 자세를 가정하며 현재 작업대 검증은 생략합니다. 실물 실행은 스캔 정면 자세와 AG95 완전 열림이 필요합니다. 케이블과 주변 간섭, 비상정지 수단을 확인합니다. RViz에는 팔 경로가 표시되며 물체와 케이블의 충돌까지 검증되지는 않습니다.

```bash
python3 python/grasp/pick_one.py --all --execute
```

A를 한 번 누르면 전체 순서가 시작됩니다. Enter는 시작 전 취소입니다. 물체마다 작업대 영상을 확인하고 파지, 50 mm 상승, 2초 유지, 제자리 놓기, 수직 후퇴, 정면 복귀를 수행합니다. 오류 시 다음 물체로 진행하지 않으며 자동으로 놓거나 복귀하지 않습니다. `--all` 없이 실행하면 한 개만 처리합니다. 기본 실행과 `--id` 지정 모두 수직 후퇴 후 스캔 정면 자세로 돌아옵니다. `--execute`를 생략하면 복귀까지 미리보기만 수행합니다.

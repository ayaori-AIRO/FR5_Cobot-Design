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

## 4. 두 D435i 컬러 영상만 한 창에 보기

```bash
python3 python/camera_live/dual_d435i_view.py
```

이 뷰어는 GStreamer로 USB 비디오 장치를 직접 엽니다. 같은 카메라를 사용하는 RealSense 런치를 먼저 종료하세요. **현재 뷰어에 지정된 시리얼은 왼쪽 `318443060380`, 오른쪽 `261643061505`입니다.** 위의 손목·적재함 카메라 조합을 보려면 이 파일 상단의 `CAMERA_SERIALS`를 사용할 두 시리얼로 바꿔야 합니다. 종료는 터미널에서 `Ctrl+C`입니다.

## 5. 직접 실행할 필요가 없는 파이썬 파일

| 파일 | 사용하는 곳 |
| --- | --- |
| `python/calibration/eye_in_hand/handeye_motion.py` | 두 보정 프로그램이 자동 자세 생성과 MoveIt 이동에 사용합니다. |
| `python/calibration/loading_box/profile_scene.py` | 적재함 재생 모드가 장애물·공구 등록 상태와 자세 유효성을 확인할 때 사용합니다. |

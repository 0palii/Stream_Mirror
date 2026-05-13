"""
vrm_face.py — VRM 头部模型 + MediaPipe 面捕 → 渲染为 ControlNet 结构参考图

用法：
    from vrm_face import VRMFaceRenderer
    renderer = VRMFaceRenderer("H:/anime face.vrm", width=512, height=512)
    renderer.start()                          # 启动面捕线程
    ref_img = renderer.get_reference_pil()    # 获取最新渲染帧（PIL Image）
    renderer.stop()
"""

import threading
import time
import os
import math
import numpy as np
from PIL import Image

# pyrender offscreen 渲染平台选择
# Windows 上 OSMesa 通常不可用，直接不设置让 pyrender 使用默认（pyglet/EGL）
# 如果有 DISPLAY 环境变量则优先用 EGL
if os.environ.get("DISPLAY"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
# Windows 上不设置 PYOPENGL_PLATFORM，让 pyrender 自动用 pyglet offscreen

try:
    import pyrender
    import trimesh
    PYRENDER_OK = True
except Exception as e:
    print(f"[VRM] pyrender import failed: {e}")
    PYRENDER_OK = False

try:
    import mediapipe as mp
    MP_OK = True
except Exception:
    MP_OK = False

try:
    import pygltflib
    GLTF_OK = True
except Exception:
    GLTF_OK = False


# ── MediaPipe FaceMesh 关键点索引 → 用于计算 BlendShape 权重 ──────────────────
# 参考 MediaPipe canonical face model
_EYE_L_TOP    = [386, 374, 373, 390]
_EYE_L_BOT    = [263, 362, 381, 382]
_EYE_R_TOP    = [159, 145, 144, 163]
_EYE_R_BOT    = [33,  133, 157, 158]
_EYE_L_INNER  = 362
_EYE_L_OUTER  = 263
_EYE_R_INNER  = 133
_EYE_R_OUTER  = 33
_MOUTH_LEFT   = 61
_MOUTH_RIGHT  = 291
_MOUTH_TOP    = 13
_MOUTH_BOT    = 14
_BROW_L_INNER = 295
_BROW_L_OUTER = 282
_BROW_R_INNER = 65
_BROW_R_OUTER = 52
_IRIS_L       = 468   # refine_landmarks=True 时才有
_IRIS_R       = 473


def _dist(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def _blendshapes_from_landmarks(lm, img_w, img_h):
    """
    从 MediaPipe 478 关键点计算 VRM BlendShape 权重（0~1）。
    返回 dict: {preset_name: weight}
    """
    # 眼睛开合（blink）：眼睛高度 / 眼睛宽度
    eye_l_h = (_dist(lm[386], lm[374]) + _dist(lm[373], lm[390])) / 2
    eye_l_w = _dist(lm[_EYE_L_INNER], lm[_EYE_L_OUTER])
    eye_r_h = (_dist(lm[159], lm[145]) + _dist(lm[144], lm[163])) / 2
    eye_r_w = _dist(lm[_EYE_R_INNER], lm[_EYE_R_OUTER])

    # 归一化开合比（正常睁眼约 0.25~0.35，闭眼 < 0.1）
    open_l = min(1.0, (eye_l_h / (eye_l_w + 1e-6)) / 0.28)
    open_r = min(1.0, (eye_r_h / (eye_r_w + 1e-6)) / 0.28)
    blink_l = max(0.0, 1.0 - open_l)
    blink_r = max(0.0, 1.0 - open_r)
    blink   = (blink_l + blink_r) / 2.0

    # 嘴巴开合 (A/O)
    mouth_h = _dist(lm[_MOUTH_TOP], lm[_MOUTH_BOT])
    mouth_w = _dist(lm[_MOUTH_LEFT], lm[_MOUTH_RIGHT])
    mouth_open = min(1.0, (mouth_h / (mouth_w + 1e-6)) / 0.6)

    # 虹膜方向（需要 refine_landmarks）
    lookup = lookdown = lookleft = lookright = 0.0
    if len(lm) > 473:
        # 左眼虹膜位置相对于眼眶中心
        eye_l_cx = (lm[_EYE_L_INNER].x + lm[_EYE_L_OUTER].x) / 2
        eye_l_cy = (lm[_EYE_L_INNER].y + lm[_EYE_L_OUTER].y) / 2
        iris_l_dx = (lm[_IRIS_L].x - eye_l_cx) / (eye_l_w + 1e-6)
        iris_l_dy = (lm[_IRIS_L].y - eye_l_cy) / (eye_l_w + 1e-6)

        eye_r_cx = (lm[_EYE_R_INNER].x + lm[_EYE_R_OUTER].x) / 2
        eye_r_cy = (lm[_EYE_R_INNER].y + lm[_EYE_R_OUTER].y) / 2
        iris_r_dx = (lm[_IRIS_R].x - eye_r_cx) / (eye_r_w + 1e-6)
        iris_r_dy = (lm[_IRIS_R].y - eye_r_cy) / (eye_r_w + 1e-6)

        avg_dx = (iris_l_dx + iris_r_dx) / 2
        avg_dy = (iris_l_dy + iris_r_dy) / 2

        SCALE = 3.0
        if avg_dx > 0.02:
            lookleft  = min(1.0, avg_dx * SCALE)
        elif avg_dx < -0.02:
            lookright = min(1.0, -avg_dx * SCALE)
        if avg_dy < -0.02:
            lookup    = min(1.0, -avg_dy * SCALE)
        elif avg_dy > 0.02:
            lookdown  = min(1.0, avg_dy * SCALE)

    return {
        "blink":     blink,
        "a":         mouth_open * 0.7,
        "o":         mouth_open * 0.3,
        "lookup":    lookup,
        "lookdown":  lookdown,
        "lookleft":  lookleft,
        "lookright": lookright,
    }


def _head_pose_from_landmarks(lm):
    """
    从鼻尖、两眼角估算头部旋转（yaw/pitch，弧度）。
    返回 (yaw, pitch)，用于旋转渲染相机视角。
    """
    nose   = lm[1]
    eye_l  = lm[_EYE_L_INNER]
    eye_r  = lm[_EYE_R_INNER]
    chin   = lm[152]
    forehead = lm[10]

    mid_eye_x = (eye_l.x + eye_r.x) / 2
    mid_eye_y = (eye_l.y + eye_r.y) / 2

    yaw   = (nose.x - mid_eye_x) * 3.0     # 左右偏转
    pitch = (nose.y - mid_eye_y) * 2.5     # 上下偏转

    # 限制范围，避免极端角度
    yaw   = max(-0.6, min(0.6, yaw))
    pitch = max(-0.4, min(0.4, pitch))
    return yaw, pitch


class VRMFaceRenderer:
    """
    加载 VRM 头部模型，接收 MediaPipe 面捕数据，
    实时渲染为 PIL Image 作为 ControlNet 结构参考。
    """

    def __init__(self, vrm_path: str, width: int = 512, height: int = 512,
                 camera_index: int = 0):
        self.vrm_path     = vrm_path
        self.width        = width
        self.height       = height
        self.camera_index = camera_index

        self._lock        = threading.Lock()
        self._ref_pil     = None          # 最新渲染帧
        self._running     = False
        self._thread      = None
        self._facemesh    = None
        self._scene       = None
        self._renderer    = None
        self._mesh_node   = None
        self._bs_map      = {}            # preset_name → morph target index list

        self._yaw         = 0.0
        self._pitch       = 0.0
        self._bs_weights  = {}

        self._ok = PYRENDER_OK and MP_OK and GLTF_OK
        if not self._ok:
            print("[VRM] Some dependencies missing, VRM face mask disabled")

    # ── 公开接口 ────────────────────────────────────────────────────────────────

    def start(self):
        if not self._ok or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[VRM] Face mask renderer started")

    def stop(self):
        self._running = False
        if self._renderer is not None:
            try:
                self._renderer.delete()
            except Exception:
                pass
            self._renderer = None
        if self._facemesh is not None:
            try:
                self._facemesh.close()
            except Exception:
                pass
            self._facemesh = None
        print("[VRM] Face mask renderer stopped")

    def get_reference_pil(self) -> Image.Image | None:
        """返回最新渲染帧，None 表示尚未就绪。"""
        with self._lock:
            return self._ref_pil

    def is_ready(self) -> bool:
        with self._lock:
            return self._ref_pil is not None

    # ── 内部：初始化 ─────────────────────────────────────────────────────────────

    def _init_mediapipe(self):
        """使用 mediapipe Tasks API FaceLandmarker（兼容 0.10.x+）。"""
        TASK_FILE = "H:/streamproject2/models/face_landmarker.task"
        if not os.path.exists(TASK_FILE):
            print(f"[VRM] face_landmarker.task not found at {TASK_FILE}")
            print("[VRM]   → fallback: fixed neutral pose (no face tracking)")
            self._facemesh = None
            return

        try:
            BaseOptions           = mp.tasks.BaseOptions
            FaceLandmarker        = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            RunningMode           = mp.tasks.vision.RunningMode
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=TASK_FILE),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._facemesh = FaceLandmarker.create_from_options(options)
            print("[VRM] MediaPipe FaceLandmarker (Tasks API) initialized")
        except Exception as e:
            print(f"[VRM] FaceLandmarker init failed: {e}, using fixed pose")
            self._facemesh = None

    def _init_scene(self):
        """加载 VRM GLB，构建 pyrender Scene。"""
        import pyrender, trimesh, pygltflib

        with open(self.vrm_path, "rb") as f:
            data = f.read()
        gltf = pygltflib.GLTF2.load_from_bytes(data)

        # trimesh 加载所有 mesh（含 morph targets）
        scene_trimesh = trimesh.load(
            trimesh.util.wrap_as_stream(data),
            file_type="glb",
            force="scene",
        )

        self._scene = pyrender.Scene(
            bg_color=[0.0, 0.0, 0.0, 0.0],
            ambient_light=[0.6, 0.6, 0.6],
        )

        # 加入所有 mesh geometry
        if hasattr(scene_trimesh, "geometry"):
            for name, geom in scene_trimesh.geometry.items():
                mesh = pyrender.Mesh.from_trimesh(geom, smooth=True)
                self._mesh_node = self._scene.add(mesh)
        elif isinstance(scene_trimesh, trimesh.Trimesh):
            mesh = pyrender.Mesh.from_trimesh(scene_trimesh, smooth=True)
            self._mesh_node = self._scene.add(mesh)

        # 解析 VRM BlendShape 映射（morph target index per mesh primitive）
        vrm_ext = (gltf.extensions or {}).get("VRM", {})
        bs_groups = vrm_ext.get("blendShapeMaster", {}).get("blendShapeGroups", [])
        for grp in bs_groups:
            preset = grp.get("presetName", "").lower()
            binds  = grp.get("binds", [])
            if preset and binds:
                self._bs_map[preset] = binds   # [{mesh, index, weight(0~100)}, ...]

        # 相机（固定正面视角）
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0, aspectRatio=1.0)
        self._cam_node = self._scene.add(
            camera,
            pose=self._camera_pose(0.0, 0.0, dist=0.35),
        )

        # 方向光
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
        self._scene.add(light, pose=self._camera_pose(0.0, 0.0, dist=1.0))

        self._renderer = pyrender.OffscreenRenderer(self.width, self.height)
        print(f"[VRM] Scene built, blendShapes mapped: {list(self._bs_map.keys())}")

    def _camera_pose(self, yaw, pitch, dist=0.35):
        """生成相机变换矩阵（绕 Y 轴 yaw，绕 X 轴 pitch）。"""
        pose = np.eye(4)
        # 旋转
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        R = np.array([
            [ cy,  sy*sp,  sy*cp],
            [  0,     cp,    -sp],
            [-sy,  cy*sp,  cy*cp],
        ])
        pose[:3, :3] = R
        # 位移（相机在模型正前方 dist 处，稍微抬高对准面部）
        pose[:3, 3] = [sy * dist, -sp * dist + 0.05, cy * dist]
        return pose

    # ── 内部：主循环 ─────────────────────────────────────────────────────────────

    def _loop(self):
        import cv2

        self._init_mediapipe()

        try:
            self._init_scene()
        except Exception as e:
            import traceback
            print(f"[VRM] Scene init failed: {e}")
            traceback.print_exc()
            self._running = False
            return

        # 延迟导入，避免循环依赖
        import stream_app as _app

        # 准备 Tasks API 图像包装
        MpImage = mp.Image
        MpImageFormat = mp.ImageFormat
        last_frame_id = None

        print("[VRM] Renderer loop started, consuming frames from inference thread")

        while self._running:
            # 复用推理线程已读取的摄像头帧，不重复开摄像头
            frame = _app.latest_raw_frame
            if frame is None or id(frame) == last_frame_id:
                time.sleep(0.033)
                continue
            last_frame_id = id(frame)

            # 面部追踪（有 task 文件时）
            if self._facemesh is not None:
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = MpImage(image_format=MpImageFormat.SRGB, data=rgb)
                    result = self._facemesh.detect(mp_img)
                    if result.face_landmarks:
                        lm = result.face_landmarks[0]
                        bs  = _blendshapes_from_landmarks(lm, frame.shape[1], frame.shape[0])
                        yaw, pitch = _head_pose_from_landmarks(lm)
                        self._yaw, self._pitch = yaw, pitch
                        self._bs_weights = bs
                except Exception as e:
                    pass   # 检测失败时保持上一帧姿态

            # 更新相机姿态
            cam_pose = self._camera_pose(self._yaw, self._pitch)
            self._scene.set_pose(self._cam_node, cam_pose)

            # 渲染
            try:
                color, _ = self._renderer.render(self._scene)
                pil = Image.fromarray(color)
                with self._lock:
                    self._ref_pil = pil
            except Exception as e:
                print(f"[VRM] Render error: {e}")

            time.sleep(0.033)   # ~30fps 渲染

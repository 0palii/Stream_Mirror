"""
H:\streamproject2\stream_app.py
StreamDiffusion 实时风格化
- StreamDiffusion: 摄像头 → img2img ~10-20fps 流畅输出
- VRM Face Mask:   3D卡通头部模型跟随面捕，作为结构参考（可开关）
- Flask MJPEG:     PC浏览器 http://localhost:5003  iPad Safari http://<局域网IP>:5003
"""

# 强制离线模式 — 必须在任何 HuggingFace 库 import 之前设置，防止联网超时卡住
import os
os.environ["HF_HUB_OFFLINE"]        = "1"
os.environ["TRANSFORMERS_OFFLINE"]  = "1"
os.environ["DIFFUSERS_OFFLINE"]     = "1"

import cv2, time, threading, queue, io, base64, json, sys
import numpy as np
from flask import Flask, Response, render_template_string
from PIL import Image

# ─── VRM 面具模块（可选，缺少依赖时自动降级）──────────────────────────────────
VRM_MODEL_PATH = "H:/streamproject2/reference/animeface.vrm"
try:
    from vrm_face import VRMFaceRenderer
    _vrm_renderer: VRMFaceRenderer | None = None   # 延迟到第一次启用时初始化
    VRM_AVAILABLE = True
except Exception as _e:
    print(f"[VRM] vrm_face module not loaded: {_e}")
    VRM_AVAILABLE = False
    _vrm_renderer = None

# ─── 配置 ─────────────────────────────────────────────────────────────────────
CAMERA_INDEX       = 0          # ToDesk 映射的笔记本摄像头（0=台式机本机）
STREAM_WIDTH       = 512        # StreamDiffusion 处理分辨率（4:3）
STREAM_HEIGHT      = 384
OUTPUT_WIDTH       = 768        # 最终输出分辨率（4:3）
OUTPUT_HEIGHT      = 576
SD_MODEL_PATH      = "H:/streamproject2/models/DreamShaper_8_pruned.safetensors"
TAESD_PATH         = "H:/streamproject2/taesd"  # TAESD 解码器目录
PROMPT             = "anime style portrait, beautiful character, detailed face, vivid colors, high quality"
NEGATIVE_PROMPT    = "blurry, noisy, lowres, bad anatomy, deformed, ugly, watermark, text"
T_INDEX_LIST       = [35, 45]   # 减小区间跨度 → 帧间抖动更小，面部更稳定
CFG_TYPE           = "self"     # "self" 或 "initialize"，self 速度更快
STRENGTH           = 0.65       # 略降强度 → 更贴近原图结构，背景更清晰
GUIDANCE_SCALE     = 1.4        # 略升 CFG → 提示词对细节的控制力更强

FLASK_PORT         = 5003
MODELS_DIR         = "H:/streamproject2/models"      # 扫描模型用
LORAS_DIR          = "H:/streamproject2/models/loras" # 扫描 LoRA 用

# 跳过这些不兼容的模型文件（不是 SD1.5 格式，无法被 from_single_file 加载）
SKIP_MODELS        = {"SD-3.5_SD35_SD3.5_clip_vae.safetensors"}
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)

# 共享状态
latest_frame_lock  = threading.Lock()
latest_frame_jpg   = None          # 最新 JPEG bytes，MJPEG 流直接推送
latest_raw_frame   = None          # 最新原始摄像头帧（numpy BGR），手势线程复用
stream_ready       = False         # StreamDiffusion 初始化完成标志

# VRM 面具开关（默认 off，通过 /api/vrm_mask 切换）
vrm_mask_enabled   = False

# 运行时控制状态
inference_active   = False         # False = 暂停；点 Start 后才开始推理
model_loading      = False         # True 时正在热重载模型
reload_lock        = threading.Lock()
reload_request     = None          # 热重载请求 dict，inference_loop 检测并执行
current_config     = {             # 当前运行中的配置（供 /api/status 返回）
    "model":          os.path.basename(SD_MODEL_PATH),
    "lora":           "",
    "lora_scale":     0.8,
    "prompt":         PROMPT,
    "negative_prompt": NEGATIVE_PROMPT,
    "strength":       STRENGTH,
    "guidance_scale": GUIDANCE_SCALE,
}

# 手势控制状态
gesture_event      = None          # "up" | "down" | None，由手势线程写入
gesture_lock       = threading.Lock()

# CSV 日志（全局，供 inference_loop 和 _do_reload 共用）
_log_writer_global = None   # csv.writer，由 inference_loop 初始化后赋值
_log_t0_global     = None   # 起始时间戳
_log_event_pending = ""     # 下一帧写入的事件标签（由 _do_reload 设置）
gesture_last_time  = 0.0           # 上次触发时间，防抖用
gesture_switch_count = 0           # 本轮已切换次数，最多 4 次，Stop 后重置
GESTURE_MAX_SWITCHES = 4           # 每轮最多切换次数

# ─── StreamDiffusion 初始化 ───────────────────────────────────────────────────
def init_stream_diffusion():
    global stream_ready
    try:
        from streamdiffusion import StreamDiffusion
        from streamdiffusion.image_utils import postprocess_image
        from diffusers import StableDiffusionPipeline
        from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextConfig
        from safetensors.torch import load_file as load_sf
        import torch, json as _json
    except ImportError as e:
        print(f"[SD] Import error: {e}")
        return None, None

    print("[SD] Loading pipeline (fully offline)...")
    try:
        SD15_CONFIG = "H:/artproject/models/sd15_config"

        # 1. Tokenizer from local files
        tokenizer = CLIPTokenizer.from_pretrained(
            f"{SD15_CONFIG}/tokenizer", local_files_only=True
        )

        # 2. text_encoder: build from config.json + extract weights from safetensors
        with open(f"{SD15_CONFIG}/text_encoder/config.json") as f:
            te_cfg = _json.load(f)
        skip_keys = ("_name_or_path", "architectures", "transformers_version", "torch_dtype")
        clip_config = CLIPTextConfig(**{k: v for k, v in te_cfg.items() if k not in skip_keys})
        text_encoder = CLIPTextModel(clip_config).to(torch.float16)
        ckpt = load_sf(SD_MODEL_PATH)
        te_sd = {
            k.replace("cond_stage_model.transformer.", ""): v.to(torch.float16)
            for k, v in ckpt.items()
            if k.startswith("cond_stage_model.transformer.")
        }
        text_encoder.load_state_dict(te_sd, strict=False)
        print("[SD] text_encoder loaded from checkpoint")

        # 3. Full pipeline — no network calls
        pipe = StableDiffusionPipeline.from_single_file(
            SD_MODEL_PATH,
            original_config_file=f"{SD15_CONFIG}/v1-inference.yaml",
            torch_dtype=torch.float16,
            load_safety_checker=False,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            local_files_only=True,
        )
        pipe = pipe.to("cuda")
        pipe.enable_xformers_memory_efficient_attention()
        print("[SD] Pipeline on CUDA")

        # 4. StreamDiffusion wrapper
        stream = StreamDiffusion(
            pipe,
            t_index_list=T_INDEX_LIST,
            torch_dtype=torch.float16,
            cfg_type=CFG_TYPE,
            width=STREAM_WIDTH,
            height=STREAM_HEIGHT,
        )

        # 5. 相似帧过滤：跳过与上帧差异极小的帧，减少抖动，提升面部稳定性
        stream.enable_similar_image_filter(threshold=0.97, max_skip_frame=3)

        # 6. TAESD lightweight decoder (optional)
        taesd_file = os.path.join(TAESD_PATH, "diffusion_pytorch_model.safetensors")
        if os.path.exists(taesd_file):
            from diffusers import AutoencoderTiny
            stream.vae = AutoencoderTiny.from_pretrained(
                TAESD_PATH, torch_dtype=torch.float16
            ).to("cuda")
            print("[SD] TAESD loaded")
        else:
            print("[SD] No TAESD, using full VAE")

        # 8. Prepare prompts / timestep buffers  (F: fixed seed for temporal stability)
        stream.prepare(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=50,
            guidance_scale=GUIDANCE_SCALE,
            seed=42,
        )
        stream_ready = True
        print("[SD] StreamDiffusion ready!")
        return stream, postprocess_image
    except Exception as e:
        import traceback
        print(f"[SD] StreamDiffusion init failed: {e}")
        traceback.print_exc()
        return None, None


# ─── Fallback: 直接 diffusers img2img（无 StreamDiffusion 时） ─────────────────
def init_diffusers_fallback():
    print("[Fallback] Loading diffusers img2img pipeline...")
    try:
        import torch, json as _json
        from diffusers import StableDiffusionImg2ImgPipeline
        from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextConfig
        from safetensors.torch import load_file as load_sf

        SD15_CONFIG = "H:/artproject/models/sd15_config"
        tokenizer = CLIPTokenizer.from_pretrained(f"{SD15_CONFIG}/tokenizer", local_files_only=True)
        with open(f"{SD15_CONFIG}/text_encoder/config.json") as f:
            te_cfg = _json.load(f)
        skip_keys = ("_name_or_path", "architectures", "transformers_version", "torch_dtype")
        text_encoder = CLIPTextModel(CLIPTextConfig(**{k: v for k, v in te_cfg.items() if k not in skip_keys})).to(torch.float16)
        ckpt = load_sf(SD_MODEL_PATH)
        te_sd = {k.replace("cond_stage_model.transformer.", ""): v.to(torch.float16)
                 for k, v in ckpt.items() if k.startswith("cond_stage_model.transformer.")}
        text_encoder.load_state_dict(te_sd, strict=False)

        pipe = StableDiffusionImg2ImgPipeline.from_single_file(
            SD_MODEL_PATH,
            original_config_file=f"{SD15_CONFIG}/v1-inference.yaml",
            torch_dtype=torch.float16,
            load_safety_checker=False,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            local_files_only=True,
        ).to("cuda")
        pipe.enable_xformers_memory_efficient_attention()
        print("[Fallback] Diffusers pipeline ready")
        return pipe
    except Exception as e:
        print(f"[Fallback] Failed: {e}")
        return None


# ─── 热重载：切换模型 / LoRA / 参数 ───────────────────────────────────────────
def _do_reload(cfg, current_stream_ref, current_fallback_ref):
    """
    根据 cfg dict 重新初始化 StreamDiffusion pipeline。
    返回 (new_stream, new_postprocess, new_fallback)；失败时返回原来的引用。
    cfg keys: model_path, lora_path, lora_scale, prompt, negative_prompt,
              strength, guidance_scale
    """
    global stream_ready, model_loading, SD_MODEL_PATH, PROMPT, NEGATIVE_PROMPT
    global STRENGTH, GUIDANCE_SCALE, current_config, _log_event_pending

    model_loading = True
    _log_event_pending = "model_switch_start"
    stream_ready  = False
    print(f"[Reload] Starting reload: model={os.path.basename(cfg['model_path'])}"
          f" lora={os.path.basename(cfg['lora_path']) if cfg['lora_path'] else 'none'}")

    # ── 先释放旧 pipeline 的 VRAM，防止多次切换后 OOM ──────────────────────────
    try:
        import torch, gc
        if current_stream_ref is not None:
            # 释放 StreamDiffusion 内部持有的 pipe
            if hasattr(current_stream_ref, 'pipe') and current_stream_ref.pipe is not None:
                current_stream_ref.pipe.to("cpu")
                del current_stream_ref.pipe
            del current_stream_ref
        if current_fallback_ref is not None:
            current_fallback_ref.to("cpu")
            del current_fallback_ref
        gc.collect()
        torch.cuda.empty_cache()
        print("[Reload] VRAM released")
    except Exception as e:
        print(f"[Reload] VRAM release warning (non-fatal): {e}")

    # 更新全局配置变量供 init_stream_diffusion 使用
    SD_MODEL_PATH   = cfg["model_path"]
    PROMPT          = cfg["prompt"]
    NEGATIVE_PROMPT = cfg["negative_prompt"]
    STRENGTH        = cfg["strength"]
    GUIDANCE_SCALE  = cfg["guidance_scale"]

    try:
        from streamdiffusion import StreamDiffusion
        from streamdiffusion.image_utils import postprocess_image
        from diffusers import StableDiffusionPipeline
        from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextConfig
        from safetensors.torch import load_file as load_sf
        import torch, json as _json

        SD15_CONFIG = "H:/artproject/models/sd15_config"
        tokenizer = CLIPTokenizer.from_pretrained(f"{SD15_CONFIG}/tokenizer", local_files_only=True)
        with open(f"{SD15_CONFIG}/text_encoder/config.json") as f:
            te_cfg = _json.load(f)
        skip_keys = ("_name_or_path", "architectures", "transformers_version", "torch_dtype")
        clip_config = CLIPTextConfig(**{k: v for k, v in te_cfg.items() if k not in skip_keys})
        text_encoder = CLIPTextModel(clip_config).to(torch.float16)
        ckpt = load_sf(cfg["model_path"])
        te_sd = {k.replace("cond_stage_model.transformer.", ""): v.to(torch.float16)
                 for k, v in ckpt.items() if k.startswith("cond_stage_model.transformer.")}
        text_encoder.load_state_dict(te_sd, strict=False)

        pipe = StableDiffusionPipeline.from_single_file(
            cfg["model_path"],
            original_config_file=f"{SD15_CONFIG}/v1-inference.yaml",
            torch_dtype=torch.float16,
            load_safety_checker=False,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            local_files_only=True,
        ).to("cuda")
        pipe.enable_xformers_memory_efficient_attention()

        new_stream = StreamDiffusion(
            pipe, t_index_list=T_INDEX_LIST, torch_dtype=torch.float16,
            cfg_type=CFG_TYPE, width=STREAM_WIDTH, height=STREAM_HEIGHT,
        )

        # 用户 LoRA
        if cfg["lora_path"] and os.path.exists(cfg["lora_path"]):
            try:
                new_stream.load_lora(cfg["lora_path"])
                new_stream.fuse_lora(lora_scale=cfg["lora_scale"])
                print(f"[Reload] LoRA loaded: {os.path.basename(cfg['lora_path'])}")
            except Exception as e:
                print(f"[Reload] LoRA load failed: {e}")

        # TAESD（可选）
        taesd_file = os.path.join(TAESD_PATH, "diffusion_pytorch_model.safetensors")
        if os.path.exists(taesd_file):
            from diffusers import AutoencoderTiny
            new_stream.vae = AutoencoderTiny.from_pretrained(
                TAESD_PATH, torch_dtype=torch.float16
            ).to("cuda")

        new_stream.prepare(
            prompt=cfg["prompt"],
            negative_prompt=cfg["negative_prompt"],
            num_inference_steps=50,
            guidance_scale=cfg["guidance_scale"],
            seed=42,
        )

        # 更新 current_config
        current_config = {
            "model":          os.path.basename(cfg["model_path"]),
            "lora":           os.path.basename(cfg["lora_path"]) if cfg["lora_path"] else "",
            "lora_scale":     cfg["lora_scale"],
            "prompt":         cfg["prompt"],
            "negative_prompt": cfg["negative_prompt"],
            "strength":       cfg["strength"],
            "guidance_scale": cfg["guidance_scale"],
        }
        stream_ready  = True
        model_loading = False
        _log_event_pending = "model_switch_end"
        print("[Reload] Done.")
        return new_stream, postprocess_image, None

    except Exception as e:
        import traceback, gc, torch
        print(f"[Reload] Failed: {e}")
        traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
        model_loading = False
        stream_ready  = True
        # 回滚 SD_MODEL_PATH 和 current_config，避免手势下次还切到同一个失败模型
        SD_MODEL_PATH = current_config.get("model", os.path.basename(cfg["model_path"]))
        # current_config["model"] 保持不变（仍是上一个成功的模型名）
        print(f"[Reload] Load failed ({os.path.basename(cfg['model_path'])}), staying on {current_config.get('model')}.")
        return None, None, None


# ─── 手势控制线程 ─────────────────────────────────────────────────────────────
def _detect_gesture(hand_landmarks):
    """旧 solutions API 用（已废弃，保留占位）。"""
    return None


def _detect_gesture_tasks(lm):
    """
    mediapipe Tasks API 版：lm 是 NormalizedLandmark 的 list（无 .landmark 属性）。
    食指朝上（其余握拳）→ 'up'，食指朝下 → 'down'。
    """
    tip = lm[8]
    mcp = lm[5]
    middle_folded = lm[12].y > lm[10].y
    ring_folded   = lm[16].y > lm[14].y
    pinky_folded  = lm[20].y > lm[18].y

    THRESHOLD = 0.10
    dy = mcp.y - tip.y   # 正值 = 手指朝上（y 轴向下）
    if middle_folded and ring_folded and pinky_folded:
        if dy > THRESHOLD:
            return "up"
        if dy < -THRESHOLD:
            return "down"
    return None


def gesture_loop():
    """后台线程：消费 latest_raw_frame 检测手势，不重复开摄像头。"""
    global gesture_event, gesture_last_time
    import cv2

    TASK_FILE = "H:/streamproject2/models/hand_landmarker.task"
    if not os.path.exists(TASK_FILE):
        print(f"[Gesture] hand_landmarker.task not found at {TASK_FILE}, gesture disabled")
        return

    try:
        import mediapipe as mp
        BaseOptions           = mp.tasks.BaseOptions
        HandLandmarker        = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode           = mp.tasks.vision.RunningMode
        MpImage               = mp.Image
        MpImageFormat         = mp.ImageFormat
    except Exception as e:
        print(f"[Gesture] mediapipe Tasks API init failed: {e}")
        return

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=TASK_FILE),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    DEBOUNCE = 8.0   # 模型加载需要10+秒，debounce要足够长防止重复触发
    last_frame_id = None   # 防止对同一帧重复检测

    # 等待推理线程先把摄像头打开并写入第一帧
    print("[Gesture] Waiting for camera frame...")
    for _ in range(100):
        if latest_raw_frame is not None:
            break
        time.sleep(0.1)
    else:
        print("[Gesture] Timed out waiting for camera frame, gesture disabled")
        return

    print("[Gesture] Hand gesture control started (point up=next model, down=prev model)")

    with HandLandmarker.create_from_options(options) as detector:
        while True:
            frame = latest_raw_frame        # 读取推理线程共享的原始帧
            if frame is None or id(frame) == last_frame_id:
                time.sleep(0.05)
                continue
            last_frame_id = id(frame)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = MpImage(image_format=MpImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                g = _detect_gesture_tasks(lm)
                if g is not None:
                    now = time.time()
                    with gesture_lock:
                        if now - gesture_last_time > DEBOUNCE:
                            gesture_event     = g
                            gesture_last_time = now
                            print(f"[Gesture] Detected: {g}")

            time.sleep(0.05)   # ~20fps


# ─── 摄像头 + 推理主循环 ──────────────────────────────────────────────────────
def _try_init_facemesh():
    """FaceMesh for face-region masking. Disabled: mediapipe 0.10.x removed solutions API."""
    print("[Stability] FaceMesh disabled (mediapipe 0.10.x requires .task files)")
    return None


def _get_face_bbox(facemesh, rgb_np):
    """Return (x1,y1,x2,y2) of face bounding box, or None if not detected."""
    try:
        import mediapipe as mp
        results = facemesh.process(rgb_np)
        if not results.multi_face_landmarks:
            return None
        lm = results.multi_face_landmarks[0].landmark
        h, w = rgb_np.shape[:2]
        xs = [l.x * w for l in lm]
        ys = [l.y * h for l in lm]
        pad = 20
        return (max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
                min(w, int(max(xs)) + pad), min(h, int(max(ys)) + pad))
    except Exception:
        return None


def inference_loop():
    global latest_frame_jpg, reload_request, stream_ready
    global gesture_event, latest_raw_frame, gesture_switch_count

    # 打开摄像头 — 优先使用 CAMERA_INDEX，失败时回退扫描
    cap = None
    scan_order = [CAMERA_INDEX] + [i for i in range(4) if i != CAMERA_INDEX]
    for idx in scan_order:
        for backend in [cv2.CAP_MSMF, cv2.CAP_DSHOW, None]:
            c = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
            if c.isOpened():
                ret, test_frame = c.read()
                if ret and test_frame is not None:
                    cap = c
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    bname = {cv2.CAP_MSMF: 'MSMF', cv2.CAP_DSHOW: 'DSHOW'}.get(backend, 'default')
                    print(f"[Camera] Opened index={idx} backend={bname}")
                    break
                c.release()
        if cap:
            break

    use_test_image = cap is None
    if use_test_image:
        print("[Camera] No camera found — using static test image (connect camera & restart)")
        import numpy as _np
        test_arr = _np.zeros((480, 640, 3), dtype=_np.uint8)
        test_arr[:, :, 2] = _np.linspace(0, 255, 640, dtype=_np.uint8)
        test_arr[:, :, 1] = _np.linspace(0, 128, 480, dtype=_np.uint8).reshape(-1, 1)
        test_bgr = test_arr

    # 初始加载模型
    stream, postprocess = init_stream_diffusion()
    pipe_fallback = None
    if stream is None:
        pipe_fallback = init_diffusers_fallback()
    # 无论成功与否都解锁 UI
    if not stream_ready:
        stream_ready = True  # global 已在函数顶部声明

    import torch
    import csv as _csv
    global _log_writer_global, _log_t0_global

    # ── CSV 数据记录（用于毕业论文图表）──────────────────────────────────────
    _log_path   = "H:/streamproject2/frame_log.csv"
    _log_file   = open(_log_path, "w", newline="", encoding="utf-8")
    _log_writer = _csv.writer(_log_file)
    _log_writer.writerow(["t", "frame_diff", "smoothed", "fps", "event"])
    _log_t0     = time.time()
    _log_writer_global = _log_writer
    _log_t0_global     = _log_t0
    _log_prev   = None
    _log_frame  = 0
    _log_last_t = _log_t0
    print(f"[Log] CSV logging started → {_log_path}")

    # ── 稳定性：输出端时域混合（方案A）────────────────────────────────────────
    # 输入永远是纯摄像头帧，输出做轻混合：15% 上帧 + 85% 当前帧
    # 效果：画面跟随摄像头，帧间平滑不抖动，不会锁死或漂移
    TEMPORAL_ALPHA = 0.2   # 上一帧保留比例，调大更平滑但响应变慢
    prev_output_np = None

    # C: MediaPipe FaceMesh 面部 mask（可选）
    FACE_STRENGTH  = 0.45
    facemesh = _try_init_facemesh()

    while True:
        # ── 热重载检测 ────────────────────────────────────────────────────────
        with reload_lock:
            pending = reload_request
            if pending is not None:
                reload_request = None
        if pending is not None:
            old_stream = stream
            stream, postprocess, pipe_fallback = _do_reload(pending, stream, pipe_fallback)
            prev_output_np = None
            if stream is None and old_stream is not None:
                # 加载失败：退还一次手势次数，让用户可以尝试切其他模型
                if gesture_switch_count > 0:
                    gesture_switch_count -= 1
                    print(f"[Gesture] 加载失败，退还一次次数，剩余 {GESTURE_MAX_SWITCHES - gesture_switch_count} 次")

        # ── 手势事件检测：手指向上=下一个模型，向下=上一个模型 ─────────────────
        if not model_loading and stream_ready:
            with gesture_lock:
                g = gesture_event
                if g is not None:
                    gesture_event = None   # 只在可以执行时才消费
            if g is not None:
                if gesture_switch_count >= GESTURE_MAX_SWITCHES:
                    print(f"[Gesture] 本轮已切换 {GESTURE_MAX_SWITCHES} 次，手势锁定。请点击 Stop 解锁。")
                else:
                    model_files = sorted([
                        f for f in os.listdir(MODELS_DIR)
                        if f.endswith(".safetensors") and f not in SKIP_MODELS
                    ]) if os.path.isdir(MODELS_DIR) else []
                    if len(model_files) > 1:
                        cur = current_config.get("model", "")
                        idx_cur = model_files.index(cur) if cur in model_files else 0
                        if g == "up":
                            idx_new = (idx_cur + 1) % len(model_files)
                        else:
                            idx_new = (idx_cur - 1) % len(model_files)
                        new_model = model_files[idx_new]
                        lora_file = current_config.get("lora", "")
                        lora_path = os.path.join(LORAS_DIR, lora_file) if lora_file and lora_file != "(none)" else ""
                        with reload_lock:
                            reload_request = {
                                "model_path":      os.path.join(MODELS_DIR, new_model),
                                "lora_path":       lora_path,
                                "lora_scale":      current_config.get("lora_scale", 0.8),
                                "prompt":          current_config.get("prompt", PROMPT),
                                "negative_prompt": current_config.get("negative_prompt", NEGATIVE_PROMPT),
                                "strength":        current_config.get("strength", STRENGTH),
                                "guidance_scale":  current_config.get("guidance_scale", GUIDANCE_SCALE),
                            }
                        gesture_switch_count += 1
                        remaining = GESTURE_MAX_SWITCHES - gesture_switch_count
                        print(f"[Gesture] Switching model: {cur} → {new_model} (本轮剩余次数: {remaining})")

        # ── 读取摄像头帧 ──────────────────────────────────────────────────────
        if use_test_image:
            frame = test_bgr
            time.sleep(0.05)
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

        # 共享原始帧给手势线程（不加锁，numpy赋值是原子性的，最坏丢一帧无影响）
        latest_raw_frame = frame

        # ── 暂停推理：直接输出原始摄像头帧 ───────────────────────────────────
        if not inference_active:
            out_frame = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
            _, jpg = cv2.imencode(".jpg", out_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            with latest_frame_lock:
                latest_frame_jpg = jpg.tobytes()
            time.sleep(0.03)
            continue

        # ── 推理 ─────────────────────────────────────────────────────────────
        img_bgr = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)  # 输入始终是纯摄像头帧

        # ── VRM 面具：将3D模型渲染图叠加到摄像头帧上作为 SD 输入 ──────────────
        if vrm_mask_enabled and VRM_AVAILABLE and _vrm_renderer is not None:
            vrm_ref = _vrm_renderer.get_reference_pil()
            if vrm_ref is not None:
                # 将 VRM 渲染图（512×512）resize 到处理分辨率后半透明叠加
                vrm_np  = np.array(vrm_ref.resize((STREAM_WIDTH, STREAM_HEIGHT), Image.LANCZOS), dtype=np.float32)
                cam_np  = np.array(pil_img, dtype=np.float32)
                # 用 VRM 渲染的非黑色区域（面部区域）盖住摄像头帧
                # 黑色背景 alpha = 0，面部区域 alpha = VRM_BLEND
                VRM_BLEND = 1.0    # 完全使用模型外观，遮盖真人脸部
                mask = (vrm_np.sum(axis=2) > 30).astype(np.float32)[:, :, np.newaxis]
                blended = cam_np * (1 - mask * VRM_BLEND) + vrm_np * (mask * VRM_BLEND)
                pil_img = Image.fromarray(blended.clip(0, 255).astype(np.uint8))

        try:
            if stream is not None:
                # C: 面部 mask（若 FaceMesh 可用）
                face_bbox = _get_face_bbox(facemesh, img_rgb) if facemesh else None

                if face_bbox is not None:
                    output_bg = stream(x=pil_img)
                    result_bg = postprocess(output_bg)
                    if isinstance(result_bg, list):
                        result_bg = result_bg[0]
                    bg_np = np.array(result_bg)

                    x1, y1, x2, y2 = face_bbox
                    face_crop = pil_img.crop((x1, y1, x2, y2)).resize(
                        (STREAM_WIDTH, STREAM_HEIGHT), Image.LANCZOS
                    )
                    output_face = stream(x=face_crop)
                    result_face = postprocess(output_face)
                    if isinstance(result_face, list):
                        result_face = result_face[0]
                    face_np = np.array(result_face.resize((x2 - x1, y2 - y1), Image.LANCZOS))
                    result_np = bg_np.copy()
                    result_np[y1:y2, x1:x2] = face_np
                    result_pil = Image.fromarray(result_np)
                else:
                    output = stream(x=pil_img)
                    result_pil = postprocess(output)
                    if isinstance(result_pil, list):
                        result_pil = result_pil[0]

            elif pipe_fallback is not None:
                with torch.autocast("cuda"):
                    result = pipe_fallback(
                        prompt=PROMPT,
                        negative_prompt=NEGATIVE_PROMPT,
                        image=pil_img,
                        strength=STRENGTH,
                        num_inference_steps=4,
                        guidance_scale=1.5,
                    )
                result_pil = result.images[0]
            else:
                result_pil = pil_img

            if result_pil.size != (OUTPUT_WIDTH, OUTPUT_HEIGHT):
                result_pil = result_pil.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.LANCZOS)

            # 输出端时域混合：85% 当前帧 + 15% 上一帧，平滑帧间抖动
            cur_np = np.array(result_pil, dtype=np.float32)
            if prev_output_np is not None:
                blended_np = (1.0 - TEMPORAL_ALPHA) * cur_np + TEMPORAL_ALPHA * prev_output_np.astype(np.float32)
                blended_np = blended_np.clip(0, 255).astype(np.uint8)
            else:
                blended_np = cur_np.astype(np.uint8)
            prev_output_np = blended_np
            result_pil = Image.fromarray(blended_np)

            # ── 记录一行 CSV ──────────────────────────────────────────────────
            try:
                global _log_event_pending
                _now    = time.time()
                _t      = round(_now - _log_t0, 3)
                _fps    = round(1.0 / max(_now - _log_last_t, 1e-6), 2)
                _log_last_t = _now
                _log_frame += 1
                _diff = 0.0
                if _log_prev is not None:
                    _diff = round(float(np.mean(np.abs(cur_np - _log_prev.astype(np.float32)))), 4)
                _log_prev = blended_np.copy()
                _smoothed = 1 if TEMPORAL_ALPHA > 0 else 0
                _ev = _log_event_pending
                _log_event_pending = ""
                _log_writer.writerow([_t, _diff, _smoothed, _fps, _ev])
                if _log_frame % 100 == 0:
                    _log_file.flush()
            except Exception:
                pass

            buf = io.BytesIO()
            result_pil.save(buf, format="JPEG", quality=85)
            with latest_frame_lock:
                latest_frame_jpg = buf.getvalue()

        except Exception as e:
            print(f"[Inference] Error: {e}")
            _, jpg = cv2.imencode(".jpg", cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT)))
            with latest_frame_lock:
                latest_frame_jpg = jpg.tobytes()

    cap.release()


# ─── Flask 路由 ───────────────────────────────────────────────────────────────
CONTROL_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>StreamProject</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#111;color:#ddd;font-family:monospace;font-size:13px;display:flex;
     flex-direction:column;height:100vh;overflow:hidden}
h1{text-align:center;padding:8px 0;font-size:15px;color:#aef;border-bottom:1px solid #333;flex-shrink:0}
#main{display:flex;flex:1;overflow:hidden}
/* ── 左：视频区 ── */
#left{display:flex;flex-direction:column;flex:1 1 auto;padding:8px;gap:6px;min-width:0}
#feed-wrap{width:100%;aspect-ratio:4/3;background:#000;border:2px solid #444;overflow:hidden;display:flex;align-items:center;justify-content:center}
#feed{width:100%;height:100%;object-fit:contain;display:block}
#statusbar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
#statustext{flex:1;color:#8f8;font-size:12px}
.btn{padding:5px 16px;border:none;border-radius:4px;cursor:pointer;font-family:monospace;font-size:13px;font-weight:bold}
#btnStop{background:#c44;color:#fff}
#btnStart{background:#4a4;color:#fff}
#btnStop:disabled,#btnStart:disabled{opacity:.4;cursor:default}
#btnVRM{background:#445;color:#adf;border:1px solid #667}
#btnVRM.on{background:#364;color:#afa;border-color:#5a7}
#btnVRM:disabled{opacity:.4;cursor:default}
/* ── 右：控制面板 ── */
#right{width:290px;flex-shrink:0;border-left:1px solid #333;padding:10px;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.section{border:1px solid #333;border-radius:5px;padding:8px}
.section-title{color:#aef;font-size:12px;font-weight:bold;margin-bottom:6px;letter-spacing:.5px}
label{display:block;color:#aaa;font-size:11px;margin-bottom:2px}
select,textarea{width:100%;background:#1e1e1e;color:#ddd;border:1px solid #444;border-radius:3px;padding:4px 6px;font-family:monospace;font-size:12px}
textarea{resize:vertical;min-height:52px}
.row{display:flex;align-items:center;gap:6px}
.row input[type=range]{flex:1}
.row span{width:38px;text-align:right;color:#8f8;font-size:12px}
#btnApply{width:100%;padding:7px;background:#336;color:#aef;border:1px solid #55a;border-radius:4px;cursor:pointer;font-family:monospace;font-size:13px;font-weight:bold}
#btnApply:hover{background:#447}
#applyStatus{font-size:11px;color:#fa8;text-align:center;min-height:14px}
#loadingBar{display:none;text-align:center;color:#fa8;animation:blink 1s infinite}
@keyframes blink{50%{opacity:.3}}
</style>
</head>
<body>
<h1>StreamProject — Live Style Transfer</h1>
<div id="main">
  <!-- ── 左：视频 + 控制按钮 ── -->
  <div id="left">
    <div id="feed-wrap">
      <img src="/video_stream" id="feed">
    </div>
    <div id="statusbar">
      <button class="btn" id="btnStop"  onclick="setActive(false)">⏹ 停止</button>
      <button class="btn" id="btnStart" onclick="setActive(true)" disabled>▶ 启动</button>
      <button class="btn" id="btnVRM"   onclick="toggleVRM()">🎭 面具 OFF</button>
      <span id="statustext">连接中...</span>
      <div id="loadingBar">⏳ 模型加载中，请稍候...</div>
    </div>
  </div>

  <!-- ── 右：参数面板 ── -->
  <div id="right">
    <!-- 模型 -->
    <div class="section">
      <div class="section-title">MODEL</div>
      <label>Checkpoint (.safetensors)</label>
      <select id="selModel"></select>
      <br>
      <label style="margin-top:6px">LoRA</label>
      <select id="selLora"></select>
      <label style="margin-top:4px">LoRA Weight</label>
      <div class="row">
        <input type="range" id="sldLora" min="0" max="1.5" step="0.05" value="0.8"
               oninput="document.getElementById('valLora').textContent=parseFloat(this.value).toFixed(2)">
        <span id="valLora">0.80</span>
      </div>
    </div>

    <!-- 提示词 -->
    <div class="section">
      <div class="section-title">PROMPT</div>
      <label>Positive</label>
      <textarea id="txtPrompt" rows="3"></textarea>
      <label style="margin-top:4px">Negative</label>
      <textarea id="txtNeg" rows="2"></textarea>
    </div>

    <!-- 参数 -->
    <div class="section">
      <div class="section-title">PARAMETERS</div>
      <label>Strength (img2img denoise)
        <span style="float:right;color:#8f8" id="valStrength">0.70</span>
      </label>
      <input type="range" style="width:100%" id="sldStrength" min="0.3" max="1.0" step="0.05" value="0.7"
             oninput="document.getElementById('valStrength').textContent=parseFloat(this.value).toFixed(2)">
      <label style="margin-top:6px">Guidance Scale
        <span style="float:right;color:#8f8" id="valCFG">1.20</span>
      </label>
      <input type="range" style="width:100%" id="sldCFG" min="1.0" max="3.0" step="0.1" value="1.2"
             oninput="document.getElementById('valCFG').textContent=parseFloat(this.value).toFixed(2)">
    </div>

    <button id="btnApply" onclick="applyConfig()">⚡ Apply</button>
    <div id="applyStatus"></div>
  </div>
</div>

<script>
// ── 初始化：拉取模型列表 + 当前配置 ──────────────────────────────────────────
async function init() {
  const [sm, sl, ss] = await Promise.all([
    fetch('/api/models').then(r=>r.json()),
    fetch('/api/loras').then(r=>r.json()),
    fetch('/api/status').then(r=>r.json()),
  ]);

  const mSel = document.getElementById('selModel');
  sm.models.forEach(m => {
    const o = new Option(m, m);
    if (m === ss.config.model) o.selected = true;
    mSel.add(o);
  });

  const lSel = document.getElementById('selLora');
  sl.loras.forEach(l => {
    const o = new Option(l, l);
    if (l === (ss.config.lora || '(none)')) o.selected = true;
    lSel.add(o);
  });

  document.getElementById('txtPrompt').value  = ss.config.prompt          || '';
  document.getElementById('txtNeg').value     = ss.config.negative_prompt || '';
  document.getElementById('sldStrength').value = ss.config.strength       || 0.7;
  document.getElementById('valStrength').textContent = (ss.config.strength||0.7).toFixed(2);
  document.getElementById('sldCFG').value     = ss.config.guidance_scale  || 1.2;
  document.getElementById('valCFG').textContent = (ss.config.guidance_scale||1.2).toFixed(2);
  document.getElementById('sldLora').value    = ss.config.lora_scale      || 0.8;
  document.getElementById('valLora').textContent = (ss.config.lora_scale||0.8).toFixed(2);

  updateButtons(ss.inference_active, ss.loading, ss.stream_ready);
}

// ── 状态轮询 ──────────────────────────────────────────────────────────────────
setInterval(async ()=>{
  try {
    const d = await fetch('/api/status').then(r=>r.json());
    const vrmTag     = d.vrm_mask      ? ' | 🎭 面具ON' : '';
    const gestureTag = d.gesture_active ? ' | ✋ 手势' : '';
    const remaining = d.gesture_remaining;
    const gestureLimitTag = (remaining === 0) ? ' | ✋ 手势已锁(按Stop解锁)' : ` | ✋ 剩余${remaining}次`;
    const modelTag   = d.loading ? (' → ' + (d.config.model || '')) : '';
    const mode = d.loading        ? '⏳ 切换模型中' + modelTag
               : !d.stream_ready  ? '🔧 初始化中，请稍候...'
               : !d.inference_active ? '⏸ 已暂停（原始摄像头）'
               : '🎨 StreamDiffusion Live';
    document.getElementById('statustext').textContent = mode + ' | fps: ' + d.fps + vrmTag + gestureLimitTag;
    document.getElementById('loadingBar').style.display = d.loading ? 'block' : 'none';
    updateButtons(d.inference_active, d.loading, d.stream_ready, d.vrm_mask, d.vrm_available);
  } catch(e){}
}, 1000);

function updateButtons(active, loading, ready, vrmOn, vrmAvail) {
  const notReady = !ready || loading;
  document.getElementById('btnStop').disabled  = !active;           // Stop 只看推理是否在跑，不受 ready 影响
  document.getElementById('btnStart').disabled =  active || notReady;
  document.getElementById('btnApply').disabled =            notReady;
  const vrmBtn = document.getElementById('btnVRM');
  vrmBtn.disabled = !vrmAvail;
  if (vrmOn) {
    vrmBtn.textContent = '🎭 面具 ON';
    vrmBtn.classList.add('on');
  } else {
    vrmBtn.textContent = '🎭 面具 OFF';
    vrmBtn.classList.remove('on');
  }
}

// ── VRM 面具开关 ──────────────────────────────────────────────────────────────
let _vrmOn = false;
async function toggleVRM() {
  _vrmOn = !_vrmOn;
  const btn = document.getElementById('btnVRM');
  btn.disabled = true;
  btn.textContent = '🎭 切换中...';
  try {
    const r = await fetch('/api/vrm_mask', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({enabled: _vrmOn})
    });
    const d = await r.json();
    if (!d.ok) {
      _vrmOn = !_vrmOn;  // 回滚
      alert('VRM 开启失败: ' + (d.error || 'unknown error'));
    }
  } catch(e) {
    _vrmOn = !_vrmOn;
  }
  btn.disabled = false;
}

// ── 启动 / 停止 ───────────────────────────────────────────────────────────────
async function setActive(on) {
  await fetch(on ? '/api/start' : '/api/stop', {method:'POST'});
}

// ── Apply ─────────────────────────────────────────────────────────────────────
async function applyConfig() {
  const body = {
    model:          document.getElementById('selModel').value,
    lora:           document.getElementById('selLora').value,
    lora_scale:     parseFloat(document.getElementById('sldLora').value),
    prompt:         document.getElementById('txtPrompt').value,
    negative_prompt:document.getElementById('txtNeg').value,
    strength:       parseFloat(document.getElementById('sldStrength').value),
    guidance_scale: parseFloat(document.getElementById('sldCFG').value),
  };
  const r = await fetch('/api/reload', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body)
  });
  const d = await r.json();
  const el = document.getElementById('applyStatus');
  if (d.ok) {
    el.textContent = '✓ 已提交，模型加载中...';
    el.style.color = '#8f8';
  } else {
    el.textContent = '✗ ' + (d.error || 'Error');
    el.style.color = '#f88';
  }
  setTimeout(()=>{ el.textContent=''; }, 5000);
}

init();
</script>
</body>
</html>"""

DISPLAY_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>StreamProject Display</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#000; width:100vw; height:100vh; overflow:hidden; }
/* 4:3 容器：始终撑满视口，黑边在左右或上下 */
#container {
  position: absolute;
  top: 50%; left: 50%;
  transform: translate(-50%, -50%);
  /* 以高度为基准计算 4:3 宽度；若算出的宽超出视口则改以宽为基准 */
  width:  min(100vw, calc(100vh * 4 / 3));
  height: min(100vh, calc(100vw * 3 / 4));
  background: #000;
}
#container img {
  width: 100%; height: 100%;
  object-fit: contain;   /* 保持原始宽高比，多余部分填黑 */
  display: block;
}
</style>
</head>
<body>
<div id="container">
  <img src="/video_stream">
</div>
</body>
</html>"""

fps_counter = {"count": 0, "fps": 0.0, "last": time.time()}

def generate_mjpeg():
    global fps_counter
    while True:
        with latest_frame_lock:
            jpg = latest_frame_jpg
        if jpg is None:
            time.sleep(0.02)
            continue
        # fps 计数
        fps_counter["count"] += 1
        now = time.time()
        if now - fps_counter["last"] >= 1.0:
            fps_counter["fps"] = fps_counter["count"] / (now - fps_counter["last"])
            fps_counter["count"] = 0
            fps_counter["last"] = now

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        time.sleep(0.01)  # ~100fps 上限，实际受推理速度限制

@app.route("/")
def index():
    return render_template_string(CONTROL_PAGE)

@app.route("/display")
def display():
    return render_template_string(DISPLAY_PAGE)

@app.route("/video_stream")
def video_stream():
    return Response(generate_mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/status")
def api_status():
    from flask import jsonify
    with gesture_lock:
        g_last = gesture_last_time
    return jsonify({
        "fps":              round(fps_counter["fps"], 1),
        "stream_ready":     stream_ready,
        "inference_active": inference_active,
        "loading":          model_loading,
        "config":           current_config,
        "vrm_mask":         vrm_mask_enabled,
        "vrm_available":    VRM_AVAILABLE,
        "gesture_active":   (time.time() - g_last) < 4.0,
        "gesture_remaining": max(0, GESTURE_MAX_SWITCHES - gesture_switch_count),
    })


@app.route("/api/start", methods=["POST"])
def api_start():
    from flask import jsonify
    global inference_active
    inference_active = True
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    from flask import jsonify
    global inference_active, gesture_switch_count
    inference_active = False
    gesture_switch_count = 0   # 重置手势切换计数，解锁下一轮
    print("[Gesture] 计数器已重置，下一轮可再切换 4 次")
    return jsonify({"ok": True})


@app.route("/api/models")
def api_models():
    from flask import jsonify
    models = []
    if os.path.isdir(MODELS_DIR):
        for f in sorted(os.listdir(MODELS_DIR)):
            if f.endswith(".safetensors") and f not in SKIP_MODELS:
                models.append(f)
    return jsonify({"models": models})


@app.route("/api/loras")
def api_loras():
    from flask import jsonify
    loras = ["(none)"]
    if os.path.isdir(LORAS_DIR):
        for f in sorted(os.listdir(LORAS_DIR)):
            if f.endswith(".safetensors"):
                loras.append(f)
    return jsonify({"loras": loras})


@app.route("/api/reload", methods=["POST"])
def api_reload():
    from flask import request, jsonify
    global reload_request
    data = request.get_json(force=True) or {}

    model_file = data.get("model", current_config["model"])
    model_path = os.path.join(MODELS_DIR, model_file)
    if not os.path.exists(model_path):
        return jsonify({"ok": False, "error": f"Model not found: {model_file}"}), 400

    lora_file  = data.get("lora", "")
    lora_path  = os.path.join(LORAS_DIR, lora_file) if lora_file and lora_file != "(none)" else ""

    cfg = {
        "model_path":      model_path,
        "lora_path":       lora_path,
        "lora_scale":      float(data.get("lora_scale",     current_config["lora_scale"])),
        "prompt":          data.get("prompt",         current_config["prompt"]),
        "negative_prompt": data.get("negative_prompt", current_config["negative_prompt"]),
        "strength":        float(data.get("strength",      current_config["strength"])),
        "guidance_scale":  float(data.get("guidance_scale", current_config["guidance_scale"])),
    }
    with reload_lock:
        reload_request = cfg
    return jsonify({"ok": True})

@app.route("/api/vrm_mask", methods=["POST"])
def api_vrm_mask():
    """开关 VRM 3D 面具功能。body: {"enabled": true/false}"""
    from flask import request, jsonify
    global vrm_mask_enabled, _vrm_renderer
    if not VRM_AVAILABLE:
        return jsonify({"ok": False, "error": "VRM module not available"}), 400

    data    = request.get_json(force=True) or {}
    enabled = bool(data.get("enabled", False))
    vrm_mask_enabled = enabled

    if enabled and _vrm_renderer is None:
        # 第一次启用时初始化渲染器
        try:
            _vrm_renderer = VRMFaceRenderer(VRM_MODEL_PATH, width=STREAM_WIDTH, height=STREAM_HEIGHT)
            _vrm_renderer.start()
            print("[VRM] Renderer started on demand")
        except Exception as e:
            vrm_mask_enabled = False
            return jsonify({"ok": False, "error": str(e)}), 500
    elif not enabled and _vrm_renderer is not None:
        _vrm_renderer.stop()
        _vrm_renderer = None
        print("[VRM] Renderer stopped")

    return jsonify({"ok": True, "enabled": vrm_mask_enabled})


# ─── 启动 ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("StreamProject starting...")
    print(f"  PC browser:  http://localhost:{FLASK_PORT}")
    print(f"  iPad Safari: http://<your-local-ip>:{FLASK_PORT}/display")
    print("=" * 60)

    # 推理线程
    t_infer = threading.Thread(target=inference_loop, daemon=True)
    t_infer.start()

    # 手势控制线程
    t_gesture = threading.Thread(target=gesture_loop, daemon=True)
    t_gesture.start()

    # Flask
    app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True)

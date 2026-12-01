import os
import sys
import math
import time
import random
import pygame
import numpy as np
from PIL import Image, ImageDraw

# =========================================================
# INITIALIZATION & RESIZABLE HIGH-FPS DISPLAY SETTINGS
# 初始化与可调整窗口的高帧率显示设置
# =========================================================
pygame.init()
WIDTH, HEIGHT = 1250, 900
screen = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.RESIZABLE | pygame.DOUBLEBUF
)
pygame.display.set_caption("Worm's Garden Adventure 3D - GEIAL31L-B2a")
clock = pygame.time.Clock()
FPS = 60

# Quality presets (internal vertical resolution targets; width adapts to window aspect ratio)
# 画质预设（内部垂直分辨率目标；宽度根据窗口宽高比自动适配）
QUALITY_PRESETS = [
    ("FAST", 280),
    ("BALANCED", 340),
    ("HIGH", 540),
    ("NATIVE", None),
]
quality_idx = 1  # Default BALANCED (472x340 at 1250x900 -> smooth high FPS in pure NumPy)
                 # 默认使用 BALANCED 平衡画质（1250x900 窗口下为 472x340 -> 纯 NumPy 软件光栅化下保持高帧率流畅运行）

RENDER_W, RENDER_H = 472, 340
render_surface = pygame.Surface((RENDER_W, RENDER_H))
XS_GRID = np.arange(RENDER_W, dtype=np.float32) + 0.5
YS_GRID = np.arange(RENDER_H, dtype=np.float32) + 0.5
FRAME_COLOR_BUF = np.empty((RENDER_H, RENDER_W, 3), dtype=np.uint8)
FRAME_Z_BUF = np.empty((RENDER_H, RENDER_W), dtype=np.float32)

def compute_buffer_size(win_w, win_h, preset_index):
    win_w = max(320, int(win_w))
    win_h = max(240, int(win_h))
    _, target_h = QUALITY_PRESETS[preset_index]
    if target_h is None:
        return win_w, win_h
    target_h = min(1200, max(160, int(target_h)))
    target_w = max(200, int(round(win_w * target_h / win_h)))
    return target_w, target_h

def update_render_buffers(new_w, new_h):
    global RENDER_W, RENDER_H, render_surface, XS_GRID, YS_GRID, FRAME_COLOR_BUF, FRAME_Z_BUF
    if (new_w, new_h) == (RENDER_W, RENDER_H):
        return
    RENDER_W, RENDER_H = new_w, new_h
    render_surface = pygame.Surface((RENDER_W, RENDER_H))
    XS_GRID = np.arange(RENDER_W, dtype=np.float32) + 0.5
    YS_GRID = np.arange(RENDER_H, dtype=np.float32) + 0.5
    FRAME_COLOR_BUF = np.empty((RENDER_H, RENDER_W, 3), dtype=np.uint8)
    FRAME_Z_BUF = np.empty((RENDER_H, RENDER_W), dtype=np.float32)

# Live Orthographic 3D Minimap resolution (includes east Finish Sanctuary)
# 实时正交 3D 小地图分辨率（包含东侧终点小圣殿区域）
MINI_W, MINI_H = 248, 150
MINI_DISPLAY_W, MINI_DISPLAY_H = 248, 150
mini_surface = pygame.Surface((MINI_W, MINI_H))
MINI_XS_GRID = np.arange(MINI_W, dtype=np.float32) + 0.5
MINI_YS_GRID = np.arange(MINI_H, dtype=np.float32) + 0.5
cached_mini_scaled = None
mini_frame_counter = 0

# Clipping, Texture & Lighting constants
# 视锥近/远裁剪平面、纹理贴图尺寸与平行光光照常量
NEAR_PLANE = 5.0
FAR_PLANE_PERSP = 520.0
FAR_PLANE_OVERHEAD = 680.0
FAR_PLANE_CENTER = 1150.0
FAR_PLANE_ORTHO = 1400.0
SHADE_LEVELS = 16
TEX_SIZE = 32
TEX_MASK = TEX_SIZE - 1

LIGHT_DIR = np.array([0.42, 0.82, 0.38], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

# Colors
# 基础颜色常量定义
WHITE = (255, 255, 255)
GOLD = (255, 195, 30)
SKY_COLOR = np.array([128, 192, 235], dtype=np.uint8)
SKY_COLOR_INT = SKY_COLOR.astype(np.int32)

FIREWORK_COLORS = [
    (40, 140, 255),
    (255, 80, 150),
    (170, 70, 255),
    (255, 215, 50),
]

# =========================================================
# SAFE FONT LOADER (Avoids Windows SysFont registry crash)
# 安全字体加载器（直接读取系统字体路径，避免 Windows 下 SysFont 扫描注册表崩溃）
# =========================================================
def get_safe_font(size, bold=False):
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf"]
        if bold else
        [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return pygame.font.Font(path, size)
            except Exception:
                pass
    return pygame.font.Font(None, size)

font = get_safe_font(21, bold=True)
small_font = get_safe_font(16, bold=False)

# =========================================================
# GAMEPLAY CONSTANTS (1 cell = 50 world units; scaled equivalents documented)
# 游戏核心物理与玩法常量（1 个迷宫格 = 50 世界单位；所有尺寸与速度均按此比例换算）
# =========================================================
BALL_RADIUS = 11.0
BALL_DIAMETER = BALL_RADIUS * 2.0
BALL_SPEED = 230.0

# Explicit Euler vertical physics jump (Section 11.3)
# 显式欧拉法垂直跳跃物理参数（对应实验报告第 11.3 节）
GROUND_Y = 8.5
JUMP_COOLDOWN = 0.45
JUMP_BUFFER_TIME = 0.14
GRAVITY = 560.0        # Snappy gravity arc so jumps feel responsive without floating
                       # 紧凑的重力加速度，使跳跃抛物线干脆利落、不会发飘
JUMP_VELOCITY = 225.0  # Max rise ~45.2 units, flight ~0.80s (clears birds reliably)
                       # 初始起跳速度（最大高度约 45.2 单位，滞空约 0.80 秒，可稳定越过巡逻乌鸦）
jump_y_offset = 0.0
vertical_vel = 0.0
jump_cooldown = 0.0
jump_buffer = 0.0

WATER_HOLE_COUNT = 9
WATER_HOLE_RADIUS = 13.0
water_holes = []
water_hole_cells = set()

ENEMY_RADIUS = 6.8     # Tightened core torso radius (excludes decorative wingtips/beak)
                       # 收紧的乌鸦核心躯干碰撞半径（不包含装饰性的翼尖与鸟喙，避免擦边误判）
ENEMY_SPEED = 75.0
ENEMY_FLIGHT_Y = 15.5
CROW_STUN_DURATION = 4.5

COLS = 23
ROWS = 15
CELL = 50.0
WALL_THICKNESS = 8.0
WALL_HEIGHT = 36.0
MIN_CORRIDOR_WIDTH = 30.0
CORRIDOR_WIDTH = CELL - WALL_THICKNESS

if CORRIDOR_WIDTH < MIN_CORRIDOR_WIDTH:
    raise ValueError("Maze corridors are too narrow!")
if CORRIDOR_WIDTH < BALL_DIAMETER:
    raise ValueError("The hero is too large for the corridors!")

MAZE_WIDTH = COLS * CELL
MAZE_HEIGHT = ROWS * CELL
START_CELL = (0, ROWS // 2)
FINISH_CELL = (COLS - 1, ROWS // 2)

# Enclosed Finish Sanctuary Courtyard Geometry (East of FINISH_CELL)
# 封闭式终点小圣殿庭院几何边界（位于迷宫终点格 FINISH_CELL 东侧外延）
SANCTUARY_X0 = MAZE_WIDTH
SANCTUARY_X1 = MAZE_WIDTH + 110.0
SANCTUARY_Z_CENTER = FINISH_CELL[1] * CELL + CELL * 0.5
SANCTUARY_Z0 = SANCTUARY_Z_CENTER - 75.0
SANCTUARY_Z1 = SANCTUARY_Z_CENTER + 75.0
FINISH_TRIGGER_RADIUS = 15.0

PEDESTAL_POSITIONS = [
    (SANCTUARY_X0 + 32.0, SANCTUARY_Z_CENTER - 53.0),
    (SANCTUARY_X0 + 72.0, SANCTUARY_Z_CENTER - 53.0),
    (SANCTUARY_X0 + 32.0, SANCTUARY_Z_CENTER + 53.0),
    (SANCTUARY_X0 + 72.0, SANCTUARY_Z_CENTER + 53.0),
]
CANNON_POSITIONS = [
    (SANCTUARY_X1 - 18.0, SANCTUARY_Z0 + 18.0),
    (SANCTUARY_X1 - 18.0, SANCTUARY_Z1 - 18.0),
]

START_POSITION = np.array([
    CELL / 2.0,
    START_CELL[1] * CELL + CELL / 2.0
], dtype=float)
position = START_POSITION.copy()
hero_yaw = math.pi * 0.5
hero_moving = False

# Playable 3D Protagonist Models (Press 'C' to switch)
# 可切换的 3D 主角角色模型列表（按 'C' 键循环切换：虫子、机器人、坦克、火龙、飞碟）
HERO_NAMES = ["WORM", "ROBOT", "TANK", "DRAGON", "UFO"]
hero_index = 0

# Hero Right-Click Combat Abilities State
# 主角鼠标右键专属战斗技能状态与射程参数
TANK_MAX_RANGE = 175.0    # ~3.5 maze cells forward
                          # 坦克主炮最大射程（向前约 3.5 个迷宫格）
DRAGON_MAX_RANGE = 155.0  # ~3.1 maze cells forward
                          # 火龙吐息最大射程（向前约 3.1 个迷宫格）
UFO_MAX_RANGE = 180.0     # ~3.6 maze cells forward
                          # 飞碟汇聚激光最大射程（向前约 3.6 个迷宫格）

ability_cooldown = 0.0
tank_recoil = 0.0
tank_shells = []          # Active flying 3D cannon shells
                          # 当前飞行中的 3D 坦克炮弹列表
dragon_breath_timer = 0.0 # Active dragon fire breath duration
                          # 飞龙火焰吐息剩余持续时间
ufo_laser_timer = 0.0     # Active UFO converging laser duration
                          # 飞碟多光球汇聚激光剩余持续时间

SILVER_VALUE = 50
GOLD_VALUE = 100
TOTAL_MEDALS = 4

MAX_PARTICLES = 220
SPARK_INTERVAL = 0.025
spark_timer = 0.0
particles = []

score = 0
collected_medals = 0
level = 1
start_time = time.time()
finish_locked_hint = False
victory_timer = 0.0
victory_volley_stage = 0

# Camera & Projection Controls (Section 7.5)
# 相机视角与投影模式控制（对应实验报告第 7.5 节）
# Presets: 0 = Orbit 3rd-Person, 1 = Elevated Overview, 2 = 1st-Person, 3 = Fixed Behind-Back 3rd-Person, 4 = Centered Overview
# 视角预设编号：0 = 自由环绕第三人称，1 = 钳制高空俯瞰，2 = 第一人称视角，3 = 固定追尾第三人称，4 = 全局正中对称视角
camera_preset = 4          # Default centered overview so the full garden maze sits squarely in the center
                           # 默认开启全局正中视角，让整个花园迷宫完整居中显示，避免边缘留白
is_perspective = True      # Toggled by 'P' key while preserving camera aim
                           # 按 'P' 键在透视投影与正交投影间切换（保持相机瞄准目标点不变）
camera_yaw = 0.0           # Q/E orbit azimuth
                           # Q/E 键控制的环绕方位角
camera_pitch_offset = 0.0  # I/K elevation angle offset (clamped)
                           # I/K 键控制的俯仰角偏移量（已限制安全范围）
camera_zoom = 1.0          # Mouse wheel / - / = zoom scale (clamped)
                           # 鼠标滚轮或 - / = 键控制的缩放倍率（已限制安全范围）

# Debug Views (Section 14.3): 0 = Normal, 1 = Wireframe, 2 = Face Normals, 3 = Z-Buffer Depth
# 调试视图模式（对应第 14.3 节）：0 = 正常光照着色，1 = 线框模式，2 = 面法线 RGB 可视化，3 = Z-Buffer 深度图
debug_mode = 0
show_colliders = False     # F4 toggle
                           # F4 键开关地面精确碰撞体轮廓线叠加显示

# Part B Graphics Extensions (Section 15)
# Part B 图形学扩展功能（对应第 15 节）
bilinear_filtering = False  # T key toggle: Nearest-Neighbor vs Bilinear Texture Sampling
                            # T 键切换：最近邻点采样 vs 双线性纹理过滤采样
fog_enabled = False         # G key toggle: Z-Buffer Atmospheric Depth Fog
                            # G 键切换：基于 Z-Buffer 深度的大气距离雾效

# Frame stats
# 单帧渲染耗时与可见三角形数量统计
last_render_ms = 0.0
last_tri_count = 0

# =========================================================
# 1. 3D LINEAR ALGEBRA & TRANSFORMATION MATRICES (NumPy)
# 1. 3D 线性代数与齐次坐标变换矩阵库（基于 NumPy 实现）
# =========================================================
def mat_identity():
    return np.eye(4, dtype=np.float32)

def mat_translate(tx, ty, tz):
    M = np.eye(4, dtype=np.float32)
    M[0, 3], M[1, 3], M[2, 3] = tx, ty, tz
    return M

def mat_scale(sx, sy, sz):
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[1, 1], M[2, 2] = sx, sy, sz
    return M

def mat_rotate_x(rad):
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=np.float32)
    M[1, 1], M[1, 2] = c, -s
    M[2, 1], M[2, 2] = s, c
    return M

def mat_rotate_y(rad):
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[0, 2] = c, s
    M[2, 0], M[2, 2] = -s, c
    return M

def mat_rotate_z(rad):
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[0, 1] = c, -s
    M[1, 0], M[1, 1] = s, c
    return M

def mat_beam_segment(p0, p1, thickness):
    """
    Builds a 4x4 transform aligning a unit cube [1x1x1] along 3D segment p0 -> p1.
    构建一个 4x4 变换矩阵，将单位立方体 [1x1x1] 拉伸并旋转对齐到 3D 空间线段 p0 -> p1（用于激光束与能量栅栏）。
    """
    diff = p1 - p0
    length = float(np.linalg.norm(diff))
    if length < 1e-4:
        return None
    mid = (p0 + p1) * 0.5
    yaw = math.atan2(float(diff[0]), float(diff[2]))
    horiz = math.hypot(float(diff[0]), float(diff[2]))
    pitch = -math.atan2(float(diff[1]), horiz)
    return (
        mat_translate(float(mid[0]), float(mid[1]), float(mid[2]))
        @ mat_rotate_y(yaw)
        @ mat_rotate_x(pitch)
        @ mat_scale(thickness, thickness, length)
    )

def mat_look_at(eye, target, up=np.array([0.0, 1.0, 0.0], dtype=np.float32)):
    f = target - eye
    f_norm = np.linalg.norm(f)
    f = f / (f_norm if f_norm > 1e-8 else 1.0)
    r = np.cross(f, up)
    r_norm = np.linalg.norm(r)
    if r_norm < 1e-6:
        r = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        r /= r_norm
    u = np.cross(r, f)
    V = np.eye(4, dtype=np.float32)
    V[0, :3] = r
    V[1, :3] = u
    V[2, :3] = -f
    V[0, 3] = -np.dot(r, eye)
    V[1, 3] = -np.dot(u, eye)
    V[2, 3] = np.dot(f, eye)
    return V

def mat_perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = f / aspect
    P[1, 1] = f
    P[2, 2] = (far + near) / (near - far)
    P[2, 3] = (2.0 * far * near) / (near - far)
    P[3, 2] = -1.0
    return P

def mat_orthographic(left, right, bottom, top, near, far):
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 2.0 / (right - left)
    P[1, 1] = 2.0 / (top - bottom)
    P[2, 2] = -2.0 / (far - near)
    P[0, 3] = -(right + left) / (right - left)
    P[1, 3] = -(top + bottom) / (top - bottom)
    P[2, 3] = -(far + near) / (far - near)
    P[3, 3] = 1.0
    return P

# =========================================================
# 2. PROCEDURAL 32x32 TEXTURES & PRE-BAKED SHADING LUTs (Pillow)
# 2. 程序化生成 32x32 纹理贴图与预烘焙明暗查找表 LUT（使用 Pillow 绘图）
# =========================================================
def build_lit_texture_lut(pil_img, levels=SHADE_LEVELS):
    base = np.asarray(pil_img, dtype=np.float32)
    lut = np.empty((levels, base.shape[0], base.shape[1], 3), dtype=np.uint8)
    for idx in range(levels):
        shade = 0.28 + 0.72 * (idx / max(1, levels - 1))
        lut[idx] = np.clip(base * shade, 0, 255).astype(np.uint8)
    return lut

def generate_smooth_stone_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (124, 128, 132))
    draw = ImageDraw.Draw(img)
    half = size // 2
    draw.rectangle([0, 0, size - 1, half - 1], fill=(134, 138, 142))
    draw.rectangle([0, half, size - 1, size - 1], fill=(118, 122, 126))
    draw.line([(0, 0), (size, 0)], fill=(162, 166, 170), width=1)
    draw.line([(0, half - 1), (size, half - 1)], fill=(74, 78, 82), width=1)
    draw.line([(0, half), (size, half)], fill=(156, 160, 164), width=1)
    draw.line([(0, size - 1), (size, size - 1)], fill=(74, 78, 82), width=1)
    draw.line([(half, 0), (half, half - 1)], fill=(80, 84, 88), width=1)
    draw.line([(0, half), (0, size - 1)], fill=(80, 84, 88), width=1)
    return build_lit_texture_lut(img)

def generate_smooth_grass_texture(size=TEX_SIZE):
    rng = random.Random(12)
    img = Image.new("RGB", (size, size), (46, 118, 54))
    draw = ImageDraw.Draw(img)
    for _ in range(95):
        gx = rng.randrange(size)
        gy = rng.randrange(size)
        tone = rng.choice([(36, 98, 44), (58, 134, 65), (72, 148, 76)])
        draw.line((gx, gy, (gx + 1) % size, (gy - 2) % size), fill=tone)
    return build_lit_texture_lut(img)

def generate_sanctuary_carpet_texture(size=TEX_SIZE):
    """
    Ceremonial royal crimson-and-gold tile carpet for the Finish Sanctuary.
    为终点小圣殿生成带有金色菱形纹样的皇家红金仪式地毯纹理。
    """
    img = Image.new("RGB", (size, size), (146, 26, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size - 1, size - 1], outline=(235, 188, 52), width=2)
    draw.rectangle([4, 4, size - 5, size - 5], outline=(188, 48, 64), width=1)
    mid = size // 2
    draw.polygon([(mid, 6), (size - 6, mid), (mid, size - 6), (6, mid)], outline=(242, 198, 65))
    return build_lit_texture_lut(img)

def generate_water_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (14, 98, 166))
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2
    for r, col in [(15, (8, 52, 102)), (11, (16, 106, 178)), (7, (54, 174, 224)), (3, (130, 220, 252))]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=2)
    return build_lit_texture_lut(img)

def generate_checker_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    step = size // 4
    for r in range(4):
        for c in range(4):
            if (r + c) % 2 == 1:
                draw.rectangle([c * step, r * step, (c + 1) * step - 1, (r + 1) * step - 1], fill=(18, 18, 22))
    return build_lit_texture_lut(img)

def generate_start_flag_texture(size=TEX_SIZE):
    img = Image.new("RGB", (size, size), (40, 215, 75))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size - 1, size - 1], outline=(255, 255, 255), width=2)
    draw.polygon([(8, 7), (25, 16), (8, 25)], fill=(235, 255, 240))
    return build_lit_texture_lut(img)

TEX_STONE_LUT = generate_smooth_stone_texture(TEX_SIZE)
TEX_GRASS_LUT = generate_smooth_grass_texture(TEX_SIZE)
TEX_CARPET_LUT = generate_sanctuary_carpet_texture(TEX_SIZE)
TEX_WATER_LUT = generate_water_texture(TEX_SIZE)
TEX_CHECKER_LUT = generate_checker_texture(TEX_SIZE)
TEX_START_LUT = generate_start_flag_texture(TEX_SIZE)

# =========================================================
# 3. 3D GEOMETRY & MESH BUILDERS (Vertices, Edges, Faces)
# 3. 3D 几何体与三角网格构建器（包含顶点坐标、UV 纹理坐标、三角面片与预计算法线）
# =========================================================
class Mesh:
    def __init__(self, vertices, faces, uvs=None, tex_lut=None, base_color=(200, 200, 200),
                 unlit=False, is_static=False, bounding_pad=0.0, cell_bounds=None, face_colors=None):
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.vertices_hom = np.hstack([self.vertices, np.ones((len(self.vertices), 1), dtype=np.float32)])
        self.faces = np.asarray(faces, dtype=np.int32)
        if uvs is None:
            self.uvs = np.zeros((len(self.vertices), 2), dtype=np.float32)
        else:
            self.uvs = np.asarray(uvs, dtype=np.float32)
        self.tex_lut = tex_lut
        self.base_color = tuple(base_color)
        self.unlit = unlit
        self.is_static = is_static
        self.bounding_pad = bounding_pad
        self.cell_bounds = cell_bounds  # Optional (N_faces, 4) int32 array: [r0, r1, c0, c1]
                                        # 可选的网格单元边界数组 [起始行, 结束行, 起始列, 结束列]，用于 2D 遮挡剔除
        self.face_colors = face_colors  # Optional (N_faces, 3) uint8 array for batched multi-color meshes
                                        # 可选的逐面片独立颜色数组，用于合批渲染不同颜色的粒子

        if len(self.faces) > 0:
            w0 = self.vertices[self.faces[:, 0]]
            w1 = self.vertices[self.faces[:, 1]]
            w2 = self.vertices[self.faces[:, 2]]
            normals = np.cross(w1 - w0, w2 - w0)
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            self.valid_normals = norms[:, 0] > 1e-6
            normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-6)
            self.face_normals = normals
            if is_static:
                self.face_centers = (w0 + w1 + w2) / 3.0
                if unlit:
                    intensities = np.ones(len(self.faces), dtype=np.float32)
                else:
                    intensities = np.clip(0.36 + 0.64 * np.maximum(0.0, normals @ LIGHT_DIR), 0.28, 1.00).astype(np.float32)
                self.face_intensities = intensities
                self.face_shade_idx = np.clip(((intensities - 0.28) / 0.72 * (SHADE_LEVELS - 1)).astype(np.int32), 0, SHADE_LEVELS - 1)

def create_box_data(cx, cy, cz, sx, sy, sz, uv_x=1.0, uv_y=1.0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = np.array([
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        [cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz],
        [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz],
        [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz],
        [cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
    ], dtype=np.float32)
    uvs = np.array([
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_y], [uv_x, uv_y], [uv_x, 0], [0, 0],
        [0, uv_x], [uv_x, uv_x], [uv_x, 0], [0, 0],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [8, 9, 10], [8, 10, 11],
        [12, 13, 14], [12, 14, 15],
        [16, 17, 18], [16, 18, 19],
    ], dtype=np.int32)
    return verts, uvs, faces

def create_full_box_mesh(sx, sy, sz, base_color=(200, 200, 200), unlit=False):
    """
    6-sided closed box mesh (includes bottom face for elevated beams/projectiles).
    完整六面封闭长方体网格（包含底面，用于悬空光束、能量栅栏与礼炮炮管）。
    """
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = np.array([
        [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
        [ hx, -hy, -hz], [-hx, -hy, -hz], [-hx,  hy, -hz], [ hx,  hy, -hz],
        [-hx, -hy, -hz], [-hx, -hy,  hz], [-hx,  hy,  hz], [-hx,  hy, -hz],
        [ hx, -hy,  hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [ hx,  hy,  hz],
        [-hx,  hy,  hz], [ hx,  hy,  hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx, -hy,  hz], [-hx, -hy,  hz],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [8, 9, 10], [8, 10, 11],
        [12, 13, 14], [12, 14, 15],
        [16, 17, 18], [16, 18, 19],
        [20, 21, 22], [20, 22, 23],
    ], dtype=np.int32)
    return Mesh(verts, faces, base_color=base_color, unlit=unlit)

def create_box_mesh(sx, sy, sz, tex_lut=None, base_color=(200, 200, 200), uv_x=1.0, uv_y=1.0, unlit=False):
    v, uv, f = create_box_data(0.0, 0.0, 0.0, sx, sy, sz, uv_x, uv_y)
    return Mesh(v, f, uv, tex_lut=tex_lut, base_color=base_color, unlit=unlit)

def create_sphere_mesh(radius=1.0, stacks=3, slices=6, base_color=(200, 200, 200), tex_lut=None, unlit=False):
    verts, uvs, faces = [], [], []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        y = math.cos(phi) * radius
        r_ring = math.sin(phi) * radius
        v_coord = i / stacks
        for j in range(slices + 1):
            theta = 2.0 * math.pi * j / slices
            x = math.cos(theta) * r_ring
            z = math.sin(theta) * r_ring
            u_coord = j / slices
            verts.append([x, y, z])
            uvs.append([u_coord, v_coord])
    stride = slices + 1
    for i in range(stacks):
        for j in range(slices):
            p0 = i * stride + j
            p1 = p0 + 1
            p2 = (i + 1) * stride + j
            p3 = p2 + 1
            if i != 0:
                faces.append([p0, p2, p1])
            if i != stacks - 1:
                faces.append([p1, p2, p3])
    return Mesh(verts, faces, uvs, tex_lut=tex_lut, base_color=base_color, unlit=unlit)

def create_disc_mesh(radius=1.0, segments=10, tex_lut=None, base_color=(30, 120, 200), unlit=False):
    verts = [[0.0, 0.0, 0.0]]
    uvs = [[0.5, 0.5]]
    faces = []
    for i in range(segments + 1):
        ang = 2.0 * math.pi * i / segments
        cx, cz = math.cos(ang), math.sin(ang)
        verts.append([cx * radius, 0.0, cz * radius])
        uvs.append([0.5 + 0.5 * cx, 0.5 + 0.5 * cz])
    for i in range(1, segments + 1):
        faces.append([0, i + 1, i])
    return Mesh(verts, faces, uvs, tex_lut=tex_lut, base_color=base_color, unlit=unlit)

def create_double_sided_flag_mesh(width=24.0, height=16.0, cols=4, tex_lut=None):
    verts, uvs, faces = [], [], []
    for r in range(2):
        y = (1 - r) * height
        v_coord = float(r)
        for c in range(cols + 1):
            u_coord = c / cols
            x = u_coord * width
            verts.append([x, y, 0.0])
            uvs.append([u_coord, v_coord])
    stride = cols + 1
    for c in range(cols):
        p0, p1 = c, c + 1
        p2, p3 = stride + c, stride + c + 1
        faces.append([p0, p2, p1])
        faces.append([p1, p2, p3])
        faces.append([p0, p1, p2])
        faces.append([p1, p3, p2])
    return Mesh(verts, faces, uvs, tex_lut=tex_lut, unlit=True)

def create_textured_ground_mesh(width, height, tile_size=150.0, tex_lut=TEX_GRASS_LUT):
    """
    Creates spatially-cullable, lit & Pillow-textured grass ground tiles with cell bounds.
    创建支持空间视锥剔除、带光照与 Pillow 草地纹理的分块地面网格（附带迷宫格边界索引）。
    """
    t_cols = int(math.ceil(width / tile_size))
    t_rows = int(math.ceil(height / tile_size))
    verts, uvs, faces, cell_bounds = [], [], [], []
    idx = 0
    for r in range(t_rows):
        z0 = r * tile_size
        z1 = min(height, (r + 1) * tile_size)
        vz = (z1 - z0) / 50.0
        cr0 = max(0, int(z0 // CELL))
        cr1 = min(ROWS, int(math.ceil(z1 / CELL)))
        for c in range(t_cols):
            x0 = c * tile_size
            x1 = min(width, (c + 1) * tile_size)
            ux = (x1 - x0) / 50.0
            cc0 = max(0, int(x0 // CELL))
            cc1 = min(COLS, int(math.ceil(x1 / CELL)))
            verts.extend([
                [x0, 0.0, z1],
                [x1, 0.0, z1],
                [x1, 0.0, z0],
                [x0, 0.0, z0],
            ])
            uvs.extend([
                [0.0, vz],
                [ux, vz],
                [ux, 0.0],
                [0.0, 0.0],
            ])
            faces.extend([[idx, idx + 1, idx + 2], [idx, idx + 2, idx + 3]])
            cell_bounds.extend([[cr0, cr1, cc0, cc1], [cr0, cr1, cc0, cc1]])
            idx += 4
    return Mesh(
        verts, faces, uvs, tex_lut=tex_lut, unlit=False, is_static=True,
        bounding_pad=tile_size, cell_bounds=np.asarray(cell_bounds, dtype=np.int32)
    )

def create_sanctuary_floor_mesh():
    """
    Creates ceremonial royal carpet floor for the east Finish Sanctuary.
    为东侧终点小圣殿创建皇家红金仪式地毯地面网格。
    """
    verts = np.array([
        [SANCTUARY_X0, 0.2, SANCTUARY_Z1],
        [SANCTUARY_X1, 0.2, SANCTUARY_Z1],
        [SANCTUARY_X1, 0.2, SANCTUARY_Z0],
        [SANCTUARY_X0, 0.2, SANCTUARY_Z0],
    ], dtype=np.float32)
    uvs = np.array([
        [0.0, 3.0],
        [2.2, 3.0],
        [2.2, 0.0],
        [0.0, 0.0],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    r0 = max(0, FINISH_CELL[1] - 2)
    r1 = min(ROWS, FINISH_CELL[1] + 3)
    cell_bounds = np.array([[r0, r1, COLS - 2, COLS], [r0, r1, COLS - 2, COLS]], dtype=np.int32)
    return Mesh(
        verts, faces, uvs, tex_lut=TEX_CARPET_LUT, unlit=False, is_static=True,
        bounding_pad=160.0, cell_bounds=cell_bounds
    )

def create_clean_minimap_ground(width, height):
    """
    Solid low-noise deep forest-green 3D ground plane for high-contrast orthographic minimap.
    为右上角正交小地图创建低噪点深森林绿地面，确保高对比度清晰显示。
    """
    verts = [[0.0, 0.0, height], [width, 0.0, height], [width, 0.0, 0.0], [0.0, 0.0, 0.0]]
    faces = [[0, 1, 2], [0, 2, 3]]
    return Mesh(verts, faces, base_color=(32, 86, 42), unlit=True, is_static=True)

def create_minimap_hero_arrow():
    """
    Crisp 3D directional chevron marker rendered above the protagonist on the orthographic minimap.
    在小地图主角头顶上方渲染的 3D 方向箭头标记，清晰指示当前朝向。
    """
    verts = [
        [0.0, 0.0, 24.0],    # Nose tip (+Z forward)
                             # 箭头前端尖角（+Z 前进方向）
        [16.0, 0.0, -14.0],  # Right wing
                             # 箭头右翼
        [0.0, 0.0, -6.0],    # Tail notch
                             # 箭头尾部内凹点
        [-16.0, 0.0, -14.0], # Left wing
                             # 箭头左翼
    ]
    faces = [
        [0, 1, 2],
        [0, 2, 3],
    ]
    return Mesh(verts, faces, base_color=(65, 245, 255), unlit=True)

# Ground & Environment Meshes
# 地面、水坑与脚底阴影网格实例化
GROUND_MESH = create_textured_ground_mesh(MAZE_WIDTH, MAZE_HEIGHT, tile_size=150.0, tex_lut=TEX_GRASS_LUT)
SANCTUARY_FLOOR_MESH = create_sanctuary_floor_mesh()
MINIMAP_GROUND_MESH = create_clean_minimap_ground(MAZE_WIDTH, MAZE_HEIGHT)
HERO_MINIMAP_ARROW = create_minimap_hero_arrow()
WATER_DISC_MESH = create_disc_mesh(WATER_HOLE_RADIUS + 2.0, segments=10, tex_lut=TEX_WATER_LUT, unlit=True)
SHADOW_DISC_MESH = create_disc_mesh(11.0, segments=8, base_color=(24, 64, 28), unlit=True)

# Finish Sanctuary Architectural & Interactive Meshes
# 终点小圣殿建筑与交互机关网格（入口水晶柱、能量激光闸门、四苹果共鸣底座、角落礼炮台）
PYLON_BASE_MESH = create_box_mesh(9.0, 5.0, 9.0, tex_lut=TEX_STONE_LUT)
PYLON_SHAFT_MESH = create_box_mesh(5.5, 28.0, 5.5, tex_lut=TEX_STONE_LUT)
PYLON_CAP_MESH = create_box_mesh(8.5, 3.5, 8.5, base_color=(215, 175, 65))
PYLON_CRYSTAL_MESH = create_box_mesh(4.8, 4.8, 4.8, base_color=(255, 85, 45), unlit=True)

GATE_BAR_MESH = create_full_box_mesh(1.0, 1.0, 1.0, base_color=(255, 175, 45), unlit=True)
GATE_EMITTER_MESH = create_box_mesh(3.2, 28.0, 3.2, base_color=(68, 76, 88))

PEDESTAL_BODY_MESH = create_box_mesh(12.0, 11.0, 12.0, tex_lut=TEX_STONE_LUT)
PEDESTAL_RIM_MESH = create_box_mesh(14.0, 2.4, 14.0, base_color=(165, 170, 178))
PEDESTAL_RUNE_MESH = create_box_mesh(9.6, 1.2, 9.6, base_color=(68, 74, 86), unlit=True)

CANNON_BASE_MESH = create_box_mesh(11.0, 5.5, 11.0, base_color=(42, 46, 54))
CANNON_MOUNT_MESH = create_box_mesh(7.0, 6.0, 7.0, base_color=(64, 70, 80))
CANNON_BARREL_MESH = create_full_box_mesh(4.6, 4.6, 14.0, base_color=(212, 165, 48))
CANNON_RING_MESH = create_full_box_mesh(5.4, 5.4, 2.2, base_color=(255, 215, 75), unlit=True)

# Character 0: Garden Worm
# 主角 0：花园小虫（四节球形体节 + 双眼）
WORM_BODY_MESHES = [
    create_sphere_mesh(6.5, stacks=3, slices=5, base_color=(35, 130, 35)),
    create_sphere_mesh(7.5, stacks=3, slices=5, base_color=(48, 160, 48)),
    create_sphere_mesh(8.5, stacks=3, slices=5, base_color=(60, 180, 52)),
    create_sphere_mesh(10.0, stacks=3, slices=6, base_color=(75, 195, 65)),
]
HERO_EYE_WHITE = create_sphere_mesh(2.5, stacks=3, slices=5, base_color=(255, 255, 255), unlit=True)
HERO_EYE_PUPIL = create_sphere_mesh(1.25, stacks=3, slices=4, base_color=(12, 12, 18), unlit=True)

# Character 1: Mecha Cube-Bot
# 主角 1：机甲方块机器人（躯干、头部、护目镜、摆动手臂、底部推进器与天线）
BOT_TORSO_MESH = create_box_mesh(14.0, 13.0, 12.0, base_color=(65, 185, 225))
BOT_HEAD_MESH = create_box_mesh(12.5, 10.5, 11.5, base_color=(215, 225, 235))
BOT_VISOR_MESH = create_box_mesh(9.5, 3.2, 1.5, base_color=(255, 165, 25), unlit=True)
BOT_ARM_MESH = create_box_mesh(3.6, 11.0, 4.0, base_color=(95, 130, 155))
BOT_THRUSTER_MESH = create_box_mesh(9.0, 3.5, 9.0, base_color=(255, 120, 30), unlit=True)
BOT_ANTENNA_MESH = create_box_mesh(1.8, 5.5, 1.8, base_color=(255, 70, 70), unlit=True)

# Character 2: Mini Tracked Tank
# 主角 2：迷你履带坦克（车体、双侧履带与负重轮、可旋转炮塔、后坐力炮管与炮弹）
TANK_HULL_MESH = create_box_mesh(13.5, 6.2, 18.5, base_color=(92, 142, 74))
TANK_TREAD_MESH = create_box_mesh(3.6, 5.6, 20.5, base_color=(36, 40, 46))
TANK_WHEEL_MESH = create_box_mesh(4.1, 2.3, 2.3, base_color=(135, 142, 124))
TANK_TURRET_MESH = create_box_mesh(10.2, 5.0, 10.8, base_color=(118, 172, 92))
TANK_HATCH_MESH = create_box_mesh(4.6, 1.8, 4.6, base_color=(150, 202, 120))
TANK_BARREL_MESH = create_box_mesh(2.2, 2.2, 12.5, base_color=(58, 64, 72))
TANK_MUZZLE_MESH = create_box_mesh(2.9, 2.9, 2.2, base_color=(255, 145, 35), unlit=True)
TANK_SHELL_MESH = create_sphere_mesh(3.4, stacks=3, slices=6, base_color=(255, 185, 45), unlit=True)

# Character 3: Mini Fire Dragon
# 主角 3：迷你喷火龙（身躯、背棘、火焰尾巴、龙角、扇动双翼与火球吐息）
DRAGON_BODY_MESH = create_sphere_mesh(9.2, stacks=3, slices=6, base_color=(232, 74, 42))
DRAGON_BELLY_MESH = create_sphere_mesh(7.0, stacks=3, slices=5, base_color=(255, 208, 95))
DRAGON_HEAD_MESH = create_sphere_mesh(6.8, stacks=3, slices=6, base_color=(242, 84, 50))
DRAGON_SNOUT_MESH = create_box_mesh(6.2, 3.5, 5.4, base_color=(248, 100, 62))
DRAGON_HORN_MESH = create_box_mesh(1.6, 5.0, 1.6, base_color=(255, 215, 75))
DRAGON_SPIKE_MESH = create_box_mesh(1.8, 3.4, 2.6, base_color=(255, 195, 40), unlit=True)
DRAGON_TAIL_MESH = create_sphere_mesh(4.2, stacks=3, slices=5, base_color=(224, 68, 38))
DRAGON_FLAME_MESH = create_sphere_mesh(2.9, stacks=3, slices=5, base_color=(255, 165, 30), unlit=True)
DRAGON_WING_MESH = create_box_mesh(9.2, 1.4, 6.0, base_color=(255, 142, 52))
DRAGON_FOOT_MESH = create_box_mesh(3.6, 2.6, 4.8, base_color=(205, 58, 32))
DRAGON_BREATH_CORE_MESH = create_sphere_mesh(3.2, stacks=3, slices=5, base_color=(255, 235, 95), unlit=True)
DRAGON_BREATH_OUTER_MESH = create_sphere_mesh(4.4, stacks=3, slices=5, base_color=(255, 95, 30), unlit=True)

# Character 4: Mini Alien UFO
# 主角 4：外星小飞碟（碟身、透明舱盖、绿色外星驾驶员、6 颗环绕能量球与汇聚激光束）
UFO_SAUCER_MESH = create_sphere_mesh(12.2, stacks=3, slices=8, base_color=(178, 192, 212))
UFO_COLLAR_MESH = create_sphere_mesh(7.6, stacks=3, slices=7, base_color=(68, 82, 102))
UFO_BEAM_MESH = create_sphere_mesh(6.2, stacks=3, slices=6, base_color=(65, 238, 255), unlit=True)
UFO_ALIEN_HEAD = create_sphere_mesh(5.2, stacks=3, slices=6, base_color=(95, 252, 95))
UFO_ALIEN_EYE = create_sphere_mesh(1.6, stacks=3, slices=4, base_color=(14, 16, 24), unlit=True)
UFO_STRUT_MESH = create_box_mesh(1.0, 6.5, 1.0, base_color=(110, 242, 255), unlit=True)
UFO_HALO_MESH = create_box_mesh(7.5, 1.0, 7.5, base_color=(110, 242, 255), unlit=True)
UFO_LIGHT_MESHES = [
    create_box_mesh(2.2, 2.0, 2.2, base_color=(255, 70, 110), unlit=True),
    create_box_mesh(2.2, 2.0, 2.2, base_color=(255, 215, 45), unlit=True),
    create_box_mesh(2.2, 2.0, 2.2, base_color=(65, 230, 255), unlit=True),
]
UFO_FOCUS_NODE_MESH = create_sphere_mesh(3.4, stacks=3, slices=6, base_color=(215, 255, 255), unlit=True)
UFO_SUB_BEAM_MESH = create_full_box_mesh(1.0, 1.0, 1.0, base_color=(75, 242, 255), unlit=True)
UFO_MAIN_BEAM_OUTER = create_full_box_mesh(1.0, 1.0, 1.0, base_color=(45, 225, 255), unlit=True)
UFO_MAIN_BEAM_CORE = create_full_box_mesh(1.0, 1.0, 1.0, base_color=(235, 255, 255), unlit=True)

# Collectibles, Enemies & Props
# 收集物（红/金苹果）、敌人（巡逻乌鸦）与场景道具（起终点旗帜、3D 粒子）
APPLE_RED_MESH = create_sphere_mesh(9.5, stacks=3, slices=6, base_color=(225, 38, 42))
APPLE_GOLD_MESH = create_sphere_mesh(10.2, stacks=3, slices=6, base_color=(255, 195, 25))
APPLE_STEM_MESH = create_box_mesh(2.2, 6.0, 2.2, base_color=(95, 58, 25))
APPLE_LEAF_MESH = create_box_mesh(6.5, 1.8, 3.5, base_color=(52, 175, 58))

BIRD_BODY_MESH = create_sphere_mesh(8.5, stacks=3, slices=5, base_color=(20, 20, 28))
BIRD_HEAD_MESH = create_sphere_mesh(5.5, stacks=3, slices=5, base_color=(25, 25, 34))
BIRD_BEAK_MESH = create_box_mesh(3.5, 2.5, 7.0, base_color=(255, 175, 30))
BIRD_WING_MESH = create_box_mesh(11.0, 1.6, 6.0, base_color=(45, 45, 62))

POLE_MESH = create_box_mesh(3.2, 46.0, 3.2, base_color=(95, 68, 36))
POLE_TOP_MESH = create_sphere_mesh(3.5, stacks=3, slices=5, base_color=GOLD)
START_FLAG_MESH = create_double_sided_flag_mesh(22.0, 14.0, cols=4, tex_lut=TEX_START_LUT)
FINISH_FLAG_MESH = create_double_sided_flag_mesh(24.0, 16.0, cols=4, tex_lut=TEX_CHECKER_LUT)

PARTICLE_MESH = create_box_mesh(3.2, 3.2, 3.2, base_color=(255, 200, 60), unlit=True)

# =========================================================
# 4. VECTORIZED PERSPECTIVE-CORRECT SOFTWARE RASTERIZER
# 4. 向量化透视校正软件光栅化渲染管线（纯 NumPy 矩阵与重心坐标插值）
# =========================================================
def clip_triangle_near(v0, v1, v2, uv0, uv1, uv2, near_z=-NEAR_PLANE):
    """
    Sutherland-Hodgman polygon clipping against view-space near plane z <= near_z.
    在观察空间（View Space）中执行 Sutherland-Hodgman 多边形近平面裁剪（防止靠近摄像机时三角形翻转畸变）。
    """
    pts = [(v0, uv0), (v1, uv1), (v2, uv2)]
    out = []
    for i in range(3):
        curr_v, curr_uv = pts[i]
        prev_v, prev_uv = pts[i - 1]
        curr_in = curr_v[2] <= near_z
        prev_in = prev_v[2] <= near_z
        if curr_in != prev_in:
            denom = curr_v[2] - prev_v[2]
            t = (near_z - prev_v[2]) / (denom if abs(denom) > 1e-8 else 1e-8)
            out.append((prev_v + t * (curr_v - prev_v), prev_uv + t * (curr_uv - prev_uv)))
        if curr_in:
            out.append((curr_v, curr_uv))
    if len(out) < 3:
        return []
    if len(out) == 3:
        return [(out[0][0], out[1][0], out[2][0], out[0][1], out[1][1], out[2][1])]
    return [
        (out[0][0], out[1][0], out[2][0], out[0][1], out[1][1], out[2][1]),
        (out[0][0], out[2][0], out[3][0], out[0][1], out[2][1], out[3][1]),
    ]

def sample_texture_bilinear(tex_slice, u_coords, v_coords):
    """
    Part B Graphics Extension: Fast fixed-point bilinear filtering across 4 texels.
    Part B 图形学扩展：基于定点整数运算的 2x2 相邻纹素双线性纹理过滤采样。
    """
    u_fp = (u_coords * (TEX_SIZE * 256.0) - 128.0).astype(np.int32)
    v_fp = (v_coords * (TEX_SIZE * 256.0) - 128.0).astype(np.int32)
    x0 = u_fp >> 8
    y0 = v_fp >> 8
    fx = (u_fp & 255)[:, None]
    fy = (v_fp & 255)[:, None]
    ifx = 256 - fx
    ify = 256 - fy

    tx0 = x0 & TEX_MASK
    ty0 = y0 & TEX_MASK
    tx1 = (x0 + 1) & TEX_MASK
    ty1 = (y0 + 1) & TEX_MASK

    c00 = tex_slice[ty0, tx0].astype(np.int32)
    c10 = tex_slice[ty0, tx1].astype(np.int32)
    c01 = tex_slice[ty1, tx0].astype(np.int32)
    c11 = tex_slice[ty1, tx1].astype(np.int32)

    blended = (
        c00 * (ifx * ify)
        + c10 * (fx * ify)
        + c01 * (ifx * fy)
        + c11 * (fx * fy)
    ) >> 16
    return blended.astype(np.uint8)

def render_mesh(mesh, model_mat, view_mat, proj_mat, color_buf, z_buf, xs_grid, ys_grid,
                far_dist=FAR_PLANE_PERSP, cull_info=None, wire_edges=None, override_color=None,
                normal_debug=False, use_bilinear=False, is_persp=True, vp_mat=None, dither_phase=False):
    H, W = color_buf.shape[:2]
    faces = mesh.faces
    n_faces_total = len(faces)
    if n_faces_total == 0:
        return 0

    if vp_mat is None:
        vp_mat = proj_mat @ view_mat

    ones = mesh.vertices_hom
    n_verts = len(ones)

    # 1. View-Cone + Radius + 2D Maze Occlusion Pre-Culling + Indexed Subset Transform
    # 1. 视锥张角 + 半径距离 + 2D 迷宫墙体遮挡预剔除，并仅对可见子集顶点做矩阵变换
    if mesh.is_static and cull_info is not None:
        eye_x, eye_z, fwd_x, fwd_z, max_r, cos_cone, vis_cells = cull_info
        pad = mesh.bounding_pad
        r_limit = max_r + pad
        dx = mesh.face_centers[:, 0] - eye_x
        dz = mesh.face_centers[:, 2] - eye_z
        dist_sq = dx * dx + dz * dz
        dot_fwd = dx * fwd_x + dz * fwd_z
        spatial_mask = mesh.valid_normals & (dist_sq <= r_limit * r_limit) & (dot_fwd >= -pad - 45.0)
        if cos_cone > 0.0:
            spatial_mask &= (dot_fwd >= cos_cone * np.sqrt(dist_sq) - pad)

        if vis_cells is not None and mesh.cell_bounds is not None and np.any(spatial_mask):
            cand_idx = np.nonzero(spatial_mask)[0]
            cb = mesh.cell_bounds[cand_idx]
            keep = [bool(np.any(vis_cells[r0:r1, c0:c1])) for r0, r1, c0, c1 in cb]
            spatial_mask[cand_idx] = keep

        if not np.any(spatial_mask):
            return 0

        faces = faces[spatial_mask]
        intensities = mesh.face_intensities[spatial_mask]
        shade_indices = mesh.face_shade_idx[spatial_mask]
        normals_sub = mesh.face_normals[spatial_mask] if normal_debug else None
        face_cols_sub = mesh.face_colors[spatial_mask] if mesh.face_colors is not None else None

        # Transform ONLY vertices referenced by spatially visible triangles
        # 仅对通过空间剔除的可见三角形所引用的顶点执行矩阵变换，大幅减少计算量
        used_v = np.zeros(n_verts, dtype=bool)
        used_v[faces] = True
        ones_sub = ones[used_v]
        v_view = np.empty((n_verts, 3), dtype=np.float32)
        v_clip = np.empty((n_verts, 4), dtype=np.float32)
        v_view[used_v] = ones_sub @ view_mat[:3].T
        v_clip[used_v] = ones_sub @ vp_mat.T
    else:
        mv_mat = view_mat @ model_mat
        mvp_mat = proj_mat @ mv_mat
        v_view = ones @ mv_mat[:3].T
        v_clip = ones @ mvp_mat.T

        if mesh.is_static:
            intensities = mesh.face_intensities
            shade_indices = mesh.face_shade_idx
            normals_sub = mesh.face_normals if normal_debug else None
            face_cols_sub = mesh.face_colors
        else:
            valid_n = mesh.valid_normals
            if not np.all(valid_n):
                faces = faces[valid_n]
                face_cols_sub = mesh.face_colors[valid_n] if mesh.face_colors is not None else None
                normals_local = mesh.face_normals[valid_n]
            else:
                face_cols_sub = mesh.face_colors
                normals_local = mesh.face_normals

            if len(faces) == 0:
                return 0

            if normal_debug:
                rot_mat = model_mat[:3, :3]
                normals_world = normals_local @ rot_mat.T
                wnorms = np.linalg.norm(normals_world, axis=1, keepdims=True)
                normals_sub = np.divide(normals_world, wnorms, out=np.zeros_like(normals_world), where=wnorms > 1e-6)
            else:
                normals_sub = None

            if mesh.unlit or override_color is not None:
                intensities = np.ones(len(faces), dtype=np.float32)
                shade_indices = np.full(len(faces), SHADE_LEVELS - 1, dtype=np.int32)
            else:
                light_local = model_mat[:3, :3].T @ LIGHT_DIR
                l_norm = float(np.linalg.norm(light_local))
                if l_norm > 1e-6:
                    light_local /= l_norm
                intensities = np.clip(0.36 + 0.64 * np.maximum(0.0, normals_local @ light_local), 0.28, 1.00).astype(np.float32)
                shade_indices = np.clip(((intensities - 0.28) / 0.72 * (SHADE_LEVELS - 1)).astype(np.int32), 0, SHADE_LEVELS - 1)

    # 2. View-space depth range culling
    # 2. 观察空间 Z 深度范围剔除（过滤掉完全在近平面之前或远平面之外的三角形）
    fv0 = v_view[faces[:, 0]]
    fv1 = v_view[faces[:, 1]]
    fv2 = v_view[faces[:, 2]]
    z_max = np.maximum(np.maximum(fv0[:, 2], fv1[:, 2]), fv2[:, 2])
    z_min = np.minimum(np.minimum(fv0[:, 2], fv1[:, 2]), fv2[:, 2])
    in_z = (z_min < -NEAR_PLANE) & (z_max > -far_dist)
    if not np.any(in_z):
        return 0

    fully_in = in_z & (z_max <= -NEAR_PLANE)
    crossing = in_z & (z_max > -NEAR_PLANE)

    # 3. Project vertices from Clip -> NDC -> Screen space
    # 3. 齐次除法与视口映射：裁剪空间 (Clip) -> 归一化设备坐标 (NDC) -> 屏幕像素坐标
    W_half = 0.5 * W
    H_half = 0.5 * H
    inv_w = 1.0 / np.where(np.abs(v_clip[:, 3]) < 1e-5, 1e-5, v_clip[:, 3])
    sx = (v_clip[:, 0] * inv_w + 1.0) * W_half
    sy = (1.0 - v_clip[:, 1] * inv_w) * H_half
    ndc_z = v_clip[:, 2] * inv_w

    idx_full = np.nonzero(fully_in)[0]
    if len(idx_full) > 0:
        f_sub = faces[idx_full]
        sx0, sy0 = sx[f_sub[:, 0]], sy[f_sub[:, 0]]
        sx1, sy1 = sx[f_sub[:, 1]], sy[f_sub[:, 1]]
        sx2, sy2 = sx[f_sub[:, 2]], sy[f_sub[:, 2]]

        # 4. Back-face culling & 2D screen frustum culling
        # 4. 屏幕空间有向面积背面剔除（Back-face Culling）与 2D 屏幕边界包围盒裁剪
        area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
        vis = (
            (area2 < -1.0)
            & (np.maximum(np.maximum(sx0, sx1), sx2) >= 0)
            & (np.minimum(np.minimum(sx0, sx1), sx2) < W)
            & (np.maximum(np.maximum(sy0, sy1), sy2) >= 0)
            & (np.minimum(np.minimum(sy0, sy1), sy2) < H)
        )
        vis_indices = idx_full[vis]

        if len(vis_indices) > 0:
            vf = faces[vis_indices]
            vsx0, vsx1, vsx2 = sx[vf[:, 0]], sx[vf[:, 1]], sx[vf[:, 2]]
            vsy0, vsy1, vsy2 = sy[vf[:, 0]], sy[vf[:, 1]], sy[vf[:, 2]]
            vbx0 = np.maximum(0, np.minimum(np.minimum(vsx0, vsx1), vsx2).astype(np.int32))
            vbx1 = np.minimum(W - 1, np.maximum(np.maximum(vsx0, vsx1), vsx2).astype(np.int32))
            vby0 = np.maximum(0, np.minimum(np.minimum(vsy0, vsy1), vsy2).astype(np.int32))
            vby1 = np.minimum(H - 1, np.maximum(np.maximum(vsy0, vsy1), vsy2).astype(np.int32))
            non_empty_box = (vbx1 >= vbx0) & (vby1 >= vby0)
            vis_indices = vis_indices[non_empty_box]
        if len(vis_indices) > 1:
            z_avg = fv0[vis_indices, 2] + fv1[vis_indices, 2] + fv2[vis_indices, 2]
            vis_indices = vis_indices[np.argsort(-z_avg)]
    else:
        vis_indices = np.array([], dtype=np.int32)

    tex_lut = None if (normal_debug or override_color is not None) else mesh.tex_lut
    col_rgb = override_color if override_color is not None else mesh.base_color
    is_unlit = mesh.unlit or (override_color is not None)
    uvs = mesh.uvs
    tris_drawn = 0

    prebaked_cols = None
    if tex_lut is None and not normal_debug:
        if face_cols_sub is not None and override_color is None:
            if is_unlit:
                prebaked_cols = face_cols_sub
            else:
                prebaked_cols = np.clip(face_cols_sub.astype(np.float32) * intensities[:, None], 0, 255).astype(np.uint8)
        elif not is_unlit:
            base_col_arr = np.array(col_rgb, dtype=np.float32)
            prebaked_cols = np.clip(base_col_arr[None, :] * intensities[:, None], 0, 255).astype(np.uint8)

    def rasterize_triangle(x0, y0, z0, iw0, x1, y1, z1, iw1, x2, y2, z2, iw2, uv0, uv1, uv2, f_col, s_idx, norm_rgb):
        nonlocal tris_drawn
        a2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if a2 >= -1.0:
            return
        bx0 = max(0, int(min(x0, x1, x2)))
        bx1 = min(W - 1, int(max(x0, x1, x2)))
        by0 = max(0, int(min(y0, y1, y2)))
        by1 = min(H - 1, int(max(y0, y1, y2)))
        if bx1 < bx0 or by1 < by0:
            return

        # Coarse-Z Bounding-Box Early Reject
        # 包围盒粗粒度 Z-Buffer 提前拒绝（若整个三角形最近深度都远于当前深度缓冲最大值，则直接跳过光栅化）
        z_slice = z_buf[by0:by1 + 1, bx0:bx1 + 1]
        tri_z_min = z0 if z0 < z1 else z1
        if z2 < tri_z_min:
            tri_z_min = z2
        if tri_z_min - 1e-4 >= float(z_slice.max()):
            return

        xs = xs_grid[bx0:bx1 + 1]
        ys = ys_grid[by0:by1 + 1]
        inv_a2 = 1.0 / a2

        # Separable 1D -> 2D Linear Barycentric Coordinates
        # 可分离 1D -> 2D 广播加速的线性重心坐标计算
        w0_x = ((y1 - y2) * inv_a2) * xs
        w0_y = ((x2 - x1) * inv_a2) * ys + ((x1 * y2 - y1 * x2) * inv_a2)
        w0_b = w0_x[None, :] + w0_y[:, None]

        w1_x = ((y2 - y0) * inv_a2) * xs
        w1_y = ((x0 - x2) * inv_a2) * ys + ((x2 * y0 - y2 * x0) * inv_a2)
        w1_b = w1_x[None, :] + w1_y[:, None]

        inside = (w0_b >= -1e-4) & (w1_b >= -1e-4) & (w0_b + w1_b <= 1.0001)
        if dither_phase:
            xs_i = np.arange(bx0, bx1 + 1, dtype=np.int32)
            ys_i = np.arange(by0, by1 + 1, dtype=np.int32)
            inside &= (((xs_i[None, :] + ys_i[:, None]) & 1) == 0)
        if not np.any(inside):
            return

        # Separable Z-buffer depth interpolation
        # 可分离 1D -> 2D 的 Z-Buffer 深度值高速插值与深度测试
        dz0 = z0 - z2
        dz1 = z1 - z2
        z_x = w0_x * dz0 + w1_x * dz1
        z_y = w0_y * dz0 + w1_y * dz1 + z2
        z_interp = z_x[None, :] + z_y[:, None]

        depth_pass = inside & (z_interp < z_slice)
        if not np.any(depth_pass):
            return

        z_slice[depth_pass] = z_interp[depth_pass]
        c_slice = color_buf[by0:by1 + 1, bx0:bx1 + 1]
        tris_drawn += 1

        if norm_rgb is not None:
            c_slice[depth_pass] = norm_rgb
        elif tex_lut is not None:
            w0_m = w0_b[depth_pass]
            w1_m = w1_b[depth_pass]
            w2_m = 1.0 - w0_m - w1_m
            if is_persp:
                q0 = w0_m * iw0
                q1 = w1_m * iw1
                q2 = w2_m * iw2
                inv_q = 1.0 / (q0 + q1 + q2)
                u_coords = (q0 * uv0[0] + q1 * uv1[0] + q2 * uv2[0]) * inv_q
                v_coords = (q0 * uv0[1] + q1 * uv1[1] + q2 * uv2[1]) * inv_q
            else:
                u_coords = w0_m * uv0[0] + w1_m * uv1[0] + w2_m * uv2[0]
                v_coords = w0_m * uv0[1] + w1_m * uv1[1] + w2_m * uv2[1]

            if use_bilinear:
                c_slice[depth_pass] = sample_texture_bilinear(tex_lut[s_idx], u_coords, v_coords)
            else:
                tx = (u_coords * TEX_SIZE).astype(np.int32) & TEX_MASK
                ty = (v_coords * TEX_SIZE).astype(np.int32) & TEX_MASK
                c_slice[depth_pass] = tex_lut[s_idx, ty, tx]
        else:
            c_slice[depth_pass] = f_col

        if wire_edges is not None:
            wire_edges.append(((x0, y0), (x1, y1), (x2, y2)))

    for fi in vis_indices:
        i0, i1, i2 = faces[fi]
        norm_rgb = None
        if normal_debug and normals_sub is not None:
            n = normals_sub[fi]
            norm_rgb = (int((n[0] * 0.5 + 0.5) * 255), int((n[1] * 0.5 + 0.5) * 255), int((n[2] * 0.5 + 0.5) * 255))
        f_col = prebaked_cols[fi] if prebaked_cols is not None else col_rgb
        rasterize_triangle(
            sx[i0], sy[i0], ndc_z[i0], inv_w[i0],
            sx[i1], sy[i1], ndc_z[i1], inv_w[i1],
            sx[i2], sy[i2], ndc_z[i2], inv_w[i2],
            uvs[i0], uvs[i1], uvs[i2],
            f_col, shade_indices[fi], norm_rgb
        )

    pts_v = np.ones((3, 4), dtype=np.float32)
    for fi in np.nonzero(crossing)[0]:
        i0, i1, i2 = faces[fi]
        norm_rgb = None
        if normal_debug and normals_sub is not None:
            n = normals_sub[fi]
            norm_rgb = (int((n[0] * 0.5 + 0.5) * 255), int((n[1] * 0.5 + 0.5) * 255), int((n[2] * 0.5 + 0.5) * 255))
        f_col = prebaked_cols[fi] if prebaked_cols is not None else col_rgb
        clipped = clip_triangle_near(
            v_view[i0], v_view[i1], v_view[i2],
            uvs[i0], uvs[i1], uvs[i2]
        )
        for cv0, cv1, cv2, cuv0, cuv1, cuv2 in clipped:
            pts_v[0, :3] = cv0
            pts_v[1, :3] = cv1
            pts_v[2, :3] = cv2
            pts_c = pts_v @ proj_mat.T
            ciw = 1.0 / np.where(np.abs(pts_c[:, 3]) < 1e-5, 1e-5, pts_c[:, 3])
            nx = pts_c[:, 0] * ciw
            ny = pts_c[:, 1] * ciw
            nz = pts_c[:, 2] * ciw
            csx = (nx + 1.0) * W_half
            csy = (1.0 - ny) * H_half
            rasterize_triangle(
                csx[0], csy[0], nz[0], ciw[0],
                csx[1], csy[1], nz[1], ciw[1],
                csx[2], csy[2], nz[2], ciw[2],
                cuv0, cuv1, cuv2,
                f_col, shade_indices[fi], norm_rgb
            )

    return tris_drawn

# =========================================================
# 5. MAZE GENERATION, COLLINEAR WALL MERGING & 2D DDA VISIBILITY
# 5. 递归回溯迷宫生成、共线墙体几何合并优化与 2D DDA 视线可见性预剔除
# =========================================================
DIRECTIONS = {
    "N": (0, -1, "S"),
    "E": (1, 0, "W"),
    "S": (0, 1, "N"),
    "W": (-1, 0, "E")
}
maze = []
wall_rectangles = []
static_maze_mesh = None
cached_mini_color = None
cached_mini_z = None

def generate_maze():
    global maze
    maze = [
        [
            {"walls": {"N": True, "E": True, "S": True, "W": True}, "visited": False}
            for _ in range(COLS)
        ]
        for _ in range(ROWS)
    ]
    stack = [START_CELL]
    sx, sy = START_CELL
    maze[sy][sx]["visited"] = True
    while stack:
        x, y = stack[-1]
        # Treat FINISH_CELL as a degree-1 leaf dead-end so no apples spawn behind it
        # 将终点格 FINISH_CELL 设为度为 1 的死胡同末端，确保不会在终点后方生成苹果
        if (x, y) == FINISH_CELL:
            stack.pop()
            continue
        neighbors = []
        for direction, (dx, dy, opposite) in DIRECTIONS.items():
            nx, ny = x + dx, y + dy
            if 0 <= nx < COLS and 0 <= ny < ROWS and not maze[ny][nx]["visited"]:
                neighbors.append((nx, ny, direction, opposite))
        if neighbors:
            nx, ny, direction, opposite = random.choice(neighbors)
            maze[y][x]["walls"][direction] = False
            maze[ny][nx]["walls"][opposite] = False
            maze[ny][nx]["visited"] = True
            stack.append((nx, ny))
        else:
            stack.pop()
    maze[FINISH_CELL[1]][FINISH_CELL[0]]["walls"]["E"] = False

def build_merged_maze_mesh(wall_thickness=WALL_THICKNESS, tex_lut=TEX_STONE_LUT, base_color=(200, 200, 200), unlit=False):
    """
    Merges contiguous collinear maze wall segments + encloses the east Finish Sanctuary.
    将同一条直线上的连续迷宫墙段合并为单个长方体网格以减少面片数，并构建东侧终点小圣殿的三面封闭外墙。
    """
    all_v, all_uv, all_f, all_bounds = [], [], [], []
    offset = 0
    cy = WALL_HEIGHT * 0.5
    max_span_len = 0.0

    for r in range(ROWS):
        c = 0
        while c < COLS:
            if maze[r][c]["walls"]["N"]:
                c0 = c
                while c < COLS and maze[r][c]["walls"]["N"]:
                    c += 1
                span = c - c0
                length = span * CELL + wall_thickness
                max_span_len = max(max_span_len, length)
                v, uv, f = create_box_data((c0 + c) * CELL * 0.5, cy, r * CELL, length, WALL_HEIGHT, wall_thickness, uv_x=span * 2.0, uv_y=1.0)
                all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
                b = [max(0, r - 1), min(ROWS, r + 1), c0, c]
                all_bounds.extend([b] * len(f))
            else:
                c += 1

    c = 0
    while c < COLS:
        if maze[ROWS - 1][c]["walls"]["S"]:
            c0 = c
            while c < COLS and maze[ROWS - 1][c]["walls"]["S"]:
                c += 1
            span = c - c0
            length = span * CELL + wall_thickness
            max_span_len = max(max_span_len, length)
            v, uv, f = create_box_data((c0 + c) * CELL * 0.5, cy, ROWS * CELL, length, WALL_HEIGHT, wall_thickness, uv_x=span * 2.0, uv_y=1.0)
            all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
            b = [ROWS - 1, ROWS, c0, c]
            all_bounds.extend([b] * len(f))
        else:
            c += 1

    for c in range(COLS):
        r = 0
        while r < ROWS:
            if maze[r][c]["walls"]["W"]:
                r0 = r
                while r < ROWS and maze[r][c]["walls"]["W"]:
                    r += 1
                span = r - r0
                length = span * CELL + wall_thickness
                max_span_len = max(max_span_len, length)
                v, uv, f = create_box_data(c * CELL, cy, (r0 + r) * CELL * 0.5, wall_thickness, WALL_HEIGHT, length, uv_x=span * 2.0, uv_y=1.0)
                all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
                b = [r0, r, max(0, c - 1), min(COLS, c + 1)]
                all_bounds.extend([b] * len(f))
            else:
                r += 1

    r = 0
    while r < ROWS:
        if maze[r][COLS - 1]["walls"]["E"]:
            r0 = r
            while r < ROWS and maze[r][COLS - 1]["walls"]["E"]:
                r += 1
            span = r - r0
            length = span * CELL + wall_thickness
            max_span_len = max(max_span_len, length)
            v, uv, f = create_box_data(COLS * CELL, cy, (r0 + r) * CELL * 0.5, wall_thickness, WALL_HEIGHT, length, uv_x=span * 2.0, uv_y=1.0)
            all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
            b = [r0, r, COLS - 1, COLS]
            all_bounds.extend([b] * len(f))
        else:
            r += 1

    # Enclosing 3-walled Finish Sanctuary Courtyard outside the East Exit
    # 在迷宫东侧出口外构建三面实体石墙合围的“终点小圣殿”庭院（北墙、南墙、正东封底墙）
    sanc_depth = SANCTUARY_X1 - SANCTUARY_X0
    sanc_width = SANCTUARY_Z1 - SANCTUARY_Z0
    sanc_cx = (SANCTUARY_X0 + SANCTUARY_X1) * 0.5
    sanc_cz = (SANCTUARY_Z0 + SANCTUARY_Z1) * 0.5
    sr0 = max(0, FINISH_CELL[1] - 2)
    sr1 = min(ROWS, FINISH_CELL[1] + 3)
    sanc_bound = [sr0, sr1, COLS - 2, COLS]

    # North Sanctuary Wall
    # 小圣殿北侧石墙
    v, uv, f = create_box_data(sanc_cx, cy, SANCTUARY_Z0, sanc_depth + wall_thickness, WALL_HEIGHT, wall_thickness, uv_x=4.4, uv_y=1.0)
    all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
    all_bounds.extend([sanc_bound] * len(f))

    # South Sanctuary Wall
    # 小圣殿南侧石墙
    v, uv, f = create_box_data(sanc_cx, cy, SANCTUARY_Z1, sanc_depth + wall_thickness, WALL_HEIGHT, wall_thickness, uv_x=4.4, uv_y=1.0)
    all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
    all_bounds.extend([sanc_bound] * len(f))

    # East Back Sanctuary Wall
    # 小圣殿正东封底石墙（彻底防止角色走出地图边界外）
    v, uv, f = create_box_data(SANCTUARY_X1, cy, sanc_cz, wall_thickness, WALL_HEIGHT, sanc_width + wall_thickness, uv_x=6.0, uv_y=1.0)
    all_v.append(v); all_uv.append(uv); all_f.append(f + offset); offset += len(v)
    all_bounds.extend([sanc_bound] * len(f))

    return Mesh(
        np.vstack(all_v),
        np.vstack(all_f),
        np.vstack(all_uv),
        tex_lut=tex_lut,
        base_color=base_color,
        unlit=unlit,
        is_static=True,
        bounding_pad=max_span_len * 0.5 + 30.0,
        cell_bounds=np.asarray(all_bounds, dtype=np.int32)
    )

def compute_visible_cells_2d(eye_x, eye_z, fwd_x, fwd_z, max_dist=460.0):
    """
    2D DDA grid raycaster to mark maze cells unoccluded by solid stone walls.
    使用 2D DDA 网格光线投射算法，提前标记未被石墙遮挡的可见迷宫格子（显著提升第一人称与低视角渲染帧率）。
    """
    vis = np.zeros((ROWS, COLS), dtype=bool)
    c0 = max(0, min(COLS - 1, int(eye_x // CELL)))
    r0 = max(0, min(ROWS - 1, int(eye_z // CELL)))
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = r0 + dr, c0 + dc
            if 0 <= rr < ROWS and 0 <= cc < COLS:
                vis[rr, cc] = True

    # Ensure Finish Sanctuary cells stay visible whenever standing near or inside it
    # 当玩家靠近或进入终点小圣殿区域时，强制保持小圣殿所在格网始终可见
    if eye_x >= MAZE_WIDTH - 2.5 * CELL:
        vis[max(0, FINISH_CELL[1] - 2):min(ROWS, FINISH_CELL[1] + 3), max(0, COLS - 2):COLS] = True

    base_ang = math.atan2(fwd_z, fwd_x)
    num_rays = 49
    half_spread = math.radians(68.0)
    step_ang = (2.0 * half_spread) / (num_rays - 1)
    for i in range(num_rays):
        ang = base_ang - half_spread + i * step_ang
        dx = math.cos(ang)
        dz = math.sin(ang)
        cx, cz = c0, r0
        vis[cz, cx] = True

        step_x = 1 if dx > 0 else -1
        step_z = 1 if dz > 0 else -1
        inv_dx = abs(CELL / dx) if abs(dx) > 1e-7 else 1e9
        inv_dz = abs(CELL / dz) if abs(dz) > 1e-7 else 1e9

        if dx > 0:
            t_max_x = ((cx + 1) * CELL - eye_x) / dx
        elif dx < 0:
            t_max_x = (eye_x - cx * CELL) / (-dx)
        else:
            t_max_x = 1e9

        if dz > 0:
            t_max_z = ((cz + 1) * CELL - eye_z) / dz
        elif dz < 0:
            t_max_z = (eye_z - cz * CELL) / (-dz)
        else:
            t_max_z = 1e9

        while min(t_max_x, t_max_z) <= max_dist:
            if t_max_x < t_max_z:
                wall_dir = "E" if step_x > 0 else "W"
                if maze[cz][cx]["walls"][wall_dir]:
                    break
                cx += step_x
                if not (0 <= cx < COLS):
                    break
                vis[cz, cx] = True
                t_max_x += inv_dx
            else:
                wall_dir = "S" if step_z > 0 else "N"
                if maze[cz][cx]["walls"][wall_dir]:
                    break
                cz += step_z
                if not (0 <= cz < ROWS):
                    break
                vis[cz, cx] = True
                t_max_z += inv_dz
    return vis

def get_minimap_matrices():
    total_w = SANCTUARY_X1 + 14.0
    cx = total_w * 0.5
    cz = MAZE_HEIGHT * 0.5
    V_mini = mat_look_at(
        np.array([cx, 380.0, cz + 0.5], dtype=np.float32),
        np.array([cx, 0.0, cz], dtype=np.float32)
    )
    P_mini = mat_orthographic(-cx, cx, -cz, cz, 10.0, 900.0)
    return V_mini, P_mini, P_mini @ V_mini

def build_minimap_static_cache():
    """
    Renders a high-contrast 3D orthographic maze + sanctuary cache once per level (0 ms/frame overhead).
    每关仅在初始化时预渲染一次高对比度 3D 正交小地图静态底图（包含迷宫墙体与小圣殿地面），每帧复用零额外开销。
    """
    global cached_mini_color, cached_mini_z, cached_mini_scaled
    V_mini, P_mini, vp_mini = get_minimap_matrices()
    cached_mini_color = np.empty((MINI_H, MINI_W, 3), dtype=np.uint8)
    cached_mini_color[:] = (22, 58, 30)
    cached_mini_z = np.full((MINI_H, MINI_W), np.inf, dtype=np.float32)
    I = mat_identity()

    minimap_wall_mesh = build_merged_maze_mesh(
        wall_thickness=16.0, tex_lut=None, base_color=(232, 236, 242), unlit=True
    )
    render_mesh(minimap_wall_mesh, I, V_mini, P_mini, cached_mini_color, cached_mini_z, MINI_XS_GRID, MINI_YS_GRID, far_dist=900.0, is_persp=False, vp_mat=vp_mini)
    render_mesh(SANCTUARY_FLOOR_MESH, I, V_mini, P_mini, cached_mini_color, cached_mini_z, MINI_XS_GRID, MINI_YS_GRID, far_dist=900.0, override_color=(122, 34, 48), is_persp=False, vp_mat=vp_mini)
    render_mesh(MINIMAP_GROUND_MESH, I, V_mini, P_mini, cached_mini_color, cached_mini_z, MINI_XS_GRID, MINI_YS_GRID, far_dist=900.0, is_persp=False, vp_mat=vp_mini)
    cached_mini_scaled = None

def cell_center(cell):
    x, y = cell
    return np.array([x * CELL + CELL / 2.0, y * CELL + CELL / 2.0], dtype=float)

def get_finish_flag_pos():
    """
    Returns exact 2D ground coordinates of the checkered finish flag inside the Finish Sanctuary.
    返回终点小圣殿内部黑白格终点旗帜的精确 2D 地面碰撞中心坐标。
    """
    return np.array([SANCTUARY_X1 - 24.0, SANCTUARY_Z_CENTER], dtype=float)

def get_wall_rectangles():
    walls = []
    half = WALL_THICKNESS // 2
    thickness = WALL_THICKNESS
    for y in range(ROWS):
        for x in range(COLS):
            px = x * CELL
            py = y * CELL
            cell = maze[y][x]["walls"]
            if cell["N"]:
                walls.append(pygame.Rect(px - half, py - half, CELL + thickness, thickness))
            if cell["W"]:
                walls.append(pygame.Rect(px - half, py - half, thickness, CELL + thickness))
            if cell["E"] and x == COLS - 1:
                walls.append(pygame.Rect(px + CELL - half, py - half, thickness, CELL + thickness))
            if cell["S"] and y == ROWS - 1:
                walls.append(pygame.Rect(px - half, py + CELL - half, CELL + thickness, thickness))

    # Enclosed Finish Sanctuary 3 Outer Walls
    # 为终点小圣殿的三面外围石墙添加 2D 碰撞矩形（防止角色走出地图外）
    sanc_depth = int(SANCTUARY_X1 - SANCTUARY_X0)
    sanc_width = int(SANCTUARY_Z1 - SANCTUARY_Z0)
    walls.append(pygame.Rect(int(SANCTUARY_X0) - half, int(SANCTUARY_Z0) - half, sanc_depth + thickness, thickness))
    walls.append(pygame.Rect(int(SANCTUARY_X0) - half, int(SANCTUARY_Z1) - half, sanc_depth + thickness, thickness))
    walls.append(pygame.Rect(int(SANCTUARY_X1) - half, int(SANCTUARY_Z0) - half, thickness, sanc_width + thickness))
    return walls

def get_sanctuary_gate_rect():
    half = WALL_THICKNESS // 2
    return pygame.Rect(int(SANCTUARY_X0) - half, int(SANCTUARY_Z_CENTER - CELL * 0.5), WALL_THICKNESS, int(CELL))

def circle_hits_wall(pos, radius):
    for wall in wall_rectangles:
        closest_x = max(wall.left, min(pos[0], wall.right))
        closest_y = max(wall.top, min(pos[1], wall.bottom))
        dx = pos[0] - closest_x
        dy = pos[1] - closest_y
        if dx * dx + dy * dy < radius * radius:
            return True
    if collected_medals < TOTAL_MEDALS:
        gate = get_sanctuary_gate_rect()
        closest_x = max(gate.left, min(pos[0], gate.right))
        closest_y = max(gate.top, min(pos[1], gate.bottom))
        dx = pos[0] - closest_x
        dy = pos[1] - closest_y
        if dx * dx + dy * dy < radius * radius:
            return True
    return False

def compute_forward_wall_limit(wx, wz, fwd_x, fwd_z, max_range):
    """
    Clips forward weapon beams/flames at the first solid maze or sanctuary wall encountered.
    沿主角前方发射射线步进检测，在遇到第一堵迷宫石墙或圣殿能量闸门时截断激光/火焰射程（防止穿墙攻击）。
    """
    dist = 6.0
    step = 4.0
    while dist <= max_range:
        pt = (wx + fwd_x * dist, wz + fwd_z * dist)
        if circle_hits_wall(pt, 3.0):
            return max(6.0, dist - 2.0)
        dist += step
    return max_range

def move_player(direction, dt):
    global position
    movement = direction * BALL_SPEED * dt
    max_step = max(2.0, WALL_THICKNESS / 2.0)
    steps = max(1, math.ceil(max(abs(movement[0]), abs(movement[1])) / max_step))
    step_x = movement[0] / steps
    step_y = movement[1] / steps
    for _ in range(steps):
        new_x = position.copy()
        new_x[0] += step_x
        if not circle_hits_wall(new_x, BALL_RADIUS):
            position[0] = new_x[0]
        new_y = position.copy()
        new_y[1] += step_y
        if not circle_hits_wall(new_y, BALL_RADIUS):
            position[1] = new_y[1]

# =========================================================
# 6. GAME ENTITIES, 3D PARTICLES, WEAPON ABILITIES & CROW PHASING
# 6. 游戏实体更新、3D 物理粒子系统、主角右键战斗技能与乌鸦相位化机制
# =========================================================
def add_particle(particle):
    particles.append(particle)
    if len(particles) > MAX_PARTICLES:
        del particles[:len(particles) - MAX_PARTICLES]

def create_spark(pos_2d, y_height=6.0, color=(255, 185, 35)):
    angle = random.uniform(0, 2 * math.pi)
    speed = random.uniform(25, 110)
    vel = np.array([
        math.cos(angle) * speed,
        random.uniform(25, 85),
        math.sin(angle) * speed
    ], dtype=np.float32)
    life = random.uniform(0.35, 0.75)
    add_particle({
        "pos": np.array([pos_2d[0], y_height, pos_2d[1]], dtype=np.float32),
        "vel": vel,
        "life": life,
        "max_life": life,
        "scale": random.uniform(0.6, 1.1),
        "color": color,
        "gravity": 140.0
    })

def create_burst_particles(pos_3d, colors, count=18, speed_min=45.0, speed_max=150.0, gravity=120.0):
    for _ in range(count):
        theta = random.uniform(0, 2 * math.pi)
        phi = random.uniform(0.15, math.pi * 0.85)
        speed = random.uniform(speed_min, speed_max)
        vel = np.array([
            math.sin(phi) * math.cos(theta) * speed,
            math.cos(phi) * speed * 0.7 + 25.0,
            math.sin(phi) * math.sin(theta) * speed
        ], dtype=np.float32)
        life = random.uniform(0.28, 0.62)
        add_particle({
            "pos": np.array(pos_3d, dtype=np.float32),
            "vel": vel,
            "life": life,
            "max_life": life,
            "scale": random.uniform(0.75, 1.35),
            "color": random.choice(colors),
            "gravity": gravity
        })

def create_firework_3d(pos_3d):
    for _ in range(random.randint(40, 60)):
        theta = random.uniform(0, 2 * math.pi)
        phi = random.uniform(0.15, math.pi * 0.85)
        speed = random.uniform(70, 220)
        vel = np.array([
            math.sin(phi) * math.cos(theta) * speed,
            abs(math.cos(phi)) * speed * 0.9 + 50.0,
            math.sin(phi) * math.sin(theta) * speed
        ], dtype=np.float32)
        life = random.uniform(0.7, 1.35)
        add_particle({
            "pos": np.array(pos_3d, dtype=np.float32),
            "vel": vel,
            "life": life,
            "max_life": life,
            "scale": random.uniform(0.9, 1.6),
            "color": random.choice(FIREWORK_COLORS),
            "gravity": 190.0
        })

def fire_sanctuary_cannons():
    """
    Fires celebratory 3D fireworks from both corner cannons inside the Finish Sanctuary.
    触发终点小圣殿内两侧角落黄铜礼炮向空中喷射 3D 庆祝烟花。
    """
    for cx, cz in CANNON_POSITIONS:
        create_firework_3d(np.array([cx - 6.0, 22.0, cz], dtype=np.float32))

def update_particles(dt):
    alive = []
    for p in particles:
        p["vel"][1] -= p["gravity"] * dt
        p["pos"] += p["vel"] * dt
        p["vel"] *= 0.97 ** (dt * FPS)
        p["life"] -= dt
        if p["life"] > 0 and p["pos"][1] >= 0.0:
            alive.append(p)
    particles[:] = alive

def stun_crow(enemy, hit_y=ENEMY_FLIGHT_Y):
    """
    Puts a crow into an in-place ethereal phased state so the hero can pass through safely.
    将命中的乌鸦置入原地冰蓝半透明“相位虚化”定身状态（持续 4.5 秒），期间主角可安全穿过。
    """
    was_active = enemy["stun_timer"] <= 0.0
    enemy["stun_timer"] = CROW_STUN_DURATION
    if was_active:
        create_burst_particles(
            [float(enemy["pos"][0]), hit_y, float(enemy["pos"][1])],
            [(120, 235, 255), (210, 250, 255), (150, 190, 255)],
            count=20, speed_min=35.0, speed_max=115.0, gravity=40.0
        )

def trigger_hero_right_click_ability():
    """
    Fires hero-specific forward attack on Right Mouse Button (TANK, DRAGON, UFO).
    响应鼠标右键触发当前主角的专属攻击技能（坦克发射炮弹、火龙喷射烈焰、飞碟发射汇聚激光）。
    """
    global ability_cooldown, tank_recoil, dragon_breath_timer, ufo_laser_timer
    if ability_cooldown > 0.0:
        return
    wx, wz = float(position[0]), float(position[1])
    jh = get_jump_height()
    fwd_x = math.sin(hero_yaw)
    fwd_z = math.cos(hero_yaw)

    if hero_index == 2:
        # TANK: Fire forward cannon shell
        # 坦克：触发炮管后坐力并向前发射一枚高速 3D 炮弹
        ability_cooldown = 0.60
        tank_recoil = 1.0
        muzzle_x = wx + fwd_x * 19.0
        muzzle_z = wz + fwd_z * 19.0
        muzzle_y = 11.4 + jh
        tank_shells.append({
            "pos": np.array([muzzle_x, muzzle_y, muzzle_z], dtype=np.float32),
            "dir": np.array([fwd_x, 0.0, fwd_z], dtype=np.float32),
            "speed": 430.0,
            "traveled": 0.0,
            "max_range": TANK_MAX_RANGE,
        })
        create_burst_particles(
            [muzzle_x, muzzle_y, muzzle_z],
            [(255, 215, 70), (255, 135, 30)],
            count=12, speed_min=35.0, speed_max=95.0, gravity=60.0
        )

    elif hero_index == 3:
        # DRAGON: Breathe forward cone of fire
        # 飞龙：向前喷吐锥形 3D 烈焰吐息
        ability_cooldown = 0.72
        dragon_breath_timer = 0.42
        mouth_x = wx + fwd_x * 14.0
        mouth_z = wz + fwd_z * 14.0
        mouth_y = 17.5 + jh
        create_burst_particles(
            [mouth_x, mouth_y, mouth_z],
            [(255, 235, 90), (255, 120, 25), (255, 65, 20)],
            count=14, speed_min=65.0, speed_max=145.0, gravity=25.0
        )

    elif hero_index == 4:
        # UFO: Converging beams from 6 orbiting rim orbs -> merged forward laser beam
        # 飞碟：碟身边缘 6 颗环绕光球向正前方焦点汇聚并合成高能激光束
        ability_cooldown = 0.82
        ufo_laser_timer = 0.45
        focus_x = wx + fwd_x * 20.0
        focus_z = wz + fwd_z * 20.0
        focus_y = 10.5 + jh
        create_burst_particles(
            [focus_x, focus_y, focus_z],
            [(95, 245, 255), (225, 255, 255)],
            count=14, speed_min=35.0, speed_max=95.0, gravity=15.0
        )

def check_forward_beam_hits(wx, wz, fwd_x, fwd_z, eff_dist, half_width, beam_y):
    """
    Checks if any active crow lies within a forward attack corridor [0, eff_dist].
    计算点到前方攻击射线走廊 [0, eff_dist] 的垂直距离，判定火龙吐息或飞碟激光是否命中巡逻乌鸦。
    """
    hit_radius = ENEMY_RADIUS + half_width
    hit_r_sq = hit_radius * hit_radius
    for enemy in enemies:
        if abs(beam_y - ENEMY_FLIGHT_Y) > 14.5:
            continue
        bx = float(enemy["pos"][0])
        bz = float(enemy["pos"][1])
        dx = bx - wx
        dz = bz - wz
        proj = dx * fwd_x + dz * fwd_z
        if proj < -4.0 or proj > eff_dist + 6.0:
            continue
        clamped = max(0.0, min(eff_dist, proj))
        cx = wx + fwd_x * clamped
        cz = wz + fwd_z * clamped
        dist_sq = (bx - cx) * (bx - cx) + (bz - cz) * (bz - cz)
        if dist_sq <= hit_r_sq:
            stun_crow(enemy, hit_y=beam_y)

def update_hero_abilities(dt):
    global ability_cooldown, tank_recoil, dragon_breath_timer, ufo_laser_timer
    if ability_cooldown > 0.0:
        ability_cooldown = max(0.0, ability_cooldown - dt)
    if tank_recoil > 0.0:
        tank_recoil = max(0.0, tank_recoil - dt * 3.8)

    wx, wz = float(position[0]), float(position[1])
    jh = get_jump_height()
    fwd_x = math.sin(hero_yaw)
    fwd_z = math.cos(hero_yaw)

    # 1. Update flying Tank Cannon Shells
    # 1. 逐子步更新飞行中的坦克炮弹，检测撞墙、到达最大射程或命中乌鸦后的范围爆炸
    alive_shells = []
    for shell in tank_shells:
        step_dist = shell["speed"] * dt
        sub_steps = max(1, int(math.ceil(step_dist / 5.0)))
        sub_len = step_dist / sub_steps
        detonated = False
        for _ in range(sub_steps):
            shell["pos"] += shell["dir"] * sub_len
            shell["traveled"] += sub_len
            sx, sy, sz = float(shell["pos"][0]), float(shell["pos"][1]), float(shell["pos"][2])

            if shell["traveled"] >= shell["max_range"] or circle_hits_wall((sx, sz), 3.8):
                detonated = True
                break

            for enemy in enemies:
                dx = sx - float(enemy["pos"][0])
                dz = sz - float(enemy["pos"][1])
                if abs(sy - ENEMY_FLIGHT_Y) <= 14.0 and (dx * dx + dz * dz) <= (ENEMY_RADIUS + 8.0) ** 2:
                    detonated = True
                    break
            if detonated:
                break

        if detonated:
            sx, sy, sz = float(shell["pos"][0]), float(shell["pos"][1]), float(shell["pos"][2])
            create_burst_particles(
                [sx, sy, sz],
                [(255, 220, 75), (255, 130, 25), (255, 65, 20)],
                count=24, speed_min=45.0, speed_max=155.0, gravity=110.0
            )
            for enemy in enemies:
                dx = sx - float(enemy["pos"][0])
                dz = sz - float(enemy["pos"][1])
                if abs(sy - ENEMY_FLIGHT_Y) <= 15.5 and (dx * dx + dz * dz) <= (ENEMY_RADIUS + 20.0) ** 2:
                    stun_crow(enemy, hit_y=sy)
        else:
            if random.random() < 0.65:
                create_spark((float(shell["pos"][0]), float(shell["pos"][2])), y_height=float(shell["pos"][1]))
            alive_shells.append(shell)
    tank_shells[:] = alive_shells

    # 2. Update Dragon Fire Breath stream
    # 2. 更新飞龙火焰吐息的火焰粒子喷射与前方命中检测
    if dragon_breath_timer > 0.0:
        dragon_breath_timer = max(0.0, dragon_breath_timer - dt)
        if hero_index == 3:
            mouth_x = wx + fwd_x * 13.0
            mouth_z = wz + fwd_z * 13.0
            mouth_y = 17.2 + jh
            eff_dist = compute_forward_wall_limit(mouth_x, mouth_z, fwd_x, fwd_z, DRAGON_MAX_RANGE)
            check_forward_beam_hits(mouth_x, mouth_z, fwd_x, fwd_z, eff_dist, half_width=10.5, beam_y=mouth_y)
            for _ in range(3):
                spread = random.uniform(-0.16, 0.16)
                ang = hero_yaw + spread
                spd = min(eff_dist * 3.1, random.uniform(220.0, 380.0))
                vel = np.array([math.sin(ang) * spd, random.uniform(-12.0, 22.0), math.cos(ang) * spd], dtype=np.float32)
                life = max(0.12, min(0.36, eff_dist / max(120.0, spd)))
                add_particle({
                    "pos": np.array([mouth_x, mouth_y, mouth_z], dtype=np.float32),
                    "vel": vel,
                    "life": life,
                    "max_life": life,
                    "scale": random.uniform(1.1, 1.8),
                    "color": random.choice([(255, 235, 95), (255, 145, 30), (245, 65, 20)]),
                    "gravity": -18.0
                })

    # 3. Update UFO Converging Laser Beam
    # 3. 更新飞碟汇聚激光束的命中检测与末端电火花效果
    if ufo_laser_timer > 0.0:
        ufo_laser_timer = max(0.0, ufo_laser_timer - dt)
        if hero_index == 4:
            focus_x = wx + fwd_x * 20.0
            focus_z = wz + fwd_z * 20.0
            focus_y = 10.5 + jh
            eff_dist = compute_forward_wall_limit(focus_x, focus_z, fwd_x, fwd_z, UFO_MAX_RANGE)
            check_forward_beam_hits(focus_x, focus_z, fwd_x, fwd_z, eff_dist, half_width=7.5, beam_y=focus_y)
            tip_x = focus_x + fwd_x * eff_dist
            tip_z = focus_z + fwd_z * eff_dist
            if random.random() < 0.7:
                create_burst_particles(
                    [tip_x, focus_y, tip_z],
                    [(85, 242, 255), (225, 255, 255)],
                    count=2, speed_min=25.0, speed_max=75.0, gravity=20.0
                )

def generate_water_holes():
    global water_holes, water_hole_cells
    water_holes = []
    water_hole_cells = set()
    available = [
        (x, y) for y in range(ROWS) for x in range(COLS)
        if (x, y) != START_CELL and (x, y) != FINISH_CELL
    ]
    random.shuffle(available)
    for cell in available[:WATER_HOLE_COUNT]:
        water_hole_cells.add(cell)
        water_holes.append({
            "pos": cell_center(cell),
            "phase": random.uniform(0, 2 * math.pi)
        })

def check_water_collision():
    if jump_y_offset > 4.0:
        return False
    for hole in water_holes:
        if np.linalg.norm(position - hole["pos"]) < BALL_RADIUS + WATER_HOLE_RADIUS:
            reset_ball()
            return True
    return False

enemies = []
def get_available_neighbors(cell):
    x, y = cell
    neighbors = []
    for direction, (dx, dy, _) in DIRECTIONS.items():
        if not maze[y][x]["walls"][direction]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < COLS and 0 <= ny < ROWS:
                neighbors.append((nx, ny))
    return neighbors

def generate_enemies():
    global enemies
    enemies = []
    enemy_count = min(2 + level, 8)
    available = [
        (x, y) for y in range(ROWS) for x in range(COLS)
        if (x, y) != START_CELL and (x, y) != FINISH_CELL and (x, y) not in water_hole_cells
    ]
    random.shuffle(available)
    for cell in available[:enemy_count]:
        neighbors = get_available_neighbors(cell)
        if not neighbors:
            continue
        enemies.append({
            "cell": cell,
            "target": random.choice(neighbors),
            "previous": cell,
            "pos": cell_center(cell),
            "speed": ENEMY_SPEED + random.uniform(-10, 20),
            "yaw": 0.0,
            "stun_timer": 0.0,
        })

def update_enemies(dt):
    for enemy in enemies:
        if enemy["stun_timer"] > 0.0:
            enemy["stun_timer"] = max(0.0, enemy["stun_timer"] - dt)
            continue
        current = enemy["pos"]
        target = cell_center(enemy["target"])
        direction = target - current
        distance = np.linalg.norm(direction)
        if distance <= 2.0:
            enemy["pos"] = target.copy()
            enemy["previous"] = enemy["cell"]
            enemy["cell"] = enemy["target"]
            neighbors = get_available_neighbors(enemy["cell"])
            if neighbors:
                alternatives = [n for n in neighbors if n != enemy["previous"]]
                enemy["target"] = random.choice(alternatives if alternatives else neighbors)
        else:
            direction /= distance
            enemy["yaw"] = math.atan2(direction[0], direction[1])
            movement = enemy["speed"] * dt
            if movement >= distance:
                enemy["pos"] = target.copy()
            else:
                enemy["pos"] += direction * movement

def get_jump_height():
    return jump_y_offset

def check_enemy_collision():
    hero_x, hero_z = float(position[0]), float(position[1])
    hero_y = GROUND_Y + 1.5 + jump_y_offset
    horiz_limit = BALL_RADIUS + ENEMY_RADIUS
    vert_limit = 12.5
    for enemy in enemies:
        if enemy["stun_timer"] > 0.0:
            continue
        dx = hero_x - float(enemy["pos"][0])
        dz = hero_z - float(enemy["pos"][1])
        dy = abs(hero_y - ENEMY_FLIGHT_Y)
        if dy < vert_limit and (dx * dx + dz * dz) < horiz_limit * horiz_limit:
            reset_ball()
            return True
    return False

medals = []
def generate_medals():
    """
    Generates 4 spatially dispersed apples (>=6 cells apart, away from spawn) so every apple is distinct.
    生成 4 颗空间分散分布的苹果（3 颗红苹果 + 1 颗金苹果），强制两两间距至少 6～7 个格子且远离出生点，防止一次误吸多颗。
    """
    global medals
    medals = []
    candidates = [
        (x, y) for y in range(ROWS) for x in range(COLS)
        if (x, y) not in (START_CELL, FINISH_CELL)
        and (x, y) not in water_hole_cells
        and (abs(x - START_CELL[0]) + abs(y - START_CELL[1])) >= 4
        and (abs(x - FINISH_CELL[0]) + abs(y - FINISH_CELL[1])) >= 2
    ]
    chosen_cells = []
    for min_dist in (7, 6, 5, 4, 3, 1):
        chosen_cells = []
        pool = candidates[:]
        random.shuffle(pool)
        for cell in pool:
            if all((abs(cell[0] - c[0]) + abs(cell[1] - c[1])) >= min_dist for c in chosen_cells):
                chosen_cells.append(cell)
                if len(chosen_cells) == TOTAL_MEDALS:
                    break
        if len(chosen_cells) == TOTAL_MEDALS:
            break

    rewards = [
        ("silver", SILVER_VALUE),
        ("silver", SILVER_VALUE),
        ("silver", SILVER_VALUE),
        ("gold", GOLD_VALUE),
    ]
    for idx_m, (cell, (medal_type, value)) in enumerate(zip(chosen_cells, rewards)):
        medals.append({
            "pos": cell_center(cell),
            "type": medal_type,
            "value": value,
            "collected": False,
            "pedestal_idx": idx_m,
        })

def update_medals(t_now):
    global score, collected_medals, finish_locked_hint
    hero_3d = np.array([position[0], GROUND_Y + 1.5 + jump_y_offset, position[1]], dtype=np.float32)
    for medal in medals:
        if medal["collected"]:
            continue
        mx, mz = float(medal["pos"][0]), float(medal["pos"][1])
        bob = math.sin(t_now * 3.2 + mx * 0.05) * 2.5
        apple_3d = np.array([mx, 13.0 + bob, mz], dtype=np.float32)
        if np.linalg.norm(hero_3d - apple_3d) < BALL_RADIUS + 9.5:
            medal["collected"] = True
            score += medal["value"]
            collected_medals += 1
            burst_cols = (
                [(255, 215, 45), (255, 245, 140), (255, 165, 30)]
                if medal["type"] == "gold"
                else [(255, 65, 85), (255, 155, 175), (255, 220, 90)]
            )
            create_burst_particles([mx, 14.0, mz], burst_cols, count=22, speed_min=40.0, speed_max=135.0, gravity=90.0)

            # Light up corresponding resonance pedestal inside the Finish Sanctuary
            # 同步点亮终点小圣殿内对应编号的苹果共鸣底座，并产生粒子爆闪
            px, pz = PEDESTAL_POSITIONS[medal["pedestal_idx"]]
            create_burst_particles([px, 21.0, pz], burst_cols, count=14, speed_min=25.0, speed_max=80.0, gravity=45.0)

            # Unlock the Sanctuary Energy Gate when all 4 apples are collected
            # 当集齐全部 4 颗苹果时，炸裂消散入口能量激光闸门并敞开小圣殿大门
            if collected_medals == TOTAL_MEDALS:
                finish_locked_hint = False
                create_burst_particles(
                    [SANCTUARY_X0 + 2.0, 18.0, SANCTUARY_Z_CENTER],
                    [(70, 255, 145), (255, 215, 55), (140, 255, 210)],
                    count=32, speed_min=55.0, speed_max=165.0, gravity=75.0
                )

def reset_ball():
    global spark_timer, jump_y_offset, vertical_vel, jump_cooldown, jump_buffer, hero_yaw
    global ability_cooldown, tank_recoil, dragon_breath_timer, ufo_laser_timer, finish_locked_hint
    position[:] = START_POSITION
    hero_yaw = math.pi * 0.5
    spark_timer = 0.0
    jump_y_offset = 0.0
    vertical_vel = 0.0
    jump_cooldown = 0.0
    jump_buffer = 0.0
    ability_cooldown = 0.0
    tank_recoil = 0.0
    dragon_breath_timer = 0.0
    ufo_laser_timer = 0.0
    finish_locked_hint = False
    tank_shells.clear()

def start_jump():
    global vertical_vel, jump_cooldown, jump_buffer
    if jump_y_offset <= 0.0 and jump_cooldown <= 0.0:
        vertical_vel = JUMP_VELOCITY
        jump_cooldown = JUMP_COOLDOWN
        jump_buffer = 0.0
    else:
        jump_buffer = JUMP_BUFFER_TIME

def generate_level():
    global collected_medals, spark_timer, wall_rectangles, static_maze_mesh, start_time
    global victory_timer, victory_volley_stage
    reset_ball()
    collected_medals = 0
    spark_timer = 0.0
    victory_timer = 0.0
    victory_volley_stage = 0
    particles.clear()
    generate_maze()
    wall_rectangles = get_wall_rectangles()
    static_maze_mesh = build_merged_maze_mesh()
    build_minimap_static_cache()
    generate_water_holes()
    generate_medals()
    generate_enemies()
    start_time = time.time()

def check_finish(dt):
    global level, finish_locked_hint, victory_timer, victory_volley_stage
    if victory_timer > 0.0:
        victory_timer = max(0.0, victory_timer - dt)
        if victory_volley_stage == 0 and victory_timer <= 0.82:
            victory_volley_stage = 1
            fire_sanctuary_cannons()
        elif victory_volley_stage == 1 and victory_timer <= 0.42:
            victory_volley_stage = 2
            fire_sanctuary_cannons()
        if victory_timer <= 0.0:
            level += 1
            generate_level()
        return

    if collected_medals < TOTAL_MEDALS:
        # Show locked hint when standing right outside the Sanctuary Energy Gate
        # 当未集齐 4 颗苹果且玩家站在小圣殿能量闸门外时，在顶部横幅显示提示信息
        gate_pos = np.array([SANCTUARY_X0 - 14.0, SANCTUARY_Z_CENTER], dtype=float)
        finish_locked_hint = (np.linalg.norm(position - gate_pos) < 24.0)
    else:
        finish_locked_hint = False
        if np.linalg.norm(position - get_finish_flag_pos()) < FINISH_TRIGGER_RADIUS:
            victory_timer = 1.25
            victory_volley_stage = 0
            fire_sanctuary_cannons()
            create_firework_3d(np.array([SANCTUARY_X1 - 24.0, 40.0, SANCTUARY_Z_CENTER], dtype=np.float32))

# =========================================================
# 7. CAMERA SETUP & SYNCHRONIZED FOG / FAR-PLANE CURVE
# 7. 多视角相机系统（5 种预设 + 透视/正交切换）与同步雾效裁剪曲线
# =========================================================
def compute_fog_range(aim_dist, zoom, persp_mode):
    """
    Synchronized fog range so subtle mist starts near the hero and hits 100% sky before far_d.
    计算与相机缩放和远裁剪面同步的雾效起止距离，使薄雾从主角周围渐起并在远裁剪面之前平滑融于天空背景。
    """
    if persp_mode:
        fog_start = max(40.0, aim_dist - 55.0)
        fog_end = fog_start + (260.0 + 75.0 * zoom)
        fog_far = fog_end + 25.0
    else:
        fog_start = max(80.0, aim_dist - 40.0)
        fog_end = fog_start + (300.0 + 90.0 * zoom)
        fog_far = max(FAR_PLANE_ORTHO, fog_end + 120.0)
    return fog_start, fog_end, fog_far

def get_camera_matrices(preset, persp_mode, aspect):
    wx, wz = float(position[0]), float(position[1])
    jh = get_jump_height()

    if preset == 0:
        # Preset 1: Orbit 3rd-Person Follow Camera
        # 预设 1（按 1 键）：自由环绕第三人称跟随相机（支持 Q/E 360° 旋转、I/K 俯仰与滚轮缩放）
        base_dist = 168.0 * camera_zoom
        base_h = (148.0 + camera_pitch_offset * 120.0) * camera_zoom
        base_h = max(35.0, min(420.0, base_h))
        eye = np.array([
            wx + math.sin(camera_yaw) * base_dist,
            base_h + jh * 0.35,
            wz + math.cos(camera_yaw) * base_dist
        ], dtype=np.float32)
        target = np.array([wx, 12.0 + jh * 0.45, wz], dtype=np.float32)
        fov_deg = 60.0
        aim_dist = max(40.0, float(np.linalg.norm(target - eye)))
        _, fog_end, fog_far = compute_fog_range(aim_dist, camera_zoom, persp_mode)
        far_d = fog_far if persp_mode else FAR_PLANE_ORTHO
        fwd_x, fwd_z = -math.sin(camera_yaw), -math.cos(camera_yaw)
        max_r = min(far_d * 0.96, fog_end + 10.0) if (fog_enabled and debug_mode == 0) else (far_d * 0.96)
        vis_cells = compute_visible_cells_2d(float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r) if (persp_mode and eye[1] < WALL_HEIGHT - 2.0) else None
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r, 0.45, vis_cells) if persp_mode else None

    elif preset == 1:
        # Preset 2: Elevated Garden Overview Camera (clamped inside maze bounds to avoid empty outer margin)
        # 预设 2（按 2 键）：高空俯瞰花园相机（钳制瞄准点在迷宫内侧，消除靠近西边缘时的墙外大片空白）
        safe_wx = max(5.2 * CELL, min((COLS - 1.5) * CELL, wx))
        safe_wz = max(3.5 * CELL, min((ROWS - 3.5) * CELL, wz))
        base_dist = 92.0 * camera_zoom
        base_h = (290.0 + camera_pitch_offset * 140.0) * camera_zoom
        base_h = max(110.0, min(560.0, base_h))
        eye = np.array([
            safe_wx + math.sin(camera_yaw) * base_dist,
            base_h,
            safe_wz + math.cos(camera_yaw) * base_dist
        ], dtype=np.float32)
        target = np.array([
            safe_wx - math.sin(camera_yaw) * 14.0,
            10.0,
            safe_wz - math.cos(camera_yaw) * 14.0
        ], dtype=np.float32)
        fov_deg = 58.0
        aim_dist = max(40.0, float(np.linalg.norm(target - eye)))
        _, fog_end, fog_far = compute_fog_range(aim_dist, camera_zoom, persp_mode)
        far_d = max(FAR_PLANE_OVERHEAD, fog_far) if persp_mode else FAR_PLANE_ORTHO
        fwd_x, fwd_z = -math.sin(camera_yaw), -math.cos(camera_yaw)
        max_r = min(far_d * 0.96, fog_end + 10.0) if (fog_enabled and debug_mode == 0) else (far_d * 0.96)
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r, 0.0, None) if persp_mode else None

    elif preset == 2:
        # Preset 3: 1st-Person Camera
        # 预设 3（按 3 键）：第一人称沉浸式迷宫视角（隐藏主角自身模型，启用 2D DDA 墙体遮挡剔除）
        fwd_x = math.sin(hero_yaw)
        fwd_z = math.cos(hero_yaw)
        eye = np.array([wx + fwd_x * 2.5, 15.0 + jh, wz + fwd_z * 2.5], dtype=np.float32)
        target = np.array([
            wx + fwd_x * 60.0,
            14.0 + jh * 0.85 + camera_pitch_offset * 38.0,
            wz + fwd_z * 60.0
        ], dtype=np.float32)
        fov_deg = 68.0
        aim_dist = 110.0
        _, fog_end, fog_far = compute_fog_range(aim_dist, 1.0, persp_mode)
        far_d = fog_far if persp_mode else FAR_PLANE_ORTHO
        max_r = min(far_d * 0.96, fog_end + 10.0) if (fog_enabled and debug_mode == 0) else (far_d * 0.96)
        vis_cells = compute_visible_cells_2d(float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r) if (persp_mode and eye[1] < WALL_HEIGHT - 2.0) else None
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r, 0.50, vis_cells) if persp_mode else None

    elif preset == 3:
        # Preset 4: Fixed Behind-the-Back 3rd-Person Chase Camera
        # 预设 4（按 4 键）：固定追尾第三人称越肩视角（相机始终锁定在主角正后方）
        fwd_x = math.sin(hero_yaw)
        fwd_z = math.cos(hero_yaw)
        base_dist = 48.0 * camera_zoom
        base_h = (46.0 + camera_pitch_offset * 45.0) * camera_zoom
        base_h = max(22.0, min(140.0, base_h))
        eye = np.array([
            wx - fwd_x * base_dist,
            base_h + jh * 0.55,
            wz - fwd_z * base_dist
        ], dtype=np.float32)
        target = np.array([
            wx + fwd_x * 40.0,
            14.0 + jh * 0.65,
            wz + fwd_z * 40.0
        ], dtype=np.float32)
        fov_deg = 64.0
        aim_dist = max(40.0, float(np.linalg.norm(target - eye)))
        _, fog_end, fog_far = compute_fog_range(aim_dist, camera_zoom, persp_mode)
        far_d = fog_far if persp_mode else FAR_PLANE_ORTHO
        max_r = min(far_d * 0.96, fog_end + 10.0) if (fog_enabled and debug_mode == 0) else (far_d * 0.96)
        vis_cells = compute_visible_cells_2d(float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r) if (persp_mode and eye[1] < WALL_HEIGHT - 2.0) else None
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r, 0.45, vis_cells) if persp_mode else None

    else:
        # Preset 5: Centered Garden Overview Camera (symmetrically frames the entire maze + sanctuary)
        # 预设 5（按 5 键）：全局正中对称俯瞰视角（锁定花园迷宫与终点小圣殿几何中心，铺满屏幕无空白）
        world_cx = SANCTUARY_X1 * 0.5
        world_cz = MAZE_HEIGHT * 0.5
        base_dist = 155.0 * camera_zoom
        base_h = (610.0 + camera_pitch_offset * 180.0) * camera_zoom
        base_h = max(180.0, min(920.0, base_h))
        eye = np.array([
            world_cx + math.sin(camera_yaw) * base_dist,
            base_h,
            world_cz + math.cos(camera_yaw) * base_dist
        ], dtype=np.float32)
        target = np.array([world_cx, 10.0, world_cz], dtype=np.float32)
        fov_deg = 58.0
        aim_dist = max(40.0, float(np.linalg.norm(target - eye)))
        _, fog_end, fog_far = compute_fog_range(aim_dist, camera_zoom, persp_mode)
        far_d = max(FAR_PLANE_CENTER, fog_far) if persp_mode else FAR_PLANE_ORTHO
        fwd_x, fwd_z = -math.sin(camera_yaw), -math.cos(camera_yaw)
        max_r = min(far_d * 0.96, fog_end + 10.0) if (fog_enabled and debug_mode == 0) else (far_d * 0.96)
        cull = (float(eye[0]), float(eye[2]), fwd_x, fwd_z, max_r, 0.0, None) if persp_mode else None

    V = mat_look_at(eye, target)
    if persp_mode:
        P = mat_perspective(fov_deg, aspect, NEAR_PLANE, far_d)
    else:
        half_h = aim_dist * math.tan(math.radians(fov_deg) * 0.5)
        half_w = half_h * aspect
        P = mat_orthographic(-half_w, half_w, -half_h, half_h, NEAR_PLANE, far_d)

    return V, P, far_d, cull, eye, aim_dist

def raycast_ground(mx, my, V, P, plane_y=12.0):
    ndc_x = (mx / WIDTH) * 2.0 - 1.0
    ndc_y = 1.0 - (my / HEIGHT) * 2.0
    try:
        inv_vp = np.linalg.inv(P @ V)
    except np.linalg.LinAlgError:
        return None
    p_near = inv_vp @ np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float32)
    p_far = inv_vp @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float32)
    if abs(p_near[3]) < 1e-6 or abs(p_far[3]) < 1e-6:
        return None
    origin = p_near[:3] / p_near[3]
    direction = (p_far[:3] / p_far[3]) - origin
    if abs(direction[1]) < 1e-5:
        return None
    t = (plane_y - origin[1]) / direction[1]
    if t <= 0:
        return None
    hit = origin + t * direction
    return np.clip(hit, [-50.0, 8.0, -50.0], [SANCTUARY_X1 + 50.0, 120.0, MAZE_HEIGHT + 50.0])

def render_protagonist(wx, wz, jh, t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid,
                       is_minimap, wire_edges, normal_debug=False, is_persp=True, vp_mat=None):
    """
    Renders the currently selected 3D playable protagonist character (plus 3D direction beacon on minimap).
    渲染当前选中的 3D 层次关节动画主角模型（若处于小地图模式，则在其上方渲染青色 3D 方向箭头）。
    """
    if is_minimap:
        M_arrow = mat_translate(wx, 42.0, wz) @ mat_rotate_y(hero_yaw)
        return render_mesh(
            HERO_MINIMAP_ARROW, M_arrow, V, P, color_buf, z_buf, xs_grid, ys_grid,
            far_dist=far_dist, is_persp=is_persp, vp_mat=vp_mat
        )

    sh_scale = max(0.35, 1.0 - jh * 0.015)
    M_shadow = mat_translate(wx, 0.35, wz) @ mat_scale(sh_scale, 1.0, sh_scale)
    tris = render_mesh(SHADOW_DISC_MESH, M_shadow, V, P, color_buf, z_buf, xs_grid, ys_grid,
                       far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    if hero_index == 0:
        # 0: WORM (Garden Worm)
        # 0：花园小虫（四节波浪蠕动体节 + 白色眼白与黑色瞳孔）
        M_root = mat_translate(wx, GROUND_Y + jh, wz) @ mat_rotate_y(hero_yaw)
        wiggle = math.sin(t_now * (13.0 if hero_moving else 6.0)) * (1.7 if hero_moving else 0.7)
        offsets = [
            (wiggle * 0.9, -1.5, -16.0),
            (-wiggle * 0.6, -0.8, -10.5),
            (wiggle * 0.4, -0.3, -5.0),
            (0.0, 0.5, 1.5),
        ]
        for seg_mesh, (ox, oy, oz) in zip(WORM_BODY_MESHES, offsets):
            tris += render_mesh(seg_mesh, M_root @ mat_translate(ox, oy, oz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        for side in (-1.0, 1.0):
            tris += render_mesh(HERO_EYE_WHITE, M_root @ mat_translate(side * 3.8, 4.8, 9.2), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
            tris += render_mesh(HERO_EYE_PUPIL, M_root @ mat_translate(side * 4.0, 5.0, 11.2), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    elif hero_index == 1:
        # 1: ROBOT (Mecha Cube-Bot)
        # 1：机甲方块机器人（悬浮躯干、底部喷焰推进器、头部发光护目镜、天线与交替摆动手臂）
        hover = math.sin(t_now * 8.0) * 1.4
        M_root = mat_translate(wx, 10.5 + jh + hover, wz) @ mat_rotate_y(hero_yaw)
        tris += render_mesh(BOT_TORSO_MESH, M_root, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(BOT_THRUSTER_MESH, M_root @ mat_translate(0.0, -7.8, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        M_head = M_root @ mat_translate(0.0, 11.8, 0.0)
        tris += render_mesh(BOT_HEAD_MESH, M_head, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(BOT_VISOR_MESH, M_head @ mat_translate(0.0, 0.8, 5.6), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(BOT_ANTENNA_MESH, M_head @ mat_translate(0.0, 7.8, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        swing = math.sin(t_now * 12.0) * (0.65 if hero_moving else 0.12)
        tris += render_mesh(BOT_ARM_MESH, M_root @ mat_translate(-9.2, 1.5, 0.0) @ mat_rotate_x(swing) @ mat_translate(0.0, -3.5, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(BOT_ARM_MESH, M_root @ mat_translate(9.2, 1.5, 0.0) @ mat_rotate_x(-swing) @ mat_translate(0.0, -3.5, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    elif hero_index == 2:
        # 2: TANK (Mini Tracked Tank with Recoil Barrel)
        # 2：迷你履带坦克（车体震动、双侧履带与负重轮、可旋转炮塔、后坐力收缩炮管与炮口制退器）
        rumble = math.sin(t_now * 28.0) * 0.35 if hero_moving else 0.0
        jump_pitch = -max(-0.22, min(0.22, vertical_vel * 0.001)) if jh > 0.2 else 0.0
        M_root = mat_translate(wx, 5.8 + jh + rumble, wz) @ mat_rotate_y(hero_yaw) @ mat_rotate_x(jump_pitch)
        tris += render_mesh(TANK_HULL_MESH, M_root, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        for side in (-1.0, 1.0):
            tris += render_mesh(TANK_TREAD_MESH, M_root @ mat_translate(side * 8.1, -0.8, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
            for idx_w, wz_off in enumerate((-6.5, 0.0, 6.5)):
                wheel_bob = math.sin(t_now * 16.0 + idx_w * 1.4) * (0.45 if hero_moving else 0.0)
                tris += render_mesh(TANK_WHEEL_MESH, M_root @ mat_translate(side * 8.3, -1.6 + wheel_bob, wz_off), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                    far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        turret_yaw = 0.0 if (hero_moving or tank_recoil > 0.05) else math.sin(t_now * 2.2) * 0.32
        recoil_z = -tank_recoil * 3.4
        M_turret = M_root @ mat_translate(0.0, 5.4, -0.8) @ mat_rotate_y(turret_yaw)
        tris += render_mesh(TANK_TURRET_MESH, M_turret, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(TANK_HATCH_MESH, M_turret @ mat_translate(0.0, 3.2, -1.2), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(TANK_BARREL_MESH, M_turret @ mat_translate(0.0, 0.2, 10.5 + recoil_z), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(TANK_MUZZLE_MESH, M_turret @ mat_translate(0.0, 0.2, 17.2 + recoil_z), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    elif hero_index == 3:
        # 3: DRAGON (Mini Fire Dragon with Fire Breath)
        # 3：迷你喷火龙（层级摆动的两段龙尾与尾焰、背棘、喷火抬头动作与扇动双翼）
        step_hop = abs(math.sin(t_now * 11.0)) * (2.2 if hero_moving else 0.5)
        M_root = mat_translate(wx, 9.2 + jh + step_hop, wz) @ mat_rotate_y(hero_yaw)
        tris += render_mesh(DRAGON_BODY_MESH, M_root, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(DRAGON_BELLY_MESH, M_root @ mat_translate(0.0, -0.8, 3.2), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        for sz_off, sy_off in ((-3.5, 7.2), (1.0, 8.6)):
            tris += render_mesh(DRAGON_SPIKE_MESH, M_root @ mat_translate(0.0, sy_off, sz_off) @ mat_rotate_x(-0.35), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tail_wag = math.sin(t_now * (11.0 if hero_moving else 5.5)) * 0.35
        M_tail1 = M_root @ mat_translate(0.0, -2.5, -8.5) @ mat_rotate_y(tail_wag)
        tris += render_mesh(DRAGON_TAIL_MESH, M_tail1, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(DRAGON_SPIKE_MESH, M_tail1 @ mat_translate(0.0, 3.8, -1.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        M_tail2 = M_tail1 @ mat_translate(0.0, 0.8, -5.2) @ mat_rotate_y(tail_wag * 1.2)
        tris += render_mesh(DRAGON_FLAME_MESH, M_tail2, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        breath_pitch = -0.18 if dragon_breath_timer > 0.0 else 0.0
        M_head = M_root @ mat_translate(0.0, 9.6, 3.8) @ mat_rotate_x(breath_pitch)
        tris += render_mesh(DRAGON_HEAD_MESH, M_head, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(DRAGON_SNOUT_MESH, M_head @ mat_translate(0.0, -1.2, 5.4), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        for side in (-1.0, 1.0):
            tris += render_mesh(DRAGON_HORN_MESH, M_head @ mat_translate(side * 3.2, 6.2, -1.5) @ mat_rotate_x(-0.35) @ mat_rotate_z(-side * 0.25),
                                V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
            tris += render_mesh(HERO_EYE_WHITE, M_head @ mat_translate(side * 3.4, 1.8, 5.2), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
            tris += render_mesh(HERO_EYE_PUPIL, M_head @ mat_translate(side * 3.6, 1.9, 6.8), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        flap_spd = 20.0 if (jh > 0.5 or dragon_breath_timer > 0.0) else (13.0 if hero_moving else 7.0)
        flap = math.sin(t_now * flap_spd) * (0.68 if (jh > 0.5 or hero_moving or dragon_breath_timer > 0.0) else 0.25)
        tris += render_mesh(DRAGON_WING_MESH, M_root @ mat_translate(-7.5, 2.5, -1.5) @ mat_rotate_z(flap) @ mat_translate(-4.0, 0.0, 0.0),
                            V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(DRAGON_WING_MESH, M_root @ mat_translate(7.5, 2.5, -1.5) @ mat_rotate_z(-flap) @ mat_translate(4.0, 0.0, 0.0),
                            V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        stride = math.sin(t_now * 13.0) * (0.5 if hero_moving else 0.0)
        tris += render_mesh(DRAGON_FOOT_MESH, M_root @ mat_translate(-4.6, -7.8, 1.2) @ mat_rotate_x(stride), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(DRAGON_FOOT_MESH, M_root @ mat_translate(4.6, -7.8, 1.2) @ mat_rotate_x(-stride), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    else:
        # 4: UFO (Mini Alien Saucer with 6 Orbiting Energy Orbs)
        # 4：外星小飞碟（倾斜悬浮碟身、驾驶舱绿色外星人、能量支架环与 6 颗公转彩色能量球）
        hover = math.sin(t_now * 7.5) * 1.8
        tilt_x = 0.16 if hero_moving else 0.0
        M_root = mat_translate(wx, 9.5 + jh + hover, wz) @ mat_rotate_y(hero_yaw) @ mat_rotate_x(tilt_x)
        tris += render_mesh(UFO_SAUCER_MESH, M_root @ mat_scale(1.0, 0.28, 1.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(UFO_COLLAR_MESH, M_root @ mat_translate(0.0, 2.6, 0.0) @ mat_scale(1.0, 0.35, 1.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(UFO_BEAM_MESH, M_root @ mat_translate(0.0, -3.2, 0.0) @ mat_scale(1.0, 0.35, 1.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        M_alien = M_root @ mat_translate(0.0, 6.8, 0.0)
        tris += render_mesh(UFO_ALIEN_HEAD, M_alien, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        for side in (-1.0, 1.0):
            tris += render_mesh(UFO_ALIEN_EYE, M_alien @ mat_translate(side * 2.2, 0.6, 4.3), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        for sx_off, sz_off in ((-4.8, -4.8), (4.8, -4.8), (-4.8, 4.8), (4.8, 4.8)):
            tris += render_mesh(UFO_STRUT_MESH, M_root @ mat_translate(sx_off, 6.8, sz_off), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(UFO_HALO_MESH, M_root @ mat_translate(0.0, 10.2, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        spin_ang = t_now * 4.5
        for idx_l in range(6):
            ang = spin_ang + idx_l * (math.pi / 3.0)
            lx = math.cos(ang) * 11.2
            lz = math.sin(ang) * 11.2
            tris += render_mesh(UFO_LIGHT_MESHES[idx_l % 3], M_root @ mat_translate(lx, 1.2, lz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    return tris

def render_hero_attack_effects(t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid,
                               normal_debug=False, is_persp=True, vp_mat=None):
    """
    Renders active 3D Tank Cannon Shells, Dragon Fire Breath cones, and UFO Converging Lasers.
    渲染主角正在释放的 3D 武器特效：飞行中的坦克炮弹、飞龙双层火焰吐息与飞碟六光球汇聚激光束。
    """
    tris = 0
    wx, wz = float(position[0]), float(position[1])
    jh = get_jump_height()
    fwd_x = math.sin(hero_yaw)
    fwd_z = math.cos(hero_yaw)

    # 1. Flying 3D Tank Shells
    # 1. 渲染飞行中的 3D 坦克炮弹
    for shell in tank_shells:
        sx, sy, sz = float(shell["pos"][0]), float(shell["pos"][1]), float(shell["pos"][2])
        pulse = 1.0 + math.sin(t_now * 35.0) * 0.15
        M_shell = mat_translate(sx, sy, sz) @ mat_scale(pulse, pulse, pulse * 1.45) @ mat_rotate_y(hero_yaw)
        tris += render_mesh(TANK_SHELL_MESH, M_shell, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    # 2. Dragon 3D Fire Breath Cones
    # 2. 渲染飞龙双层（外橙红焰 + 内亮黄焰心）3D 火焰吐息锥体
    if dragon_breath_timer > 0.0 and hero_index == 3:
        mouth_x = wx + fwd_x * 13.5
        mouth_z = wz + fwd_z * 13.5
        mouth_y = 17.2 + jh
        eff_dist = compute_forward_wall_limit(mouth_x, mouth_z, fwd_x, fwd_z, DRAGON_MAX_RANGE)
        steps = max(3, int(eff_dist // 24.0))
        for i in range(1, steps + 1):
            frac = i / steps
            d = frac * eff_dist
            wobble_x = math.sin(t_now * 26.0 + i * 1.9) * (2.5 * frac)
            wobble_y = math.cos(t_now * 22.0 + i * 2.3) * (2.0 * frac)
            fx = mouth_x + fwd_x * d + fwd_z * wobble_x
            fz = mouth_z + fwd_z * d - fwd_x * wobble_x
            fy = mouth_y + wobble_y
            sc = 0.65 + frac * 1.55
            tris += render_mesh(
                DRAGON_BREATH_OUTER_MESH,
                mat_translate(fx, fy, fz) @ mat_scale(sc * 1.25, sc * 1.15, sc * 1.35),
                V, P, color_buf, z_buf, xs_grid, ys_grid,
                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
            )
            if i % 2 == 1:
                tris += render_mesh(
                    DRAGON_BREATH_CORE_MESH,
                    mat_translate(fx, fy, fz) @ mat_scale(sc * 0.78, sc * 0.78, sc * 0.9),
                    V, P, color_buf, z_buf, xs_grid, ys_grid,
                    far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
                )

    # 3. UFO Converging Multi-Orb Laser Beam
    # 3. 渲染飞碟 6 颗环绕光球射向聚焦节点的子光束，以及向前射出的双层主激光束
    if ufo_laser_timer > 0.0 and hero_index == 4:
        hover = math.sin(t_now * 7.5) * 1.8
        tilt_x = 0.16 if hero_moving else 0.0
        M_ufo = mat_translate(wx, 9.5 + jh + hover, wz) @ mat_rotate_y(hero_yaw) @ mat_rotate_x(tilt_x)
        focus_pos = np.array([wx + fwd_x * 20.0, 10.5 + jh + hover, wz + fwd_z * 20.0], dtype=np.float32)

        f_pulse = 1.0 + math.sin(t_now * 38.0) * 0.25
        tris += render_mesh(
            UFO_FOCUS_NODE_MESH,
            mat_translate(float(focus_pos[0]), float(focus_pos[1]), float(focus_pos[2])) @ mat_scale(f_pulse, f_pulse, f_pulse),
            V, P, color_buf, z_buf, xs_grid, ys_grid,
            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
        )

        spin_ang = t_now * 4.5
        for idx_l in range(6):
            ang = spin_ang + idx_l * (math.pi / 3.0)
            local_orb = np.array([math.cos(ang) * 11.2, 1.2, math.sin(ang) * 11.2, 1.0], dtype=np.float32)
            orb_world = (M_ufo @ local_orb)[:3]
            M_sub = mat_beam_segment(orb_world, focus_pos, thickness=1.05)
            if M_sub is not None:
                tris += render_mesh(
                    UFO_SUB_BEAM_MESH, M_sub, V, P, color_buf, z_buf, xs_grid, ys_grid,
                    far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
                )

        eff_dist = compute_forward_wall_limit(float(focus_pos[0]), float(focus_pos[2]), fwd_x, fwd_z, UFO_MAX_RANGE)
        end_pos = np.array([
            float(focus_pos[0]) + fwd_x * eff_dist,
            float(focus_pos[1]),
            float(focus_pos[2]) + fwd_z * eff_dist
        ], dtype=np.float32)
        beam_pulse = 1.0 + math.sin(t_now * 42.0) * 0.18
        M_outer = mat_beam_segment(focus_pos, end_pos, thickness=3.8 * beam_pulse)
        M_core = mat_beam_segment(focus_pos, end_pos, thickness=1.7 * beam_pulse)
        if M_outer is not None:
            tris += render_mesh(
                UFO_MAIN_BEAM_OUTER, M_outer, V, P, color_buf, z_buf, xs_grid, ys_grid,
                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
            )
        if M_core is not None:
            tris += render_mesh(
                UFO_MAIN_BEAM_CORE, M_core, V, P, color_buf, z_buf, xs_grid, ys_grid,
                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
            )

    return tris

def render_sanctuary_props(t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid,
                           in_range_fn, is_minimap=False, wire_edges=None,
                           normal_debug=False, is_persp=True, vp_mat=None):
    """
    Renders Twin Crystal Pylons, Energy Gate, 4 Apple Resonance Pedestals & Corner Cannons.
    渲染终点小圣殿内部的四大交互机关：入口双柱水晶灯塔、状态切换能量激光闸门、四苹果共鸣底座与角落礼炮台。
    """
    if not in_range_fn(SANCTUARY_X0 + 45.0, SANCTUARY_Z_CENTER):
        return 0
    if is_minimap:
        return 0

    tris = 0
    unlocked = (collected_medals == TOTAL_MEDALS)

    # 1. Twin Entrance Crystal Pylons
    # 1. 入口双柱状态水晶灯塔（未集齐时为警戒橙红慢速旋转，集齐后切换为翡翠绿高速旋转并飘出萤火粒子）
    crystal_col = (55, 255, 130) if unlocked else (255, 78, 42)
    crystal_spin = t_now * (4.6 if unlocked else 1.6)
    crystal_bob = math.sin(t_now * 4.5) * 1.4
    for pz in (SANCTUARY_Z_CENTER - 33.0, SANCTUARY_Z_CENTER + 33.0):
        px = SANCTUARY_X0 + 8.0
        tris += render_mesh(PYLON_BASE_MESH, mat_translate(px, 2.5, pz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(PYLON_SHAFT_MESH, mat_translate(px, 19.0, pz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(PYLON_CAP_MESH, mat_translate(px, 34.5, pz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        M_crys = (
            mat_translate(px, 42.5 + crystal_bob, pz)
            @ mat_rotate_y(crystal_spin)
            @ mat_rotate_x(0.65)
            @ mat_rotate_z(0.65)
        )
        tris += render_mesh(PYLON_CRYSTAL_MESH, M_crys, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, override_color=crystal_col,
                            normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        if unlocked and random.random() < 0.08:
            create_spark((px, pz), y_height=43.0, color=(70, 255, 145))

    # 2. State-Switching Energy Laser Gate across the Sanctuary Doorway
    # 2. 圣殿入口能量激光闸门（未集齐 4 颗苹果时升起三道棋盘格半透明能量光栅，可透过光栅看到内部机关）
    if not unlocked:
        gx = SANCTUARY_X0 + 2.0
        for ez in (SANCTUARY_Z_CENTER - 23.0, SANCTUARY_Z_CENTER + 23.0):
            tris += render_mesh(GATE_EMITTER_MESH, mat_translate(gx, 14.0, ez), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        pulse_col = (255, 195, 55) if int(t_now * 8.0) % 2 == 0 else (255, 125, 45)
        for by in (7.5, 15.5, 23.5):
            p0 = np.array([gx, by, SANCTUARY_Z_CENTER - 22.0], dtype=np.float32)
            p1 = np.array([gx, by, SANCTUARY_Z_CENTER + 22.0], dtype=np.float32)
            M_bar = mat_beam_segment(p0, p1, thickness=2.0)
            if M_bar is not None:
                tris += render_mesh(GATE_BAR_MESH, M_bar, V, P, color_buf, z_buf, xs_grid, ys_grid,
                                    far_dist=far_dist, override_color=pulse_col, normal_debug=normal_debug,
                                    is_persp=is_persp, vp_mat=vp_mat, dither_phase=True)

    # 3. Four-Apple Resonance Pedestals
    # 3. 四苹果共鸣底座（左右两侧对称摆放 4 座石质符文基座，吃到苹果后点亮符文并升起旋转迷你全息苹果）
    for idx_p, (ped_x, ped_z) in enumerate(PEDESTAL_POSITIONS):
        medal = medals[idx_p] if idx_p < len(medals) else None
        is_lit = bool(medal and medal["collected"])
        is_gold = bool(medal and medal["type"] == "gold")

        tris += render_mesh(PEDESTAL_BODY_MESH, mat_translate(ped_x, 5.5, ped_z), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(PEDESTAL_RIM_MESH, mat_translate(ped_x, 12.0, ped_z), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

        if is_lit:
            rune_col = (255, 215, 55) if is_gold else (255, 75, 95)
        else:
            rune_col = (68, 74, 86)
        tris += render_mesh(PEDESTAL_RUNE_MESH, mat_translate(ped_x, 13.6, ped_z), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, override_color=rune_col, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

        if is_lit:
            bob = math.sin(t_now * 3.6 + idx_p * 1.4) * 1.6
            spin = t_now * 2.8 + idx_p
            M_holo = mat_translate(ped_x, 22.0 + bob, ped_z) @ mat_rotate_y(spin) @ mat_scale(0.65, 0.65, 0.65)
            apple_m = APPLE_GOLD_MESH if is_gold else APPLE_RED_MESH
            tris += render_mesh(apple_m, M_holo, V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
            tris += render_mesh(APPLE_STEM_MESH, M_holo @ mat_translate(0.0, 10.5, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
            tris += render_mesh(APPLE_LEAF_MESH, M_holo @ mat_translate(3.5, 11.5, 0.0) @ mat_rotate_z(0.3), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    # 4. Corner Celebration Cannons
    # 4. 圣殿内侧两角黄铜礼炮台（斜向朝向圣殿中央上空，触碰终点旗帜时自动发射三轮庆祝礼花）
    for cx, cz in CANNON_POSITIONS:
        aim_yaw = math.atan2((SANCTUARY_X0 + 35.0) - cx, SANCTUARY_Z_CENTER - cz)
        tris += render_mesh(CANNON_BASE_MESH, mat_translate(cx, 2.75, cz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(CANNON_MOUNT_MESH, mat_translate(cx, 8.0, cz) @ mat_rotate_y(aim_yaw), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        M_barrel = mat_translate(cx, 11.0, cz) @ mat_rotate_y(aim_yaw) @ mat_rotate_x(-0.72) @ mat_translate(0.0, 0.0, 5.5)
        tris += render_mesh(CANNON_BARREL_MESH, M_barrel, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(CANNON_RING_MESH, M_barrel @ mat_translate(0.0, 0.0, 6.8), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    return tris

def render_dynamic_entities(V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid,
                            cull_info=None, is_minimap=False, wire_edges=None,
                            normal_debug=False, use_bilinear=False, is_persp=True, vp_mat=None):
    t_now = pygame.time.get_ticks() / 1000.0
    tris = 0
    if vp_mat is None:
        vp_mat = P @ V

    vis_cells = cull_info[6] if cull_info is not None else None

    def in_range(x, z):
        if cull_info is None:
            return True
        eye_x, eye_z, fwd_x, fwd_z, max_r, _, _ = cull_info
        dx = x - eye_x
        dz = z - eye_z
        if (dx * dx + dz * dz) > max_r * max_r or (dx * fwd_x + dz * fwd_z) < -65.0:
            return False
        if vis_cells is not None:
            cc = max(0, min(COLS - 1, int(x // CELL)))
            cr = max(0, min(ROWS - 1, int(z // CELL)))
            if not vis_cells[cr, cc]:
                return False
        return True

    # Batched Rippling 3D Water Holes (1 draw call for all visible holes)
    # 批处理渲染所有可见的动态波纹水坑（合并为单次 Draw Call 以减少函数调用开销）
    vis_holes = [h for h in water_holes if in_range(float(h["pos"][0]), float(h["pos"][1]))]
    if vis_holes:
        n_h = len(vis_holes)
        base_v = WATER_DISC_MESH.vertices
        base_uv = WATER_DISC_MESH.uvs
        base_f = WATER_DISC_MESH.faces
        scales = np.array([1.0 + math.sin(t_now * 3.2 + h["phase"]) * 0.08 for h in vis_holes], dtype=np.float32)
        centers = np.array([[float(h["pos"][0]), 0.35, float(h["pos"][1])] for h in vis_holes], dtype=np.float32)
        batch_v = base_v[None, :, :] * scales[:, None, None]
        batch_v[:, :, 1] = base_v[None, :, 1]
        batch_v = (batch_v + centers[:, None, :]).reshape(-1, 3)
        batch_uv = np.tile(base_uv, (n_h, 1))
        offsets = (np.arange(n_h, dtype=np.int32) * len(base_v))[:, None, None]
        batch_f = (base_f[None, :, :] + offsets).reshape(-1, 3)
        batched_water_mesh = Mesh(
            batch_v, batch_f, batch_uv,
            tex_lut=None if is_minimap else TEX_WATER_LUT,
            base_color=(28, 155, 245),
            unlit=True
        )
        tris += render_mesh(batched_water_mesh, mat_identity(), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug,
                            use_bilinear=use_bilinear, is_persp=is_persp, vp_mat=vp_mat)

    # Start Flag & Sanctuary Checkered Finish Flag with Waving Cloth
    # 渲染起点绿色三角旗与终点小圣殿内迎风正弦波浪飘动的黑白格终点旗帜
    start_x = 6.0
    start_z = START_CELL[1] * CELL + CELL * 0.5
    finish_x = SANCTUARY_X1 - 14.0
    finish_z = SANCTUARY_Z_CENTER

    for fx, fz, flag_mesh, is_finish in [
        (start_x, start_z, START_FLAG_MESH, False),
        (finish_x, finish_z, FINISH_FLAG_MESH, True),
    ]:
        if not in_range(fx, fz):
            continue
        if is_minimap:
            flag_col = (255, 255, 255) if is_finish else (55, 235, 95)
            offset_x = -12.0 if is_finish else 12.0
            tris += render_mesh(
                POLE_TOP_MESH, mat_translate(fx + offset_x, 38.0, fz) @ mat_scale(3.2, 1.0, 3.2),
                V, P, color_buf, z_buf, xs_grid, ys_grid, far_dist=far_dist, override_color=flag_col, is_persp=is_persp, vp_mat=vp_mat
            )
            continue
        tris += render_mesh(POLE_MESH, mat_translate(fx, 23.0, fz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        tris += render_mesh(POLE_TOP_MESH, mat_translate(fx, 47.0, fz), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        wave_verts = flag_mesh.vertices.copy()
        wave_verts[:, 2] = np.sin(t_now * 5.5 + wave_verts[:, 0] * 0.25) * (wave_verts[:, 0] * 0.14)
        animated_flag = Mesh(wave_verts, flag_mesh.faces, flag_mesh.uvs, tex_lut=flag_mesh.tex_lut, unlit=True)
        M_flag = (
            mat_translate(fx - 1.5, 30.0, fz) @ mat_rotate_y(math.pi)
            if is_finish else
            mat_translate(fx + 1.5, 30.0, fz)
        )
        tris += render_mesh(animated_flag, M_flag, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, normal_debug=normal_debug,
                            use_bilinear=use_bilinear, is_persp=is_persp, vp_mat=vp_mat)

    # Sanctuary Interactive Props (Crystal Pylons, Energy Gate, Resonance Pedestals, Cannons)
    # 渲染终点小圣殿内的所有交互机关道具
    tris += render_sanctuary_props(
        t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid,
        in_range, is_minimap=is_minimap, wire_edges=wire_edges,
        normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
    )

    # Rotating & Bobbing 3D Apples
    # 渲染上下悬浮并自转的 3D 红苹果与金苹果（附带果柄与绿叶）
    for medal in medals:
        if medal["collected"]:
            continue
        mx, mz = float(medal["pos"][0]), float(medal["pos"][1])
        if not in_range(mx, mz):
            continue
        bob = math.sin(t_now * 3.2 + mx * 0.05) * 2.5
        spin = t_now * 2.4 + mz * 0.03
        mini_s = 1.65 if is_minimap else 1.0
        M_apple = mat_translate(mx, 13.0 + bob, mz) @ mat_rotate_y(spin) @ mat_scale(mini_s, mini_s, mini_s)
        body_mesh = APPLE_GOLD_MESH if medal["type"] == "gold" else APPLE_RED_MESH
        mini_col = ((255, 215, 25) if medal["type"] == "gold" else (255, 52, 56)) if is_minimap else None
        tris += render_mesh(body_mesh, M_apple, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, override_color=mini_col, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
        if not is_minimap:
            tris += render_mesh(APPLE_STEM_MESH, M_apple @ mat_translate(0.0, 10.5, 0.0), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)
            tris += render_mesh(APPLE_LEAF_MESH, M_apple @ mat_translate(3.5, 11.5, 0.0) @ mat_rotate_z(0.3), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    # Patrolling 3D Birds (Normal solid dark feathers vs Hit Ethereal Phased state)
    # 渲染低空巡逻 3D 乌鸦（正常状态为深色实体羽毛；被武器击中后切换为冰蓝棋盘格半透明相位定身状态）
    for enemy in enemies:
        bx, bz = float(enemy["pos"][0]), float(enemy["pos"][1])
        if not in_range(bx, bz):
            continue
        stunned = enemy["stun_timer"] > 0.0
        mini_bs = 1.65 if is_minimap else 1.0
        phased_hover = math.sin(t_now * 14.0 + bx * 0.2) * 1.1 if stunned else 0.0
        M_bird = mat_translate(bx, ENEMY_FLIGHT_Y + phased_hover, bz) @ mat_rotate_y(enemy["yaw"]) @ mat_scale(mini_bs, mini_bs, mini_bs)

        if is_minimap:
            bird_col = (110, 225, 255) if stunned else (245, 55, 150)
            tris += render_mesh(BIRD_BODY_MESH, M_bird, V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, override_color=bird_col, is_persp=is_persp, vp_mat=vp_mat)
            continue

        if stunned and enemy["stun_timer"] < 1.0 and int(t_now * 16.0) % 2 == 1:
            phased_col = (195, 240, 255)
        elif stunned:
            phased_col = (115, 220, 255)
        else:
            phased_col = None

        tris += render_mesh(BIRD_BODY_MESH, M_bird, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, override_color=phased_col,
                            normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat, dither_phase=stunned)
        tris += render_mesh(BIRD_HEAD_MESH, M_bird @ mat_translate(0.0, 3.0, 8.5), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, override_color=phased_col, normal_debug=normal_debug,
                            is_persp=is_persp, vp_mat=vp_mat, dither_phase=stunned)
        beak_col = (160, 235, 255) if stunned else None
        tris += render_mesh(BIRD_BEAK_MESH, M_bird @ mat_translate(0.0, 2.2, 14.5), V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, override_color=beak_col, normal_debug=normal_debug,
                            is_persp=is_persp, vp_mat=vp_mat, dither_phase=stunned)
        flap = -0.22 if stunned else (math.sin(t_now * 11.0 + bx * 0.1) * 0.55)
        wing_col = (135, 228, 255) if stunned else None
        M_left_wing = M_bird @ mat_translate(-6.0, 1.5, 0.0) @ mat_rotate_z(flap) @ mat_translate(-5.0, 0.0, 0.0)
        M_right_wing = M_bird @ mat_translate(6.0, 1.5, 0.0) @ mat_rotate_z(-flap) @ mat_translate(5.0, 0.0, 0.0)
        tris += render_mesh(BIRD_WING_MESH, M_left_wing, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, override_color=wing_col,
                            normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat, dither_phase=stunned)
        tris += render_mesh(BIRD_WING_MESH, M_right_wing, V, P, color_buf, z_buf, xs_grid, ys_grid,
                            far_dist=far_dist, wire_edges=wire_edges, override_color=wing_col,
                            normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat, dither_phase=stunned)

    # Active 3D Protagonist (hidden only in 1st-Person main camera preset 2)
    # 渲染当前操作主角（仅在主窗口第一人称视角 preset 2 下隐藏自身模型以避免遮挡视线）
    if is_minimap or camera_preset != 2:
        tris += render_protagonist(
            float(position[0]), float(position[1]), get_jump_height(),
            t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid, is_minimap,
            wire_edges, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
        )

    # Hero Right-Click Attack Effects (Tank Shell, Dragon Fire Breath, UFO Converging Laser)
    # 渲染主角右键专属攻击特效
    if not is_minimap:
        tris += render_hero_attack_effects(
            t_now, V, P, far_dist, color_buf, z_buf, xs_grid, ys_grid,
            normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat
        )

    # Batched 3D Particles (1 draw call for up to 220 Z-buffered particles)
    # 批处理渲染所有可见的 3D 物理粒子（最多 220 个带深度测试的彩色方块粒子合并为 1 次 Draw Call）
    if not is_minimap and particles:
        vis_parts = [p for p in particles if in_range(float(p["pos"][0]), float(p["pos"][2]))]
        if vis_parts:
            n_p = len(vis_parts)
            base_v = PARTICLE_MESH.vertices
            base_f = PARTICLE_MESH.faces
            centers = np.empty((n_p, 3), dtype=np.float32)
            scales = np.empty(n_p, dtype=np.float32)
            cols = np.empty((n_p, 3), dtype=np.uint8)
            for idx_p, p in enumerate(vis_parts):
                alpha = max(0.15, p["life"] / p["max_life"])
                centers[idx_p] = p["pos"]
                scales[idx_p] = p["scale"] * alpha
                c = p["color"]
                cols[idx_p] = (int(c[0] * alpha), int(c[1] * alpha), int(c[2] * alpha))

            batch_v = (base_v[None, :, :] * scales[:, None, None] + centers[:, None, :]).reshape(-1, 3)
            offsets = (np.arange(n_p, dtype=np.int32) * len(base_v))[:, None, None]
            batch_f = (base_f[None, :, :] + offsets).reshape(-1, 3)
            batch_fcols = np.repeat(cols, len(base_f), axis=0)
            batched_particle_mesh = Mesh(batch_v, batch_f, unlit=True, face_colors=batch_fcols)
            tris += render_mesh(batched_particle_mesh, mat_identity(), V, P, color_buf, z_buf, xs_grid, ys_grid,
                                far_dist=far_dist, normal_debug=normal_debug, is_persp=is_persp, vp_mat=vp_mat)

    return tris

def apply_depth_fog(color_buf, z_buf, far_dist, persp_mode, aim_dist=160.0):
    """
    Part B Graphics Extension: Fast threshold-filtered integer Z-buffer atmospheric fog.
    Part B 图形学扩展：基于阈值过滤与定点整数混色的 Z-Buffer 大气深度雾效（自动适配透视与正交投影）。
    """
    fog_start, fog_end, _ = compute_fog_range(aim_dist, camera_zoom if camera_preset != 2 else 1.0, persp_mode)
    if persp_mode:
        z_ndc_start = ((far_dist + NEAR_PLANE) * fog_start - 2.0 * far_dist * NEAR_PLANE) / (max(1e-4, far_dist - NEAR_PLANE) * fog_start)
        fog_mask = (z_buf >= z_ndc_start) & (z_buf < np.inf)
        if not np.any(fog_mask):
            return
        z_ndc = z_buf[fog_mask]
        denom = np.maximum(1e-4, (far_dist + NEAR_PLANE) - z_ndc * (far_dist - NEAR_PLANE))
        eye_dist = (2.0 * far_dist * NEAR_PLANE) / denom
    else:
        z_ndc_start = (2.0 * fog_start - (far_dist + NEAR_PLANE)) / max(1e-4, far_dist - NEAR_PLANE)
        fog_mask = (z_buf >= z_ndc_start) & (z_buf < np.inf)
        if not np.any(fog_mask):
            return
        z_ndc = z_buf[fog_mask]
        eye_dist = 0.5 * (z_ndc * (far_dist - NEAR_PLANE) + (far_dist + NEAR_PLANE))

    inv_span = 256.0 / max(1.0, fog_end - fog_start)
    f_int = np.clip(((eye_dist - fog_start) * inv_span).astype(np.int32), 0, 256)[:, None]
    inv_f = 256 - f_int
    src = color_buf[fog_mask].astype(np.int32)
    color_buf[fog_mask] = ((src * inv_f + SKY_COLOR_INT * f_int) >> 8).astype(np.uint8)

def render_depth_debug_view(color_buf, z_buf, far_dist, persp_mode):
    """
    Debug Mode F3: Visualizes linearized Z-buffer depth.
    调试视图 F3：将非线性的 NDC 深度缓冲还原为线性观察距离并可视化显示（越近越亮）。
    """
    color_buf[:] = (15, 18, 28)
    valid = np.isfinite(z_buf)
    if not np.any(valid):
        return
    z_ndc = z_buf[valid]
    if persp_mode:
        denom = np.maximum(1e-4, (far_dist + NEAR_PLANE) - z_ndc * (far_dist - NEAR_PLANE))
        eye_dist = (2.0 * far_dist * NEAR_PLANE) / denom
    else:
        eye_dist = 0.5 * (z_ndc * (far_dist - NEAR_PLANE) + (far_dist + NEAR_PLANE))
    norm_d = np.clip(1.0 - (eye_dist - NEAR_PLANE) / max(1.0, far_dist * 0.75), 0.08, 1.0)
    vals = (norm_d * 255.0).astype(np.uint8)
    color_buf[valid, 0] = (vals * 0.45).astype(np.uint8)
    color_buf[valid, 1] = vals
    color_buf[valid, 2] = vals

def render_main_scene(V, P, far_dist, cull_info, aim_dist=160.0):
    FRAME_COLOR_BUF[:] = SKY_COLOR
    FRAME_Z_BUF.fill(np.inf)
    collect_wire = (debug_mode == 1)
    normal_debug = (debug_mode == 2)
    wire_edges = [] if collect_wire else None

    I = mat_identity()
    vp_main = P @ V
    tris = render_mesh(static_maze_mesh, I, V, P, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                       far_dist=far_dist, cull_info=cull_info, wire_edges=wire_edges,
                       normal_debug=normal_debug, use_bilinear=bilinear_filtering, is_persp=is_perspective, vp_mat=vp_main)
    tris += render_dynamic_entities(V, P, far_dist, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                                    cull_info=cull_info, is_minimap=False, wire_edges=wire_edges,
                                    normal_debug=normal_debug, use_bilinear=bilinear_filtering, is_persp=is_perspective, vp_mat=vp_main)
    tris += render_mesh(SANCTUARY_FLOOR_MESH, I, V, P, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                        far_dist=far_dist, cull_info=cull_info, wire_edges=wire_edges,
                        normal_debug=normal_debug, use_bilinear=bilinear_filtering, is_persp=is_perspective, vp_mat=vp_main)
    tris += render_mesh(GROUND_MESH, I, V, P, FRAME_COLOR_BUF, FRAME_Z_BUF, XS_GRID, YS_GRID,
                        far_dist=far_dist, cull_info=cull_info, wire_edges=wire_edges,
                        normal_debug=normal_debug, use_bilinear=bilinear_filtering, is_persp=is_perspective, vp_mat=vp_main)

    if debug_mode == 3:
        render_depth_debug_view(FRAME_COLOR_BUF, FRAME_Z_BUF, far_dist, is_perspective)
    elif fog_enabled and debug_mode == 0:
        apply_depth_fog(FRAME_COLOR_BUF, FRAME_Z_BUF, far_dist, is_perspective, aim_dist=aim_dist)

    return FRAME_COLOR_BUF, wire_edges, tris

# =========================================================
# 8. 3D COLLISION FOOTPRINT OVERLAY (F4) & SCREEN-SPACE HUD
# 8. 3D 地面碰撞体轮廓调试叠加层（F4 键）与屏幕空间 HUD 状态栏渲染
# =========================================================
def project_world_polyline(pts_3d, V, P, win_w, win_h):
    pts_h = np.hstack([np.asarray(pts_3d, dtype=np.float32), np.ones((len(pts_3d), 1), dtype=np.float32)])
    v_view = (pts_h @ V.T)[:, :3]
    if np.any(v_view[:, 2] >= -NEAR_PLANE):
        return None
    v_clip = np.hstack([v_view, np.ones((len(v_view), 1), dtype=np.float32)]) @ P.T
    w = v_clip[:, 3]
    if np.any(np.abs(w) < 1e-5):
        return None
    sx = (v_clip[:, 0] / w + 1.0) * 0.5 * win_w
    sy = (1.0 - v_clip[:, 1] / w) * 0.5 * win_h
    return [(int(x), int(y)) for x, y in zip(sx, sy)]

def draw_collision_footprints(V, P):
    """
    Debug Mode F4: Draws exact ground-plane collision boxes & radii.
    调试模式 F4：将主角、终点触发圈、圣殿能量闸门、水坑、乌鸦与迷宫墙体的精确 3D 碰撞范围投影到屏幕上。
    """
    def circle_pts(cx, cz, r, y=0.8, segs=16):
        angs = np.linspace(0, 2 * math.pi, segs + 1)
        return np.column_stack([cx + np.cos(angs) * r, np.full_like(angs, y), cz + np.sin(angs) * r])

    pts = project_world_polyline(circle_pts(position[0], position[1], BALL_RADIUS, y=1.0), V, P, WIDTH, HEIGHT)
    if pts:
        pygame.draw.lines(screen, (0, 255, 120), True, pts, 2)

    f_pos = get_finish_flag_pos()
    pts = project_world_polyline(circle_pts(f_pos[0], f_pos[1], FINISH_TRIGGER_RADIUS, y=1.0), V, P, WIDTH, HEIGHT)
    if pts:
        f_col = (100, 255, 130) if collected_medals == TOTAL_MEDALS else (255, 165, 65)
        pygame.draw.lines(screen, f_col, True, pts, 2)

    if collected_medals < TOTAL_MEDALS:
        gate = get_sanctuary_gate_rect()
        g_pts = [
            [gate.left, 0.8, gate.top],
            [gate.right, 0.8, gate.top],
            [gate.right, 0.8, gate.bottom],
            [gate.left, 0.8, gate.bottom],
        ]
        pts = project_world_polyline(g_pts, V, P, WIDTH, HEIGHT)
        if pts:
            pygame.draw.polygon(screen, (255, 110, 65), pts, 2)

    for hole in water_holes:
        pts = project_world_polyline(circle_pts(hole["pos"][0], hole["pos"][1], WATER_HOLE_RADIUS, y=0.8), V, P, WIDTH, HEIGHT)
        if pts:
            pygame.draw.lines(screen, (60, 190, 255), True, pts, 2)

    for enemy in enemies:
        pts = project_world_polyline(circle_pts(enemy["pos"][0], enemy["pos"][1], ENEMY_RADIUS, y=ENEMY_FLIGHT_Y), V, P, WIDTH, HEIGHT)
        if pts:
            col = (110, 235, 255) if enemy["stun_timer"] > 0.0 else (255, 85, 85)
            pygame.draw.lines(screen, col, True, pts, 2)

    for rect in wall_rectangles:
        if abs(rect.centerx - position[0]) > 240 or abs(rect.centery - position[1]) > 240:
            continue
        box_pts = [
            [rect.left, 0.8, rect.top],
            [rect.right, 0.8, rect.top],
            [rect.right, 0.8, rect.bottom],
            [rect.left, 0.8, rect.bottom],
        ]
        pts = project_world_polyline(box_pts, V, P, WIDTH, HEIGHT)
        if pts:
            pygame.draw.polygon(screen, (255, 220, 60), pts, 1)

def draw_ui(current_fps, eye_pos):
    global cached_mini_scaled, mini_frame_counter
    bar_h = 64
    pygame.draw.rect(screen, (20, 65, 32), (0, 0, WIDTH, bar_h))
    pygame.draw.line(screen, (80, 150, 75), (0, bar_h), (WIDTH, bar_h), 2)

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    row1 = font.render(
        f"LEVEL: {level}   SCORE: {score}   APPLES: {collected_medals}/{TOTAL_MEDALS}   TIME: {minutes:02}:{seconds:02}",
        True,
        WHITE
    )
    screen.blit(row1, (14, 8))

    proj_name = "PERSPECTIVE" if is_perspective else "ORTHOGRAPHIC"
    preset_names = ["1:FOLLOW", "2:ELEVATED", "3:1ST-PERSON", "4:BEHIND", "5:CENTER"]
    q_name = QUALITY_PRESETS[quality_idx][0]
    filt_name = "BILINEAR" if bilinear_filtering else "NEAREST"
    fog_name = "ON" if fog_enabled else "OFF"
    dbg_names = ["SHADED", "F1:WIRE", "F2:NORMALS", "F3:DEPTH"]
    ability_hints = {
        2: " [RMB: CANNON]",
        3: " [RMB: FIRE BREATH]",
        4: " [RMB: ORB LASER]",
    }
    hero_tag = f"{HERO_NAMES[hero_index]}{ability_hints.get(hero_index, '')}"

    row2 = small_font.render(
        f"PROJ [P]: {proj_name} | VIEW [1-5/V]: {preset_names[camera_preset]} | HERO [C]: {hero_tag} | "
        f"TEX [T]: {filt_name} | FOG [G]: {fog_name} | DBG [F1-F4]: {dbg_names[debug_mode]} | "
        f"RES [F5]: {q_name} ({RENDER_W}x{RENDER_H}) | TRIS: {last_tri_count} | {last_render_ms:.1f}ms ({int(current_fps)} FPS)",
        True,
        (175, 245, 195)
    )
    screen.blit(row2, (14, 38))

    if victory_timer > 0.0:
        msg_str = f"STAGE {level} CLEAR! Sanctuary Cannons Celebrating..."
        msg_col = (120, 255, 165)
    elif collected_medals < TOTAL_MEDALS:
        if finish_locked_hint:
            rem = TOTAL_MEDALS - collected_medals
            msg_str = f"SANCTUARY GATE LOCKED! Light {rem} more apple pedestal{'s' if rem > 1 else ''} to open!"
            msg_col = (255, 155, 85)
        else:
            msg_str = "Collect all 4 dispersed apples to unlock the East Finish Sanctuary!"
            msg_col = GOLD
    else:
        msg_str = "SANCTUARY UNLOCKED! Enter the courtyard and touch the checkered flag!"
        msg_col = (100, 255, 130)
    cam_str = f"CAM: ({eye_pos[0]/CELL:.1f}, {eye_pos[1]/CELL:.1f}, {eye_pos[2]/CELL:.1f}) cells"
    banner = small_font.render(f"{msg_str}   |   {cam_str}", True, msg_col)
    screen.blit(banner, (14, bar_h + 6))

    pygame.draw.rect(screen, (15, 45, 24), (0, HEIGHT - 30, WIDTH, 30))
    instructions = small_font.render(
        "WASD: Move/Turn  SPACE: Jump  RMB: Hero Attack  LMB/F: Firework  Q/E: Orbit  I/K: Pitch  Wheel: Zoom  1-5/V: Views  C: Hero  P/T/G: Render  R: Reset",
        True,
        WHITE
    )
    screen.blit(instructions, (max(8, WIDTH // 2 - instructions.get_width() // 2), HEIGHT - 23))

    # Crisp 1:1 3D Orthographic Minimap in Top-Right Corner (refreshed every 3 frames)
    # 在屏幕右上角叠加显示 1:1 实时 3D 正交投影小地图（每 3 帧刷新一次动态实体位置以节省性能）
    if WIDTH >= 620:
        if cached_mini_scaled is None or (mini_frame_counter % 3 == 0):
            V_mini, P_mini, vp_mini = get_minimap_matrices()
            mini_buf = cached_mini_color.copy()
            mini_z = cached_mini_z.copy()
            render_dynamic_entities(V_mini, P_mini, 900.0, mini_buf, mini_z, MINI_XS_GRID, MINI_YS_GRID, is_minimap=True, is_persp=False, vp_mat=vp_mini)
            pygame.surfarray.blit_array(mini_surface, mini_buf.swapaxes(0, 1))
            cached_mini_scaled = mini_surface
        mini_frame_counter += 1

        mini_x, mini_y = WIDTH - MINI_DISPLAY_W - 14, bar_h + 8
        screen.blit(cached_mini_scaled, (mini_x, mini_y))
        pygame.draw.rect(screen, WHITE, (mini_x - 2, mini_y - 2, MINI_DISPLAY_W + 4, MINI_DISPLAY_H + 4), 2)
        mini_label = small_font.render("ORTHOGRAPHIC MAP", True, WHITE)
        screen.blit(mini_label, (mini_x + (MINI_DISPLAY_W - mini_label.get_width()) // 2, mini_y + MINI_DISPLAY_H + 4))

def save_screenshot():
    os.makedirs("screenshots", exist_ok=True)
    proj_tag = "persp" if is_perspective else "ortho"
    q_tag = QUALITY_PRESETS[quality_idx][0].lower()
    fname = os.path.join("screenshots", f"shot_{proj_tag}_{q_tag}_{RENDER_W}x{RENDER_H}_{int(time.time())}.png")
    pygame.image.save(screen, fname)
    print(f"[Saved screenshot] {fname}")

# =========================================================
# START GAME & MAIN LOOP
# 初始化首关场景并启动 60 FPS 游戏主循环（事件输入 -> 物理更新 -> 3D 光栅化渲染 -> HUD 叠加）
# =========================================================
generate_level()

running = True
while running:
    dt = min(clock.tick(FPS) / 1000.0, 0.05)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.VIDEORESIZE:
            WIDTH, HEIGHT = max(400, event.w), max(300, event.h)
            screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE | pygame.DOUBLEBUF)
            rw, rh = compute_buffer_size(WIDTH, HEIGHT, quality_idx)
            update_render_buffers(rw, rh)
        elif event.type == pygame.MOUSEWHEEL:
            camera_zoom = max(0.45, min(2.4, camera_zoom - event.y * 0.1))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            V_click, P_click, _, _, _, _ = get_camera_matrices(camera_preset, is_perspective, WIDTH / HEIGHT)
            hit_3d = raycast_ground(event.pos[0], event.pos[1], V_click, P_click, plane_y=14.0)
            if hit_3d is None:
                hit_3d = np.array([position[0], 28.0 + jump_y_offset, position[1]], dtype=np.float32)
            create_firework_3d(hit_3d)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            trigger_hero_right_click_ability()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                start_jump()
            elif event.key == pygame.K_p:
                is_perspective = not is_perspective
            elif event.key == pygame.K_1:
                camera_preset = 0
                cached_mini_scaled = None
            elif event.key == pygame.K_2:
                camera_preset = 1
                cached_mini_scaled = None
            elif event.key == pygame.K_3:
                camera_preset = 2
                cached_mini_scaled = None
            elif event.key == pygame.K_4:
                camera_preset = 3
                cached_mini_scaled = None
            elif event.key == pygame.K_5:
                camera_preset = 4
                cached_mini_scaled = None
            elif event.key == pygame.K_v:
                camera_preset = (camera_preset + 1) % 5
                cached_mini_scaled = None
            elif event.key == pygame.K_c:
                hero_index = (hero_index + 1) % len(HERO_NAMES)
                dragon_breath_timer = 0.0
                ufo_laser_timer = 0.0
                cached_mini_scaled = None
            elif event.key == pygame.K_t:
                bilinear_filtering = not bilinear_filtering
            elif event.key == pygame.K_g:
                fog_enabled = not fog_enabled
            elif event.key == pygame.K_f:
                create_firework_3d(np.array([position[0], 26.0 + jump_y_offset, position[1]], dtype=np.float32))
            elif event.key == pygame.K_F1:
                debug_mode = 0 if debug_mode == 1 else 1
            elif event.key == pygame.K_F2:
                debug_mode = 0 if debug_mode == 2 else 2
            elif event.key == pygame.K_F3:
                debug_mode = 0 if debug_mode == 3 else 3
            elif event.key == pygame.K_F4:
                show_colliders = not show_colliders
            elif event.key == pygame.K_F5:
                quality_idx = (quality_idx + 1) % len(QUALITY_PRESETS)
                rw, rh = compute_buffer_size(WIDTH, HEIGHT, quality_idx)
                update_render_buffers(rw, rh)
            elif event.key == pygame.K_F12:
                save_screenshot()
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                camera_zoom = min(2.4, camera_zoom + 0.12)
            elif event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                camera_zoom = max(0.45, camera_zoom - 0.12)
            elif event.key == pygame.K_r:
                score = 0
                level = 1
                generate_level()

    # Vertical Euler jump integration + input buffering (Section 11.3)
    # 垂直方向显式欧拉积分跳跃物理计算 + 落地前预输入缓冲机制（对应实验报告第 11.3 节）
    if jump_buffer > 0.0:
        jump_buffer = max(0.0, jump_buffer - dt)
    if jump_y_offset > 0.0 or vertical_vel > 0.0:
        vertical_vel -= GRAVITY * dt
        jump_y_offset += vertical_vel * dt
        if jump_y_offset <= 0.0:
            jump_y_offset = 0.0
            vertical_vel = 0.0
            jump_cooldown = 0.0
            if jump_buffer > 0.0:
                start_jump()
    if jump_cooldown > 0.0:
        jump_cooldown = max(0.0, jump_cooldown - dt)

    keys = pygame.key.get_pressed()

    # Camera orbit & elevation pitch controls (clamped safely)
    # 相机环绕方位角（Q/E）与俯仰角（I/K）控制（第一人称/追尾模式下 Q/E 控制角色原地转向）
    if camera_preset in (2, 3):
        if keys[pygame.K_q]:
            hero_yaw += 2.4 * dt
        if keys[pygame.K_e]:
            hero_yaw -= 2.4 * dt
    else:
        if keys[pygame.K_q]:
            camera_yaw -= 1.8 * dt
        if keys[pygame.K_e]:
            camera_yaw += 1.8 * dt
    if keys[pygame.K_i]:
        camera_pitch_offset = min(0.95, camera_pitch_offset + 1.1 * dt)
    if keys[pygame.K_k]:
        camera_pitch_offset = max(-0.55, camera_pitch_offset - 1.1 * dt)

    input_forward = 0.0
    input_right = 0.0
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        input_forward += 1.0
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        input_forward -= 1.0
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        input_right -= 1.0
    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        input_right += 1.0

    if camera_preset in (2, 3):
        if input_right != 0.0:
            hero_yaw -= input_right * 2.6 * dt
        if input_forward != 0.0:
            hero_moving = True
            fwd_vec = np.array([math.sin(hero_yaw), math.cos(hero_yaw)], dtype=float)
            move_player(fwd_vec * input_forward, dt)
            spark_timer += dt
            while spark_timer >= SPARK_INTERVAL:
                create_spark(position, y_height=4.0 + jump_y_offset)
                spark_timer -= SPARK_INTERVAL
        else:
            hero_moving = (input_right != 0.0)
            spark_timer = 0.0
    elif input_forward != 0.0 or input_right != 0.0:
        hero_moving = True
        fwd_vec = np.array([-math.sin(camera_yaw), -math.cos(camera_yaw)], dtype=float)
        right_vec = np.array([math.cos(camera_yaw), -math.sin(camera_yaw)], dtype=float)
        direction = fwd_vec * input_forward + right_vec * input_right
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction /= norm
            move_player(direction, dt)
            hero_yaw = math.atan2(direction[0], direction[1])
            spark_timer += dt
            while spark_timer >= SPARK_INTERVAL:
                create_spark(position, y_height=4.0 + jump_y_offset)
                spark_timer -= SPARK_INTERVAL
    else:
        hero_moving = False
        spark_timer = 0.0

    t_frame = pygame.time.get_ticks() / 1000.0
    update_hero_abilities(dt)
    check_water_collision()
    update_enemies(dt)
    check_enemy_collision()
    update_medals(t_frame)
    check_finish(dt)
    update_particles(dt)

    t0_render = time.perf_counter()
    V_main, P_main, far_main, cull_info, eye_pos, aim_dist_main = get_camera_matrices(
        camera_preset, is_perspective, RENDER_W / RENDER_H
    )
    frame_buf, wire_edges, last_tri_count = render_main_scene(
        V_main, P_main, far_main, cull_info, aim_dist=aim_dist_main
    )
    last_render_ms = (time.perf_counter() - t0_render) * 1000.0

    pygame.surfarray.blit_array(render_surface, frame_buf.swapaxes(0, 1))
    pygame.transform.scale(render_surface, (WIDTH, HEIGHT), screen)

    if debug_mode == 1 and wire_edges:
        sx_scale = WIDTH / RENDER_W
        sy_scale = HEIGHT / RENDER_H
        for p0, p1, p2 in wire_edges:
            pts = [
                (int(p0[0] * sx_scale), int(p0[1] * sy_scale)),
                (int(p1[0] * sx_scale), int(p1[1] * sy_scale)),
                (int(p2[0] * sx_scale), int(p2[1] * sy_scale)),
            ]
            pygame.draw.polygon(screen, (0, 255, 140), pts, 1)

    if show_colliders:
        draw_collision_footprints(V_main, P_main)

    draw_ui(clock.get_fps(), eye_pos)
    pygame.display.flip()

pygame.quit()
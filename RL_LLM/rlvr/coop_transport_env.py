"""
coop_transport_env.py
=====================
2台のロボットが協調して荷物を迷路状の経路で搬送する MARL 環境
(PettingZoo ParallelEnv 互換 / 依存: numpy のみ。pettingzoo, gymnasium, pyyaml, matplotlib は任意)

設計方針
--------
* 物理: 2D 円(ロボット/荷物) × 占有グリッド(壁・障害物) の軽量運動学。1step が高速で大量サンプリング向き。
  (PyBullet 版へ移す場合も、Env 層 (報酬/観測/終了判定) はそのまま流用できるよう物理を `_step_physics` に隔離)
* 視覚: 自己中心の「レイスキャン画像」 (n_rays, 5)  [depth, is_wall, is_partner, is_cargo, goal_seen]
  壁による遮蔽あり・FOV/解像度/距離は SensorConfig で変更可。部分観測。
* 報酬: ★本コードの核心★ ``RewardConfig`` のコメントと ``_compute_rewards`` を参照。
  - 密な進捗は「ポテンシャルベース報酬整形 F = γΦ(s') - Φ(s)」だけで与える (最適方策を変えず、往復/グリップ連打で稼げない)
  - 進捗は迷路の「測地距離 (経路距離)」で測る (ユークリッド距離は曲がり角で局所解になる)
  - 報酬成分を info["reward_components"] に全て出力 (チューニング/デバッグ用)
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field, is_dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# 任意依存 (無ければ最小シムで代替)
# ----------------------------------------------------------------------------
try:  # pragma: no cover
    from gymnasium import spaces
except Exception:  # pragma: no cover
    class _Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.dtype = dtype
            low = np.asarray(low, dtype=dtype)
            high = np.asarray(high, dtype=dtype)
            self.shape = tuple(shape) if shape is not None else low.shape
            self.low = np.broadcast_to(low, self.shape).copy()
            self.high = np.broadcast_to(high, self.shape).copy()

        def sample(self):
            lo = np.where(np.isfinite(self.low), self.low, -1.0)
            hi = np.where(np.isfinite(self.high), self.high, 1.0)
            return np.random.uniform(lo, hi).astype(self.dtype)

        def contains(self, x):
            x = np.asarray(x)
            return x.shape == self.shape and bool(np.all(x >= self.low) and np.all(x <= self.high))

    class _Dict(dict):
        def sample(self):
            return {k: v.sample() for k, v in self.items()}

        def contains(self, x):
            return all(self[k].contains(x[k]) for k in self)

    class spaces:  # type: ignore
        Box = _Box
        Dict = _Dict

try:  # pragma: no cover
    from pettingzoo import ParallelEnv
except Exception:  # pragma: no cover
    class ParallelEnv:  # type: ignore
        pass


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
@dataclass
class MapConfig:
    res: float = 0.25                 # グリッド解像度 [m/cell]
    margin: float = 1.5               # 外周余白 [m]
    # --- 難易度 0 → 1 で線形に変化する量 (easy → hard) ---
    lattice_n_easy: int = 4           # 経路ノード格子 (n x n)
    lattice_n_hard: int = 6
    spacing_easy: float = 4.0         # ノード間隔 [m]
    spacing_hard: float = 3.2
    width_easy: float = 2.4           # 通路幅 [m]  (ペアが横並びで通れるのは 1.2m 強)
    width_hard: float = 1.3
    edges_easy: int = 3               # 経路セグメント数
    edges_hard: int = 11
    gate_gap_easy: float = 1.6        # 関門の隙間 [m]  (1.0m では横並び不可 → 縦列へ隊形変更が必要)
    gate_gap_hard: float = 1.0
    # --- 難易度 1 での個数 (0 → この値) ---
    gates_hard: int = 3               # 関門 (通路の途中に張り出す壁)
    detours_hard: int = 2             # 迂回路 (本線の 1 区間に並行する別ルート)
    blocks_hard: int = 2              # 通行不能の塞ぎ壁 (迂回路のある区間のみに設置 → 迂回が必須)
    branches_hard: int = 4            # 行き止まりのおとり分岐 (長さ 1〜2)
    obstacles_hard: int = 8           # 通路内のランダムブロック
    # --- 検証 ---
    verify: bool = True               # 生成後に verify_map で経路確保を検査 (不合格は再生成)
    max_attempts: int = 30            # 指定難易度での最大再生成回数 (超えたら難易度を下げる)
    difficulty: float = 0.0           # 0..1 (reset(options={"difficulty": x}) で上書き可)


@dataclass
class RobotConfig:
    radius: float = 0.20
    max_v: float = 0.6                # [m/s]
    max_omega: float = 2.0            # [rad/s]
    vel_smooth: float = 0.5           # 指令への一次遅れ係数 (1=即時)
    grip_on: float = 0.6              # grip 指令ヒステリシス (>on で ON, <off で OFF)
    grip_off: float = 0.4
    grip_release_patience: int = 3    # grip OFF 指令が N step 連続したときだけ解除 (1=従来)。確率的方策のチラつきで落とさない


@dataclass
class CargoConfig:
    radius: float = 0.25
    grip_range: float = 0.75          # ロボット-荷物 中心距離がこれ以下で保持可能
    max_sep: float = 1.2              # 搬送中 ロボット間距離がこれを超えると落下
    regrip_cooldown: int = 5          # 落下後の再保持禁止ステップ数 (落下→即再保持ループ対策)


@dataclass
class SensorConfig:
    n_rays: int = 48                  # 視野を広げた分レイ数も増やす (荷物を挟む横並びでは側方の壁/相手が重要)
    fov_deg: float = 300.0            # 後方 60° 以外を見る
    max_range: float = 6.0
    ray_step: float = 0.1
    cmd_obs: bool = True              # 上位プランナの指令(速度/役割/隊形)を観測に含める。False でアブレーション
    near_range: float = 1.5           # 近接センサ: この距離内の荷物は FOV 外でも相対位置が分かる (真横で見失う罠の防止)
    comm_range: float = 6.0           # この距離内なら相手ロボット状態を共有 (通信/近接認識)
    nav_hint: bool = True             # True: 経路方向ヒント(ナビ) を観測に含める / False: ハードモード


@dataclass
class RewardConfig:
    """
    報酬設計の考え方 (スケール: ゴール=+10 を基準にする)
    ---------------------------------------------------------------
    [A] 密な誘導 = ポテンシャルベース整形のみ  F = γΦ(s') − Φ(s)
        Φ_team  = carry_weight * clip(1 − 荷物の測地距離/初期測地距離, 0, 1) + hold_weight * 保持中
        Φ_i     = approach_weight * (1 − 荷物までの残距離/approach_norm) [未保持時] + ready_weight * (射程内&grip ON)
        ※ Φ は常に 0 以上にする。Φ<0 だと γ<1 のとき静止しているだけで (γ−1)Φ>0 が毎step入る(idle ハック)。
        → 保持=+hold_weight, 落下=−hold_weight が自動で付く (保持成功報酬/落下ペナルティ相当)。
          往復・保持/解除の連打は Φ の telescoping で合計ゼロ(γ<1 ならむしろ微損) = 報酬ハックできない。
    [B] 疎で大きい報酬 = ゴール(+10, 保持解除で成功)。失敗(落下回数超過)は軽い負報酬。
    [C] 非ポテンシャル項(小さく): 時間, 追加落下ペナルティ, 衝突, 間隔逸脱, 隊形。
        これらは [A] の合計(最大 ≒ carry+hold+approach ≒ 6.3)より十分小さく保ち、進捗信号を潰さない。
        (衝突 −5/step のような大きな値は「動かない」が最適になる典型的失敗原因)
    [E] 安全搬送: 障害物を回避し荷物を落とさないと加点 (safe_progress / clean_delivery)、接触・接触後の落下は弱いペナルティ。
        加点は「新記録の進捗」と「ゴール時」にだけ付く有限量 → 往復や静止で稼ぐ報酬ハックができない。
    [D] クレジットアサインメント: チーム項は全員同額、個別項(接近/準備/自分の衝突)は各自に付与。
    """
    gamma: float = 0.99               # ★学習アルゴリズムの γ と必ず揃える★
    # --- potential (dense) ---
    carry_weight: float = 5.0
    hold_weight: float = 1.0
    approach_weight: float = 0.5
    approach_norm: float = 6.0        # [m]
    ready_weight: float = 0.2
    # --- sparse ---
    goal_reward: float = 10.0
    failure_penalty: float = -2.0
    # --- small non-potential terms ---
    time_penalty: float = -0.005
    drop_penalty: float = -0.5        # 落下イベント1回あたり(ポテンシャル由来の -hold_weight に加算)
    collision_penalty: float = -0.03  # 壁/相手との接触 1step あたり (個別, 弱め)
    collision_onset_penalty: float = -0.05  # 接触の開始時だけ追加 (個別)
    collision_penalty_cap: float = -2.0     # 1エピソードの接触ペナルティ累計の下限 (個別)。滑走で嵩まないよう頭打ち
    cargo_collision_penalty: float = -0.02 # 搬送中の荷物が壁に接触 (チーム)
    hit_drop_penalty: float = -0.3    # 接触の直後(hit_drop_window step 以内)に荷物を落としたときの追加ペナルティ (チーム, 弱め)
    hit_drop_window: int = 10
    # --- 安全搬送 (障害物をうまく回避し、荷物を落とさない) への加点。どちらも総量に上限があり、その場で稼げない ---
    # [E] safe_progress: 保持したまま経路を「新記録」で前進した分(進捗率の増分)にだけ、壁との余裕度に応じて加点。
    #     新記録のみなので 往復/静止/保持の連打では稼げない。落とすと保持が切れて止まる。総量 <= safe_progress_weight。
    #     余裕度 = 1 − (1−safe_floor) × (壁に safe_margin 以内に近づいた物体の割合)  [物体: ロボット2 + 荷物]
    safe_progress_weight: float = 2.0
    safe_margin: float = 0.10         # 壁との距離がこれ未満なら「ニアミス」[m]
    safe_floor: float = 0.4           # 全物体がニアミスでも進捗の 40% は加点 (狭い通路で隊形が取れない場合を潰さない)
    # [F] clean_delivery: ゴール時、落下と接触が少ないほど加点 = bonus × (1−落下/max_drops) × (1−接触step/clean_collision_scale)
    clean_delivery_bonus: float = 2.0
    clean_collision_scale: int = 50
    sep_weight: float = 0.05          # 間隔が落下限界に近づくほど罰 (落下の予防信号)
    sep_soft_frac: float = 0.8
    # --- constellation reward (decPLM 由来) ---
    # 「荷物に剛結合されているかのように振る舞え」: 各ロボットの点群(中心/前方点/側方点)を、
    # ペア剛体フレーム(荷物中心 + 進行方向)から決まる目標点群に合わせる。Φ>=0 のポテンシャルとして与える(idleハック防止)。
    constellation_enabled: bool = True
    constellation_weight: float = 0.5   # 保持中に完全一致したときの Φ (個別)
    constellation_sigma: float = 0.2    # d_con に対するガウス幅 [m]
    constellation_pair_dist: float = 0.8  # 目標ロボット間距離 d0 [m] (< max_sep)
    constellation_ell: float = 0.30     # 点群の腕の長さ [m]
    # --- 指令追従 (decPLM の追従項に相当): 上位プランナの指令速度への速度追従 (個別) ---
    # 静止では点が取れない (目標が動く)。指令が 0 のとき(ゴール停止など)は報酬も 0。weight=0 で無効 (アブレーション用)
    track_weight: float = 0.02        # 1 step あたりの最大値
    track_sigma: float = 0.15         # 速度誤差のガウス幅 [m/s]
    # --- formation (optional; constellation と役割が重なるので既定は OFF) ---
    formation_enabled: bool = False
    formation_weight: float = 0.02    # 狭い箇所で、ペア軸が進行方向に直交(横並び)なら加点
    narrow_wide: float = 1.0          # 半幅[m]: これ以上は広いとみなし隊形報酬なし
    narrow_tight: float = 0.65
    # --- 個別/チーム配分 ---
    individual_scale: float = 1.0     # 個別項の係数 (0 で完全チーム報酬)


@dataclass
class TerminationConfig:
    max_steps: int = 600              # 制限時間の下限。実際は max(max_steps, 経路長[m] × steps_per_meter)
    steps_per_meter: float = 35.0     # 搬送速度 約0.29m/s を想定 (dt=0.1, 減速・接近・旋回の余裕込み)。長い迷路で物理的に時間切れにならないようにする
    max_drops: int = 5                # 落下 (重複含む) がこれに達したら失敗
    goal_radius: float = 0.7
    stage_a_drop_terminates: bool = True  # ステージ A: 落下=即失敗終了 (保持維持の学習サイクルを短く高頻度に)
    auto_release_steps: int = 0       # >0: ゴール内で保持し続けたら自動成功 (序盤の学習補助。0=仕様通り解除が必要)


@dataclass
class PlannerConfig:
    """上位プランナ: 検証済みの経路(測地距離場)から、荷物(ペア)への指令を作る。decPLM が前提とする
    「上位が物体への速度指令と接触フレーム(役割)を与える」部分。下位方策はこの指令を追従する。"""
    speed: float = 0.45               # 指令の最大速度 [m/s] (max_v=0.6 の 75%)
    corner_angle: float = 0.5         # 先読み区間で進行方向がこれ以上変わるなら曲がり角とみなす [rad]
    slow_corner: float = 0.7          # 曲がり角手前の速度係数
    narrow_clearance: float = 0.7     # 先読み区間の最小の通路半幅(周囲 0.5m の最大クリアランス)がこれ未満なら減速 [m]
    slow_narrow: float = 0.75
    goal_slow_dist: float = 1.5       # ゴール手前でこの距離をかけて減速 (ゴール内では 0)
    lookahead: float = 1.5            # 先読み距離 [m]
    inline_clearance: float = 0.8     # 先読み区間の最小クリアランスがこれ未満 → 縦列隊形を指令 [m]
    inline_release: float = 0.85      # これを超えたら横並びへ戻す (ヒステリシス。通路幅から得られる最大値 ≈0.875 より小さくすること)
    axis_rate: float = 0.08           # 隊形軸の最大回転 [rad/step] (隊形切替をなめらかに)


@dataclass
class EnvConfig:
    dt: float = 0.1
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    map: MapConfig = field(default_factory=MapConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    cargo: CargoConfig = field(default_factory=CargoConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    term: TerminationConfig = field(default_factory=TerminationConfig)


def load_config(src=None) -> EnvConfig:
    """dict もしくは YAML パスから EnvConfig を構築 (部分指定可)。"""
    cfg = EnvConfig()
    if src is None:
        return cfg
    if isinstance(src, str):
        import yaml
        with open(src, "r", encoding="utf-8") as f:
            src = yaml.safe_load(f) or {}

    def upd(obj, d):
        for k, v in d.items():
            cur = getattr(obj, k)
            if is_dataclass(cur):
                upd(cur, v)
            else:
                setattr(obj, k, type(cur)(v) if cur is not None else v)

    upd(cfg, src)
    return cfg


# ----------------------------------------------------------------------------
# Map
# ----------------------------------------------------------------------------
SQ2 = math.sqrt(2.0)
_N8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def _cheb_dist_cells(wall: np.ndarray) -> np.ndarray:
    """壁からのチェビシェフ距離[cell] (壁=0, 壁に接する空きセル=1, ...)。"""
    cur = ~wall
    d = np.zeros(wall.shape, dtype=np.int32)
    lvl = 1
    while cur.any():
        d[cur] = lvl
        p = np.pad(cur, 1)
        cur = (cur & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
               & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:])
        lvl += 1
    return d


def _reachable(mask: np.ndarray, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    if not (mask[a] and mask[b]):
        return False
    W, H = mask.shape
    seen = np.zeros_like(mask)
    seen[a] = True
    dq = deque([a])
    while dq:
        x, y = dq.popleft()
        if (x, y) == b:
            return True
        for dx, dy in _N8[:4]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and mask[nx, ny] and not seen[nx, ny]:
                seen[nx, ny] = True
                dq.append((nx, ny))
    return False


def _dijkstra(mask: np.ndarray, cost: np.ndarray, src: Tuple[int, int], res: float) -> np.ndarray:
    W, H = mask.shape
    m = mask.ravel().tolist()
    c = cost.ravel().tolist()
    dist = [math.inf] * (W * H)
    s = src[0] * H + src[1]
    dist[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        x, y = divmod(u, H)
        for dx, dy in _N8:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            v = nx * H + ny
            if not m[v]:
                continue
            if dx != 0 and dy != 0 and not (m[(x + dx) * H + y] and m[x * H + (y + dy)]):
                continue  # 角抜け禁止
            nd = d + (SQ2 if dx and dy else 1.0) * res * 0.5 * (c[u] + c[v])
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return np.array(dist).reshape(W, H)


@dataclass
class GridMap:
    wall: np.ndarray
    res: float
    start_pos: np.ndarray
    start_dir: np.ndarray
    cargo_pos: np.ndarray
    goal_pos: np.ndarray
    clear_cells: np.ndarray
    field: np.ndarray        # ゴールまでの測地距離 (壁際コスト加重)
    flow: np.ndarray         # 先読み経路方向 (W,H,2)
    G0: float                # 荷物初期位置の測地距離 (正規化用)
    n_corners: int
    size_m: Tuple[float, float]
    spawn_lat: float = 0.45                    # ステージ B のロボット初期位置の横オフセット (通路幅に応じて設定)
    block_mask: Optional[np.ndarray] = None    # 通行不能の塞ぎ壁のセル (描画用)
    route: Optional[np.ndarray] = None         # 検証済みの荷物→ゴール経路 (m, (K,2))
    report: dict = field(default_factory=dict) # 検証レポート (経路長・最小幅・曲がり角数・個数など)
    local_cc: Optional[np.ndarray] = None      # 周囲 5x5 セルの最大 cc (= 通路そのものの広さ。経路の寄り方に依存しない)

    def cell(self, p) -> Tuple[int, int]:
        W, H = self.wall.shape
        return (int(np.clip(p[0] / self.res, 0, W - 1)), int(np.clip(p[1] / self.res, 0, H - 1)))

    def geo(self, p) -> float:
        """荷物位置の測地距離。壁際セルは高コスト(1000)で不連続になるため、周囲 3x3 セルの最小値で参照する。"""
        x, y = self.cell(p)
        v = self.field[max(x - 1, 0):x + 2, max(y - 1, 0):y + 2].min()
        return float(v) if np.isfinite(v) else self.G0 * 1.5

    def local_clearance_m(self, p) -> float:
        """周囲 0.5m 以内で最も壁から遠い点までの距離 = 通路の半幅の目安 (経路が壁際を通っても変わらない)。"""
        lc = self.local_cc if self.local_cc is not None else self.clear_cells
        return max(0.0, (lc[self.cell(p)] - 0.5) * self.res)

    def flow_dir(self, p) -> np.ndarray:
        return self.flow[self.cell(p)]

    def clearance_m(self, p) -> float:
        return max(0.0, (self.clear_cells[self.cell(p)] - 0.5) * self.res)

    def hits(self, p, r: float) -> bool:
        """円(中心p, 半径r) が壁セルと重なるか。"""
        res = self.res
        W, H = self.wall.shape
        ix0, ix1 = int((p[0] - r) / res), int((p[0] + r) / res)
        iy0, iy1 = int((p[1] - r) / res), int((p[1] + r) / res)
        if p[0] - r < 0 or p[1] - r < 0 or ix1 >= W or iy1 >= H:
            return True
        sub = self.wall[ix0:ix1 + 1, iy0:iy1 + 1]
        if not sub.any():
            return False
        xs = np.arange(ix0, ix1 + 1) * res
        ys = np.arange(iy0, iy1 + 1) * res
        cx = np.clip(p[0], xs, xs + res)[:, None]
        cy = np.clip(p[1], ys, ys + res)[None, :]
        return bool((((cx - p[0]) ** 2 + (cy - p[1]) ** 2 < r * r) & sub).any())


def _descend(field: np.ndarray, start: Tuple[int, int], max_steps: int) -> List[Tuple[int, int]]:
    """測地距離場を最急降下して、荷物位置からゴールへ向かうセル列(経路)を取り出す。"""
    W, H = field.shape
    cur, path = start, [start]
    for _ in range(max_steps):
        best, bv = cur, field[cur]
        if not np.isfinite(bv) or bv <= 0.0:
            break
        for dx, dy in _N8:
            n = (cur[0] + dx, cur[1] + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and field[n] < bv - 1e-9:
                best, bv = n, field[n]
        if best == cur:
            break
        cur = best
        path.append(cur)
    return path


def _count_corners(pts: np.ndarray, step: int = 4, thr: float = 0.7) -> int:
    """経路を 4 セル(=1m) 刻みで標本化し、進行方向が 0.7rad 以上変わる連続区間を曲がり角 1 つと数える。"""
    if len(pts) < 2 * step + 1:
        return 0
    hs = [math.atan2(*(pts[i + step] - pts[i])[::-1]) for i in range(0, len(pts) - step, step)]
    cnt, prev = 0, False
    for a, b in zip(hs[:-1], hs[1:]):
        turn = abs((b - a + math.pi) % (2 * math.pi) - math.pi) > thr
        cnt += int(turn and not prev)
        prev = turn
    return cnt


def verify_map(gm: "GridMap", robot_r: float, cargo_r: float, pair_half: float, goal_radius: float,
               carry_cells: int = 2) -> dict:
    """生成された迷路を「見直して」ゴールまでの経路が確保されているか検査する。 ok=False なら理由を reasons に返す。

    検査項目 (互いに独立な方法で二重に確認する)
      1. 荷物・ゴール中心が壁に埋まっていない                      (円 vs 壁セルの厳密判定)
      2. ステージ A/B のロボット初期位置 (両側) が壁と干渉しない
      3. 荷物 → ゴール が「搬送可能な幅」(壁から carry_cells セル以上) の格子上で連結    (BFS)
      4. ロボット初期位置 → 荷物 が連結                                              (BFS)
      5. 測地距離場がロボット/荷物位置で有限 (=ナビヒントが機能する)
      6. 距離場の最急降下で取り出した経路が、実際にゴールへ到達し、全区間で搬送幅を満たす
         (経路上を 0.05m 刻みで荷物円と壁の厳密衝突判定)                              (幾何)
    """
    reasons: List[str] = []
    sd = gm.start_dir
    perp = np.array([-sd[1], sd[0]])
    c_cell, g_cell = gm.cell(gm.cargo_pos), gm.cell(gm.goal_pos)
    if gm.hits(gm.cargo_pos, cargo_r):
        reasons.append("cargo_in_wall")
    if gm.hits(gm.goal_pos, cargo_r):
        reasons.append("goal_in_wall")
    spawns = []
    for base, half, tag in ((gm.start_pos, gm.spawn_lat, "B"), (gm.cargo_pos, pair_half, "A")):
        for sgn in (1.0, -1.0):
            p = base + perp * half * sgn
            spawns.append(p)
            if gm.hits(p, robot_r):
                reasons.append(f"spawn_{tag}_in_wall")
    carry = gm.clear_cells >= carry_cells
    if not _reachable(carry, c_cell, g_cell):
        reasons.append("no_carry_route")
    free1 = gm.clear_cells >= 1
    if not all(_reachable(free1, gm.cell(p), c_cell) for p in spawns):
        reasons.append("robots_cannot_reach_cargo")
    if not (np.isfinite(gm.field[c_cell]) and all(np.isfinite(gm.field[gm.cell(p)]) for p in spawns)):
        reasons.append("geodesic_infinite")

    W, H = gm.wall.shape
    cells = _descend(gm.field, c_cell, W * H)
    pts = (np.array(cells, dtype=float) + 0.5) * gm.res
    if cells[-1] != g_cell and np.linalg.norm(pts[-1] - gm.goal_pos) > goal_radius:
        reasons.append("route_does_not_reach_goal")
    min_cc = int(min(gm.clear_cells[c] for c in cells))
    if min_cc < carry_cells:
        reasons.append("route_too_narrow")
    bad = 0
    for p0, p1 in zip(pts[:-1], pts[1:]):                      # 経路を 0.05m 刻みで幾何判定
        n = max(int(np.linalg.norm(p1 - p0) / 0.05), 1)
        for k in range(n):
            if gm.hits(p0 + (p1 - p0) * k / n, cargo_r + 0.02):
                bad += 1
    if bad:
        reasons.append(f"route_collides({bad})")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1) if len(pts) > 1 else np.zeros(1)
    return dict(ok=not reasons, reasons=reasons, route=pts, route_len_m=float(seg.sum()),
                route_min_clear_m=float(max(0.0, (min_cc - 0.5) * gm.res)),
                route_narrow_frac=float(np.mean([gm.clear_cells[c] < 3 for c in cells])),
                n_corners=_count_corners(pts))


class MapGenerator:
    """難易度 d∈[0,1] で次を調整する迷路を生成し、verify_map で検証してから返す (不合格なら再生成)。

      * 迷路の大きさ  : 格子 4x4 → 6x6, 経路セグメント数 3 → 11
      * 通路幅        : 2.4m → 1.3m (ペアが横並びで通れるのは 1.2m 強 → 狭い所は隊形変更が必要)
      * 関門(gate)    : 通路の途中に壁を張り出して隙間 1.6m → 1.0m にする (横並びでは通れず縦列にする必要)
      * 迂回路(detour): 本線の 1 区間に並行する別ルートを作る (ループ)
      * 通行不能(block): 迂回路のある区間の通路を壁で塞ぐ → 塞がれた直進路がおとりになり、迂回が必須。
                         迂回路のある区間にしか置かない + verify で連結確認 → 必ずゴールへ行ける
      * 行き止まり    : 長さ 1〜2 セグメントのおとり分岐
      * 障害物        : 通路内のランダムブロック (搬送可能な経路が残る場合のみ採用)
    """

    DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    def __init__(self, cfg: MapConfig, robot_r: float, cargo_r: float, pair_half: float = 0.4,
                 goal_radius: float = 0.7):
        self.cfg, self.robot_r, self.cargo_r = cfg, robot_r, cargo_r
        self.pair_half, self.goal_radius = pair_half, goal_radius

    # ---- 経路グラフ ---------------------------------------------------------
    def _walk(self, rng, N: int, n_edges: int, straight_bias: float) -> List[Tuple[int, int]]:
        best: List[Tuple[int, int]] = []
        for _ in range(100):
            cur = (int(rng.integers(N)), int(rng.integers(N)))
            path, dr = [cur], None
            for _ in range(n_edges):
                c, w = [], []
                for d in self.DIRS:
                    nx = (cur[0] + d[0], cur[1] + d[1])
                    if 0 <= nx[0] < N and 0 <= nx[1] < N and nx not in path:
                        c.append((d, nx))
                        w.append(straight_bias if d == dr else 1.0)
                if not c:
                    break
                k = int(rng.choice(len(c), p=np.array(w) / sum(w)))
                dr, cur = c[k]
                path.append(cur)
            if len(path) > len(best):
                best = path
            if len(path) - 1 >= n_edges:
                break
        return best

    def _free_nbrs(self, u, N, used):
        return [(u[0] + a, u[1] + b) for a, b in self.DIRS
                if 0 <= u[0] + a < N and 0 <= u[1] + b < N and (u[0] + a, u[1] + b) not in used]

    # ---- 1 回分の生成 (未検証) ----------------------------------------------------
    def _generate_once(self, rng: np.random.Generator, difficulty: float, simple: bool) -> "GridMap":
        cfg = self.cfg
        d = 0.0 if simple else float(np.clip(difficulty, 0.0, 1.0))
        lerp = lambda a, b: a + (b - a) * d
        N = int(round(lerp(cfg.lattice_n_easy, cfg.lattice_n_hard)))
        spacing, width = lerp(cfg.spacing_easy, cfg.spacing_hard), lerp(cfg.width_easy, cfg.width_hard)
        n_edges = 1 if simple else max(2, int(round(lerp(cfg.edges_easy, cfg.edges_hard))))
        path = self._walk(rng, N, n_edges, straight_bias=1.5 - d)
        used = set(path)
        main = list(zip(path[:-1], path[1:]))
        edges = list(main)

        # 迂回路: 本線の中間区間 (u,v) に並行な 3 辺 (u→u2→v2→v) を追加。 (u,v) は後で塞ぐ候補
        detoured: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for _ in range(int(round(lerp(0, cfg.detours_hard)))):
            if len(main) < 3:
                break
            cand = list(range(1, len(main) - 1))
            rng.shuffle(cand)
            for i in cand:
                u, v = main[i]
                if (u, v) in detoured:
                    continue
                sides = [(0, 1), (0, -1)] if u[0] != v[0] else [(1, 0), (-1, 0)]
                rng.shuffle(sides)
                done = False
                for s in sides:
                    u2, v2 = (u[0] + s[0], u[1] + s[1]), (v[0] + s[0], v[1] + s[1])
                    if all(0 <= q[0] < N and 0 <= q[1] < N and q not in used for q in (u2, v2)):
                        edges += [(u, u2), (u2, v2), (v2, v)]
                        used |= {u2, v2}
                        detoured.append((u, v))
                        done = True
                        break
                if done:
                    break

        # 行き止まりのおとり分岐 (長さ 1〜2)
        for _ in range(int(round(lerp(0, cfg.branches_hard)))):
            if len(path) < 3:
                break
            cur = path[int(rng.integers(1, len(path) - 1))]
            for _ in range(int(rng.integers(1, 3))):
                opts = self._free_nbrs(cur, N, used)
                if not opts:
                    break
                nxt = opts[int(rng.integers(len(opts)))]
                edges.append((cur, nxt))
                used.add(nxt)
                cur = nxt

        res = cfg.res
        size = 2 * cfg.margin + (N - 1) * spacing
        W = H = int(math.ceil(size / res))
        node = lambda n: np.array([cfg.margin + n[0] * spacing, cfg.margin + n[1] * spacing])
        xs, ys = (np.arange(W) + 0.5) * res, (np.arange(H) + 0.5) * res
        free = np.zeros((W, H), dtype=bool)
        for u, v in edges:
            a, b = node(u), node(v)
            lo, hi = np.minimum(a, b) - width / 2, np.maximum(a, b) + width / 2
            free |= ((xs[:, None] >= lo[0]) & (xs[:, None] <= hi[0]) & (ys[None, :] >= lo[1]) & (ys[None, :] <= hi[1]))
        wall = ~free

        start, goal = node(path[0]), node(path[-1])
        sdir = node(path[1]) - start
        sdir /= np.linalg.norm(sdir)
        cargo = start + sdir * float(rng.uniform(1.3, 2.0))
        s_cell, g_cell = (int(start[0] / res), int(start[1] / res)), (int(goal[0] / res), int(goal[1] / res))
        c_cell = (int(cargo[0] / res), int(cargo[1] / res))

        def carry_ok(w):   # 荷物→ゴールが搬送幅で連結か (配置の採否判定用の簡易チェック。最終検証は verify_map)
            return _reachable(_cheb_dist_cells(w) >= 2, c_cell, g_cell)

        def fill(w, ax, a_lo, a_hi, c_lo, c_hi):
            A, C = (xs[:, None], ys[None, :]) if ax == 0 else (ys[None, :], xs[:, None])
            m = (A >= a_lo) & (A <= a_hi) & (C >= c_lo) & (C <= c_hi)
            w2 = w.copy()
            w2[m] = True
            return w2, m

        def geom(e):
            a, b = node(e[0]), node(e[1])
            ax = 0 if abs(b[0] - a[0]) > abs(b[1] - a[1]) else 1
            return ax, (a[ax] + b[ax]) / 2.0, a[1 - ax]       # 辺の軸 / 軸方向の中点 / 直交方向の中心

        block_mask = np.zeros((W, H), dtype=bool)
        n_gates = n_blocks = 0
        # 関門 (gate): 本線の中間区間の途中に隙間 gap だけ残して張り出す
        gap = lerp(cfg.gate_gap_easy, cfg.gate_gap_hard)
        cands = [e for e in main[1:-1]]
        rng.shuffle(cands)
        for e in cands[:int(round(lerp(0, cfg.gates_hard)))]:
            if gap >= width - 0.05:
                break
            ax, mid, c = geom(e)
            g0 = c - width / 2 + float(rng.uniform(0.0, width - gap))
            w2, m1 = fill(wall, ax, mid - res, mid + res, c - width / 2 - res, g0)
            w2, m2 = fill(w2, ax, mid - res, mid + res, g0 + gap, c + width / 2 + res)
            if carry_ok(w2):
                wall, n_gates = w2, n_gates + 1
        # 通行不能の障害物: 迂回路のある区間を塞ぐ
        rng.shuffle(detoured)
        for e in detoured[:int(round(lerp(0, cfg.blocks_hard)))]:
            ax, mid, c = geom(e)
            w2, m = fill(wall, ax, mid - 1.5 * res, mid + 1.5 * res, c - width / 2 - res, c + width / 2 + res)
            if carry_ok(w2):
                wall, n_blocks = w2, n_blocks + 1
                block_mask |= m
        # ランダムブロック
        n_obs = 0
        for _ in range(int(round(lerp(0, cfg.obstacles_hard)))):
            for _try in range(40):
                bw, bh = int(rng.integers(2, 4)), int(rng.integers(2, 4))
                x, y = int(rng.integers(1, W - bw)), int(rng.integers(1, H - bh))
                if wall[x:x + bw, y:y + bh].any():
                    continue
                ctr = np.array([(x + bw / 2) * res, (y + bh / 2) * res])
                if min(np.linalg.norm(ctr - q) for q in (start, cargo, goal)) < 2.0:
                    continue
                w2 = wall.copy()
                w2[x:x + bw, y:y + bh] = True
                if carry_ok(w2):
                    wall, n_obs = w2, n_obs + 1
                    break

        cc = _cheb_dist_cells(wall)
        # 壁際ほど高コスト。搬送できない細さ(cc<2)は実質通行禁止 → 最短経路は必ず搬送可能な幅を選ぶ
        # 通路の中央ほど安い (cc=5 以上で最小)。経路が壁際に張り付かず中央を通る → 指令/隊形判定が安定する
        cost = np.where(cc >= 2, 1.0 + 1.5 * np.clip((5 - cc) / 3.0, 0.0, 1.0), 1000.0)
        fld = _dijkstra(~wall, cost, g_cell, res)

        fpad = np.pad(fld, 1, constant_values=np.inf)
        bx, by = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
        best, nx_, ny_ = fld.copy(), bx.copy(), by.copy()
        for dx, dy in _N8:
            cand = fpad[1 + dx:1 + dx + W, 1 + dy:1 + dy + H]
            better = cand < best
            best = np.where(better, cand, best)
            nx_ = np.where(better, bx + dx, nx_)
            ny_ = np.where(better, by + dy, ny_)
        nxt = (nx_ * H + ny_).ravel()
        for _ in range(2):
            nxt = nxt[nxt]
        tx, ty = (nxt // H).reshape(W, H), (nxt % H).reshape(W, H)
        vec = np.stack([tx - bx, ty - by], -1).astype(np.float32)
        nrm = np.linalg.norm(vec, axis=-1, keepdims=True)
        flow = np.where(nrm > 0, vec / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)

        pad = np.pad(cc, 2)
        lcc = cc.copy()
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                lcc = np.maximum(lcc, pad[2 + dx:2 + dx + W, 2 + dy:2 + dy + H])
        gm = GridMap(wall=wall, res=res, start_pos=start, start_dir=sdir, cargo_pos=cargo, goal_pos=goal,
                     clear_cells=cc, local_cc=lcc, field=fld, flow=flow, G0=1.0, n_corners=0, size_m=(W * res, H * res),
                     spawn_lat=float(min(0.45, max(0.2, width / 2 - 0.25))), block_mask=block_mask)
        gm.G0 = max(gm.geo(cargo), 1.0)
        gm.report = dict(n_gates=n_gates, n_blocks=n_blocks, n_detours=len(detoured), n_obstacles=n_obs,
                         lattice_n=N, width_m=width, n_edges=len(edges))
        return gm

    # ---- 検証付きの生成 -------------------------------------------------------------
    def generate(self, rng: np.random.Generator, difficulty: float, simple: bool = False) -> "GridMap":
        """simple=True: 直線1区間・最大幅・障害物なし (ステージ A/B 用)。
        検証 (verify_map) に通るまで再生成する。通らない場合は難易度を下げて再試行し、最後は simple 迷路を返す。"""
        cfg = self.cfg
        plan = [(difficulty, cfg.max_attempts, simple)]
        if not simple:
            plan += [(difficulty * 0.7, 8, False), (difficulty * 0.4, 8, False)]
        plan.append((0.0, 8, True))
        tries = 0
        for dif, n, simp in plan:
            for _ in range(n):
                tries += 1
                gm = self._generate_once(rng, dif, simp)
                if not cfg.verify:
                    gm.report["verified"] = False
                    return gm
                rep = verify_map(gm, self.robot_r, self.cargo_r, self.pair_half, self.goal_radius)
                if rep["ok"]:
                    gm.route, gm.n_corners = rep.pop("route"), rep["n_corners"]
                    gm.report.update(rep, verified=True, attempts=tries, difficulty_used=dif,
                                     fallback=bool(dif != difficulty or simp != simple))
                    return gm
        raise RuntimeError("迷路の生成が検証を通りませんでした (設定を確認してください)")


# ----------------------------------------------------------------------------
# Curriculum helper
# ----------------------------------------------------------------------------
class Curriculum:
    """直近 window エピソードの成功率で難易度を上下 (env.reset(options={'difficulty': cur.difficulty}))。"""

    def __init__(self, window: int = 50, up: float = 0.8, down: float = 0.3, step: float = 0.1, start: float = 0.0):
        self.window, self.up, self.down, self.step = window, up, down, step
        self.difficulty = start
        self.hist: deque = deque(maxlen=window)

    def update(self, success: bool) -> float:
        self.hist.append(float(success))
        if len(self.hist) == self.window:
            sr = float(np.mean(self.hist))
            if sr >= self.up:
                self.difficulty = min(1.0, self.difficulty + self.step)
                self.hist.clear()
            elif sr <= self.down:
                self.difficulty = max(0.0, self.difficulty - self.step)
                self.hist.clear()
        return self.difficulty


class StageCurriculum:
    """decPLM 風の段階カリキュラム。 A(保持済み・直線) → B(未保持・直線: 接近+保持から) → C(迷路, 難易度を 0→1)。
    直近 window エピソードの成功率が up 以上で昇格、C では down 以下で難易度を下げる。
    使い方: obs,_ = env.reset(options=cur.options());  終了時 cur.update(success)"""
    STAGES = ("A", "B", "C")

    def __init__(self, window: int = 50, up: float = 0.8, down: float = 0.3, diff_step: float = 0.1,
                 start_stage: str = "A"):
        self.window, self.up, self.down, self.diff_step = window, up, down, diff_step
        self.idx = self.STAGES.index(start_stage)
        self.difficulty = 0.0
        self.hist: deque = deque(maxlen=window)

    @property
    def stage(self) -> str:
        return self.STAGES[self.idx]

    def options(self) -> dict:
        return {"stage": self.stage, "difficulty": self.difficulty}

    def level(self) -> str:
        """チェックポイントのベスト管理用ラベル (例: 'C_0.3')。"""
        return f"{self.stage}_{self.difficulty:.1f}"

    def state_dict(self) -> dict:
        return {"idx": self.idx, "difficulty": self.difficulty, "hist": list(self.hist)}

    def load_state_dict(self, d: dict):
        self.idx, self.difficulty = int(d["idx"]), float(d["difficulty"])
        self.hist = deque(d.get("hist", []), maxlen=self.window)

    def update(self, success: bool) -> dict:
        self.hist.append(float(success))
        if len(self.hist) == self.window:
            sr = float(np.mean(self.hist))
            if sr >= self.up:
                if self.idx < len(self.STAGES) - 1:
                    self.idx += 1
                else:
                    self.difficulty = min(1.0, self.difficulty + self.diff_step)
                self.hist.clear()
            elif sr <= self.down and self.idx == len(self.STAGES) - 1:
                self.difficulty = max(0.0, self.difficulty - self.diff_step)
                self.hist.clear()
        return self.options()


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
VEC_DIM = 27
STATE_DIM = 29
REWARD_KEYS = ["time", "carry", "hold", "approach", "ready", "constellation", "goal", "drop", "collision",
               "cargo_collision", "sep", "formation", "failure", "safe_progress", "clean_delivery", "hit_drop", "track"]

# 観測ベクトルの鏡映(左右反転)で符号が反転するインデックス: vy, omega, partner ry, partner sin(dyaw), cargo ry, nav dy
VEC_MIRROR_NEG = (1, 2, 5, 6, 11, 17, 22)
# 役割(role)・隊形軸(axis) は隊形モードに依存して反転する:  横並び(mode=0): 軸=進行方向の左法線 → 鏡映で軸x反転・role反転 /
# 縦列(mode=1): 軸=進行方向 → 鏡映で軸y反転・role不変。   s=2*mode-1 として  role'=role*s, axis_x'=axis_x*s, axis_y'=-axis_y*s
IDX_ROLE, IDX_MODE, IDX_AXIS_X, IDX_AXIS_Y = 23, 24, 25, 26


def mirror_obs_np(visual: np.ndarray, vector: np.ndarray):
    """自己中心観測の左右反転 (y→-y)。レイ順を反転し、y 成分/回転成分の符号を反転する。
    ネットワークの鏡像対称性(データ拡張/一貫性損失)に使う。最後の軸が特徴、visual は (..., R, C)。"""
    v = vector.copy()
    v[..., list(VEC_MIRROR_NEG)] *= -1.0
    sg = 2.0 * vector[..., IDX_MODE] - 1.0
    v[..., IDX_ROLE] = vector[..., IDX_ROLE] * sg
    v[..., IDX_AXIS_X] = vector[..., IDX_AXIS_X] * sg
    v[..., IDX_AXIS_Y] = -vector[..., IDX_AXIS_Y] * sg
    return np.flip(visual, axis=-2).copy(), v


class CooperativeTransportEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "coop_transport_v0"}

    def __init__(self, config: Optional[EnvConfig] = None, render_mode: Optional[str] = None):
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents: List[str] = []
        self.difficulty = self.cfg.map.difficulty
        self.stage = "C"   # A: 保持済みで開始(直線) / B: 未保持で開始(直線) / C: 迷路 (難易度=difficulty)
        self.rng = np.random.default_rng()
        self.map_gen = MapGenerator(self.cfg.map, self.cfg.robot.radius, self.cfg.cargo.radius,
                                    pair_half=self.cfg.reward.constellation_pair_dist / 2.0,
                                    goal_radius=self.cfg.term.goal_radius)
        s = self.cfg.sensor
        self._ray_off = np.deg2rad(np.linspace(-s.fov_deg / 2, s.fov_deg / 2, s.n_rays))
        self._ray_ts = np.arange(1, int(s.max_range / s.ray_step) + 1) * s.ray_step
        self.metrics_hist: deque = deque(maxlen=100)
        self.map: Optional[GridMap] = None
        self._fig = None

    # ---- spaces -------------------------------------------------------------
    @lru_cache(maxsize=None)
    def observation_space(self, agent=None):
        return spaces.Dict({
            "visual": spaces.Box(0.0, 1.0, shape=(self.cfg.sensor.n_rays, 5), dtype=np.float32),
            "vector": spaces.Box(-np.inf, np.inf, shape=(VEC_DIM,), dtype=np.float32),
        })

    @lru_cache(maxsize=None)
    def action_space(self, agent=None):
        # [vx, vy, omega, grip]  (vx,vy,omega は機体座標系, grip は 0..1 → ヒステリシスでバイナリ化)
        return spaces.Box(np.array([-1, -1, -1, 0], np.float32), np.array([1, 1, 1, 1], np.float32), dtype=np.float32)

    # ---- reset --------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "difficulty" in options:
            self.difficulty = float(options["difficulty"])
        if options and "stage" in options:
            assert options["stage"] in ("A", "B", "C")
            self.stage = options["stage"]
        cfg = self.cfg
        self.map = self.map_gen.generate(self.rng, self.difficulty, simple=self.stage in ("A", "B"))
        m = self.map
        self.agents = list(self.possible_agents)
        perp = np.array([-m.start_dir[1], m.start_dir[0]])
        sgn = 1.0 if self.rng.random() < 0.5 else -1.0
        lat = m.spawn_lat
        self.pos = np.stack([m.start_pos + perp * lat * sgn, m.start_pos - perp * lat * sgn]).astype(np.float64)
        base = math.atan2(m.start_dir[1], m.start_dir[0])
        self.yaw = base + self.rng.uniform(-0.3, 0.3, size=2)
        self.vel_b = np.zeros((2, 3))             # [vx_b, vy_b, omega]
        self.grip = np.zeros(2, dtype=bool)
        self.off_count = np.zeros(2, dtype=int)
        self.cargo = m.cargo_pos.astype(np.float64).copy()
        self.held = False
        self.cooldown = 0
        self.t = 0
        self.horizon = max(cfg.term.max_steps, int(math.ceil(m.report.get("route_len_m", 0.0) * cfg.term.steps_per_meter)))
        self.n_drops = 0
        self.drop_log = []
        self.held_steps = 0
        self.n_grips = 0
        self.goal_hold = 0
        self.collisions = 0
        self.last_contact_t = -10 ** 6          # 直近で壁/相手/荷物の接触があった step
        self.contact_prev = np.zeros(2, dtype=bool)
        self.coll_pen_sum = np.zeros(2)        # 接触ペナルティの累計 (個別, 負)
        self.n_hit_drops = 0
        self.f_best = float(np.clip(1.0 - self.map.geo(self.cargo) / self.map.G0, 0.0, 1.0))   # 進捗率の最高記録
        self.cargo_collisions = 0
        self.first_hold_t = -1
        if self.stage == "A":   # 保持(pinch)済みで開始: 隊形維持と搬送に学習を集中させる
            half = cfg.reward.constellation_pair_dist / 2.0
            self.pos = np.stack([m.cargo_pos + perp * half * sgn, m.cargo_pos - perp * half * sgn]).astype(np.float64)
            self.yaw = base + self.rng.uniform(-0.15, 0.15, size=2)
            self.grip[:] = True
            self.held = True
            self.n_grips = 1
            self.first_hold_t = 0
        self.ep_comp = {k: 0.0 for k in REWARD_KEYS}
        self.mode, self.axis_ang, self.min_clear = 0, 0.0, 1.0
        self.role, self.cmd, self.axis = np.array([1, -1]), np.zeros(2), np.array([1.0, 0.0])
        self._init_command()
        self._cmd_used = self.cmd.copy()
        self._phi = self._phi_parts()
        obs = {a: self._obs(i) for i, a in enumerate(self.agents)}
        return obs, {a: {"difficulty": self.difficulty, "stage": self.stage} for a in self.agents}

    # ---- 上位プランナ (指令生成) ------------------------------------------------------
    def _init_command(self):
        f = self.map.flow_dir(self.cargo).astype(float)
        if np.linalg.norm(f) > 0.5:
            self.axis_ang = math.atan2(f[1], f[0]) + math.pi / 2
        self._update_command(force_roles=True)
        if self.mode == 1 and np.linalg.norm(f) > 0.5:      # 狭い場所から始まる場合は最初から縦列軸にスナップ
            self.axis_ang = math.atan2(f[1], f[0])
            self._update_command(force_roles=True)

    def _update_command(self, force_roles: bool = False):
        """荷物(ペア)への指令を更新: 速度指令 cmd[m/s], 隊形モード(0=横並び/1=縦列), 隊形軸 axis, 役割 role(±1)。
        速度 = 経路方向 × speed を、曲がり角/狭所/ゴール付近で減速。 隊形軸は最大 axis_rate[rad/step] でなめらかに回転。
        役割は把持中は固定 (未把持の間は、軸に対する2台の位置関係から決める: 片方が +1, もう片方が -1)。"""
        pc, m = self.cfg.planner, self.map
        c = self.cargo
        f = m.flow_dir(c).astype(float)
        fn = float(np.linalg.norm(f))
        p, d = c.copy(), f.copy()
        clears, heads, pts = [m.local_clearance_m(c)], [], [c.copy()]
        if fn > 0.5:
            for _ in range(max(int(pc.lookahead / 0.5), 1)):
                p = p + d * 0.5
                d2 = m.flow_dir(p).astype(float)
                if np.linalg.norm(d2) < 0.5:
                    break
                d = d2
                heads.append(d2)
                pts.append(p.copy())
                clears.append(m.local_clearance_m(p))
        min_clear = float(min(clears))
        speed = pc.speed if fn > 0.5 else 0.0
        if heads and max(abs(math.atan2(f[0] * h[1] - f[1] * h[0], f[0] * h[0] + f[1] * h[1])) for h in heads) > pc.corner_angle:
            speed *= pc.slow_corner
        if min_clear < pc.narrow_clearance:
            speed *= pc.slow_narrow
        dg = float(np.linalg.norm(c - m.goal_pos))
        speed *= float(np.clip((dg - 0.5 * self.cfg.term.goal_radius) / pc.goal_slow_dist, 0.0, 1.0))
        if self._in_goal():
            speed = 0.0
        self.cmd = speed * (f / fn) if fn > 0.5 else np.zeros(2)
        self.min_clear = min_clear
        if self.mode == 0 and min_clear < pc.inline_clearance:
            self.mode = 1
        elif self.mode == 1 and min_clear > pc.inline_release:
            self.mode = 0
        if fn > 0.5:
            # 隊形軸の基準は「荷物位置の進行方向」ではなく「約1m先への弦の方向」: 角に入る前から軸が回り始め、
            # 先頭のロボットが角の外壁へ突っ込むのを避ける
            chord = (pts[2] - pts[0]) if len(pts) >= 3 else f
            base = math.atan2(chord[1], chord[0])
            tgt = base if self.mode == 1 else base + math.pi / 2
            wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
            d0, d1 = wrap(tgt - self.axis_ang), wrap(tgt + math.pi - self.axis_ang)   # 軸は ±π が等価: 近い方へ回す
            diff = d0 if abs(d0) <= abs(d1) else d1
            self.axis_ang += float(np.clip(diff, -pc.axis_rate, pc.axis_rate))
        self.axis = np.array([math.cos(self.axis_ang), math.sin(self.axis_ang)])
        if (not self.held) or force_roles:
            sgn = 1 if float(np.dot(self.pos[0] - self.pos[1], self.axis)) >= 0 else -1
            self.role = np.array([sgn, -sgn])

    # ---- physics helpers ----------------------------------------------------
    def _blocked(self, i: int, p: np.ndarray) -> int:
        """0: free / 1: wall / 2: robot / 3: cargo(未保持時) / 4: 搬送中の荷物が壁に接触"""
        r = self.cfg.robot.radius
        if self.map.hits(p, r):
            return 1
        if np.linalg.norm(p - self.pos[1 - i]) < 2 * r:
            return 2
        if not self.held and np.linalg.norm(p - self.cargo) < r + self.cfg.cargo.radius:
            return 3
        if self.held and self.map.hits((p + self.pos[1 - i]) / 2.0, self.cfg.cargo.radius):
            return 4   # 搬送中: 荷物(中点)が壁に当たる移動は不可 (壁に沿って滑れる)
        return 0

    def _move_robot(self, i: int, act: np.ndarray, ev: dict):
        rc, dt = self.cfg.robot, self.cfg.dt
        cmd = np.array([act[0] * rc.max_v, act[1] * rc.max_v, act[2] * rc.max_omega])
        self.vel_b[i] = rc.vel_smooth * cmd + (1 - rc.vel_smooth) * self.vel_b[i]
        self.yaw[i] += self.vel_b[i][2] * dt
        c, s = math.cos(self.yaw[i]), math.sin(self.yaw[i])
        vw = np.array([c * self.vel_b[i][0] - s * self.vel_b[i][1], s * self.vel_b[i][0] + c * self.vel_b[i][1]])
        new = self.pos[i] + vw * dt
        code = self._blocked(i, new)
        if code == 0:
            self.pos[i] = new
            return
        if code == 1:
            ev["wall_hit"][i] = True
        elif code == 2:
            ev["robot_hit"][i] = True
        elif code == 4:
            ev["cargo_hit"] = True
        # 壁/相手に沿って滑る
        for cand in (np.array([new[0], self.pos[i][1]]), np.array([self.pos[i][0], new[1]])):
            if self._blocked(i, cand) == 0:
                self.pos[i] = cand
                return
        self.vel_b[i][:2] = 0.0

    def _in_goal(self) -> bool:
        return bool(np.linalg.norm(self.cargo - self.map.goal_pos) <= self.cfg.term.goal_radius)

    def _release(self, ev: dict, stretch: bool = False):
        self.held = False
        self.goal_hold = 0
        if self._in_goal() and not stretch:
            ev["success"] = True
        else:
            ev["drop"] = True
            hit_now = any(ev["wall_hit"]) or any(ev["robot_hit"]) or ev["cargo_hit"]
            if hit_now or (self.t - self.last_contact_t) <= self.cfg.reward.hit_drop_window:
                ev["hit_drop"] = True              # 障害物/相手への接触の直後に落とした
                self.n_hit_drops += 1
            self.n_drops += 1
            self.drop_log.append((self.t, "stretch" if stretch else "release"))   # 診断用: 落下原因
            self.cooldown = self.cfg.cargo.regrip_cooldown

    # ---- step ---------------------------------------------------------------
    def step(self, actions: Dict[str, np.ndarray]):
        cfg = self.cfg
        self._cmd_used = self.cmd.copy()          # 方策が観測した指令 (追従報酬はこれに対して評価)
        lo, hi = self.action_space().low, self.action_space().high
        a = np.zeros((2, 4), np.float32)
        for i, ag in enumerate(self.possible_agents):
            if ag in actions:
                a[i] = np.clip(np.asarray(actions[ag], np.float32), lo, hi)
        self.t += 1
        ev = dict(drop=False, hit_drop=False, success=False, attach=False, cargo_hit=False,
                  wall_hit=[False, False], robot_hit=[False, False])

        # grip (ヒステリシス)
        for i in range(2):
            if a[i, 3] > cfg.robot.grip_on:
                self.grip[i] = True
                self.off_count[i] = 0
            elif a[i, 3] < cfg.robot.grip_off:
                self.off_count[i] += 1
                if self.off_count[i] >= cfg.robot.grip_release_patience:
                    self.grip[i] = False
            else:
                self.off_count[i] = 0

        # 移動 (処理順はランダム化して先手有利をなくす)
        prev = self.pos.copy()
        for i in self.rng.permutation(2):
            self._move_robot(int(i), a[i], ev)

        # 搬送中: 荷物は中点に拘束。壁に当たるなら両者の移動を取り消し
        if self.held:
            mid = self.pos.mean(0)
            if self.map.hits(mid, cfg.cargo.radius):   # 逐次移動の合成で稀に発生: 取消し
                self.pos = prev
                self.vel_b[:, :2] = 0.0
                ev["cargo_hit"] = True
            else:
                self.cargo = mid
            self.cargo_collisions += int(ev["cargo_hit"])
            if np.linalg.norm(self.pos[0] - self.pos[1]) > cfg.cargo.max_sep:
                self._release(ev, stretch=True)          # 間隔超過 → 落下
            elif not self.grip.all():
                self._release(ev)                        # 解除: ゴール内なら成功/それ以外は落下
        elif self.cooldown > 0:
            self.cooldown -= 1

        # 保持成立判定
        if not self.held and not ev["success"] and self.cooldown == 0 and self.grip.all():
            d = np.linalg.norm(self.pos - self.cargo, axis=1)
            sep = np.linalg.norm(self.pos[0] - self.pos[1])
            mid = self.pos.mean(0)
            if (d <= cfg.cargo.grip_range).all() and sep <= cfg.cargo.max_sep * 0.95 \
                    and not self.map.hits(mid, cfg.cargo.radius):
                self.held = True
                self.cargo = mid
                ev["attach"] = True
                self.n_grips += 1
                if self.first_hold_t < 0:
                    self.first_hold_t = self.t

        # ゴール内保持の自動成功 (任意)
        if self.held and cfg.term.auto_release_steps > 0:
            self.goal_hold = self.goal_hold + 1 if self._in_goal() else 0
            if self.goal_hold >= cfg.term.auto_release_steps:
                self.held = False
                ev["success"] = True
        self._update_command()                    # 新しい荷物位置に対する指令/隊形軸/役割
        self.held_steps += int(self.held)
        ev_collide = [ev["wall_hit"][i] or ev["robot_hit"][i] for i in range(2)]
        self.collisions += int(any(ev_collide))
        ev["contact"] = bool(any(ev_collide) or ev["cargo_hit"])
        if ev["contact"]:
            self.last_contact_t = self.t

        success = ev["success"]
        failure = (not success) and (self.n_drops >= cfg.term.max_drops or
                                     (ev["drop"] and self.stage == "A" and cfg.term.stage_a_drop_terminates))
        terminated = success or failure
        truncated = (not terminated) and self.t >= self.horizon

        rewards, comps = self._compute_rewards(ev, success, failure)
        obs = {ag: self._obs(i) for i, ag in enumerate(self.agents)}
        done = terminated or truncated
        infos = {ag: {"reward_components": comps[i]} for i, ag in enumerate(self.agents)}
        if done:
            stats = dict(success=success, steps=self.t, drops=self.n_drops, grips=self.n_grips,
                         collisions=self.collisions, cargo_collisions=self.cargo_collisions,
                         first_hold_t=self.first_hold_t, difficulty=self.difficulty,
                         final_geo_frac=self.map.geo(self.cargo) / self.map.G0,
                         comp_sum=dict(self.ep_comp), truncated=truncated, stage=self.stage,
                         drops_stretch=sum(c == "stretch" for _, c in self.drop_log),
                         drops_release=sum(c == "release" for _, c in self.drop_log),
                         first_drop_t=self.drop_log[0][0] if self.drop_log else -1,
                         held_frac=self.held_steps / max(self.t, 1), drops_after_hit=self.n_hit_drops)
            self.metrics_hist.append(stats)
            for ag in infos:
                infos[ag]["episode"] = stats
        term_d = {ag: terminated for ag in self.agents}
        trunc_d = {ag: truncated for ag in self.agents}
        if done:
            self.agents = []
        return obs, rewards, term_d, trunc_d, infos

    # ---- reward (★核心★) -----------------------------------------------------
    def _phi_parts(self, force_held: bool = False):
        rc = self.cfg.reward
        m = self.map
        # ★全 Φ を 0 以上にする★: Φ<0 だと静止でも (γ-1)Φ>0 が毎step貰える(idle ハック)。Φ>=0 なら静止のリークは<=0。
        carry = rc.carry_weight * float(np.clip(1.0 - m.geo(self.cargo) / m.G0, 0.0, 1.0))
        held = self.held or force_held
        hold = rc.hold_weight * float(held)
        d = np.linalg.norm(self.pos - self.cargo, axis=1)
        dd = np.maximum(0.0, d - 0.8 * self.cfg.cargo.grip_range)
        appr = rc.approach_weight * (1.0 - np.minimum(1.0, dd / rc.approach_norm)) * (0.0 if held else 1.0)
        ready = rc.ready_weight * ((d <= self.cfg.cargo.grip_range) & self.grip & (not held)).astype(float)
        return carry, hold, appr, ready, self._constellation_phi(force_held)

    def _constellation_phi(self, force_held: bool = False) -> np.ndarray:
        """各ロボットの点群(中心,前方,側方)と、ペア剛体フレームから決まる目標点群との距離 d_con による Φ_i。
        ペア剛体フレーム = 荷物中心 + 進行方向(経路フロー)。目標: 上位プランナの隊形軸(横並び/縦列)上で、
        役割(±1)に応じて荷物中心から ±d0/2 の位置に立ち、機首を進行方向へ向ける。保持中のみ >0。"""
        rc = self.cfg.reward
        out = np.zeros(2)
        if not rc.constellation_enabled or not (self.held or force_held):
            return out
        c = self.cargo
        fd = self.map.flow_dir(c)
        if np.linalg.norm(fd) > 0.5:
            psi = math.atan2(fd[1], fd[0])
        else:   # ゴール近傍などで進行方向が無い: 現在の機首の円平均
            psi = math.atan2(np.sin(self.yaw).sum(), np.cos(self.yaw).sum())
        e1, e2 = np.array([math.cos(psi), math.sin(psi)]), np.array([-math.sin(psi), math.cos(psi)])
        L = rc.constellation_ell
        for i in range(2):
            tc = c + float(self.role[i]) * (rc.constellation_pair_dist / 2.0) * self.axis   # 指令の隊形軸 × 役割
            f = np.array([math.cos(self.yaw[i]), math.sin(self.yaw[i])])
            l = np.array([-f[1], f[0]])
            P = np.stack([self.pos[i], self.pos[i] + L * f, self.pos[i] + L * l])
            T = np.stack([tc, tc + L * e1, tc + L * e2])
            d_con = float(((P - T) ** 2).sum(1).mean())
            out[i] = rc.constellation_weight * math.exp(-d_con / (2.0 * rc.constellation_sigma ** 2))
        return out

    def _compute_rewards(self, ev: dict, success: bool, failure: bool):
        rc, cc = self.cfg.reward, self.cfg.cargo
        g = rc.gamma
        pc, ph, pa, pr, pk = self._phi
        nc, nh, na, nr, nk = self._phi_parts(force_held=success)   # 成功時の解除で hold 分を失わせない
        self._phi = self._phi_parts()

        team = dict.fromkeys(REWARD_KEYS, 0.0)
        team["time"] = rc.time_penalty
        team["carry"] = g * nc - pc                    # ポテンシャル: 測地距離の縮小
        team["hold"] = g * nh - ph                     # ポテンシャル: 保持(+)/落下(−)
        team["goal"] = rc.goal_reward if success else 0.0
        team["drop"] = rc.drop_penalty if ev["drop"] else 0.0
        team["failure"] = rc.failure_penalty if failure else 0.0
        team["cargo_collision"] = rc.cargo_collision_penalty if ev["cargo_hit"] else 0.0
        if self.held:
            sep = float(np.linalg.norm(self.pos[0] - self.pos[1]))
            soft = rc.sep_soft_frac * cc.max_sep
            if sep > soft:
                team["sep"] = -rc.sep_weight * ((sep - soft) / (cc.max_sep - soft)) ** 2
            if rc.formation_enabled:
                narrow = float(np.clip((rc.narrow_wide - self.map.clearance_m(self.cargo))
                                       / (rc.narrow_wide - rc.narrow_tight), 0, 1))
                axis = self.pos[1] - self.pos[0]
                axis = axis / max(np.linalg.norm(axis), 1e-6)
                fd = self.map.flow_dir(self.cargo)
                align = abs(axis[0] * fd[1] - axis[1] * fd[0])   # 1: 進行方向に直交(横並び)
                team["formation"] = rc.formation_weight * narrow * align
        # --- 安全搬送への加点 / 接触後の落下 ---
        if ev["hit_drop"]:
            team["hit_drop"] = rc.hit_drop_penalty
        if self.held and not success:
            f = float(np.clip(1.0 - self.map.geo(self.cargo) / self.map.G0, 0.0, 1.0))
            gain = max(0.0, f - self.f_best)               # 新記録の進捗率だけ (往復では 0)
            if gain > 0.0:
                self.f_best = f
                m = rc.safe_margin
                near = [self.map.hits(self.pos[0], self.cfg.robot.radius + m),
                        self.map.hits(self.pos[1], self.cfg.robot.radius + m),
                        self.map.hits(self.cargo, cc.radius + m)]
                safety = 1.0 - (1.0 - rc.safe_floor) * (sum(near) / 3.0)
                team["safe_progress"] = rc.safe_progress_weight * gain * safety
        if success:
            clean = max(0.0, 1.0 - self.n_drops / max(self.cfg.term.max_drops, 1)) * \
                max(0.0, 1.0 - (self.collisions + self.cargo_collisions) / max(rc.clean_collision_scale, 1))
            team["clean_delivery"] = rc.clean_delivery_bonus * clean
        team_total = sum(team.values())

        rewards, comps = {}, []
        for i, ag in enumerate(self.possible_agents):
            ind = dict.fromkeys(REWARD_KEYS, 0.0)
            ind["approach"] = g * na[i] - pa[i]
            ind["ready"] = g * nr[i] - pr[i]
            ind["constellation"] = g * nk[i] - pk[i]       # ポテンシャル: 剛結合らしい振る舞い(個別)
            sp = float(np.linalg.norm(self._cmd_used))
            if self.held and not success and rc.track_weight > 0.0 and sp > 1e-6:
                cy, sy = math.cos(self.yaw[i]), math.sin(self.yaw[i])
                vw = np.array([cy * self.vel_b[i][0] - sy * self.vel_b[i][1], sy * self.vel_b[i][0] + cy * self.vel_b[i][1]])
                err = float(np.sum((vw - self._cmd_used) ** 2))
                ind["track"] = rc.track_weight * min(1.0, sp / 0.2) * math.exp(-err / rc.track_sigma ** 2)   # 指令速度への追従
            touching = bool(ev["wall_hit"][i] or ev["robot_hit"][i])
            if touching:
                pen = rc.collision_penalty + (0.0 if self.contact_prev[i] else rc.collision_onset_penalty)
                pen = max(pen, rc.collision_penalty_cap - self.coll_pen_sum[i])   # 累計が下限に達したら頭打ち
                self.coll_pen_sum[i] += pen
                ind["collision"] = pen
            self.contact_prev[i] = touching
            ind_total = rc.individual_scale * sum(ind.values())
            rewards[ag] = float(team_total + ind_total)
            c = {k: team[k] + rc.individual_scale * ind[k] for k in REWARD_KEYS}
            comps.append(c)
            for k in REWARD_KEYS:
                self.ep_comp[k] += c[k] / 2.0          # 2 エージェント平均
        return rewards, comps

    # ---- observation --------------------------------------------------------
    def _to_body(self, i: int, v: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.yaw[i]), math.sin(self.yaw[i])
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

    def _scan(self, i: int):
        s, m = self.cfg.sensor, self.map
        p = self.pos[i]
        ang = self.yaw[i] + self._ray_off
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)                       # (R,2)
        pts = p[None, None, :] + dirs[:, None, :] * self._ray_ts[None, :, None]
        ix, iy = (pts[..., 0] / m.res).astype(int), (pts[..., 1] / m.res).astype(int)
        W, H = m.wall.shape
        inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        hit = ~inb | m.wall[np.clip(ix, 0, W - 1), np.clip(iy, 0, H - 1)]
        wall_t = np.where(hit.any(1), self._ray_ts[hit.argmax(1)], s.max_range)

        def circ(c, r):
            rel = c - p
            b = dirs @ rel
            disc = b * b - (rel @ rel - r * r)
            t = b - np.sqrt(np.maximum(disc, 0.0))
            return np.where((disc >= 0) & (t > 0) & (t < s.max_range), t, np.inf)

        t_p = circ(self.pos[1 - i], self.cfg.robot.radius)
        t_c = circ(self.cargo, self.cfg.cargo.radius)
        depth = np.minimum(wall_t, np.minimum(t_p, t_c))
        is_p, is_c = (t_p <= depth) & np.isfinite(t_p), (t_c <= depth) & np.isfinite(t_c)
        is_w = ~(is_p | is_c)
        t_g = circ(m.goal_pos, self.cfg.term.goal_radius)
        inside = np.linalg.norm(m.goal_pos - p) < self.cfg.term.goal_radius
        goal_seen = (np.isfinite(t_g) & (t_g < wall_t)) | (inside & True)
        img = np.stack([depth / s.max_range, is_w, is_p, is_c, goal_seen], 1).astype(np.float32)
        return img, bool(is_c.any())

    def _obs(self, i: int) -> Dict[str, np.ndarray]:
        cfg, s, m = self.cfg, self.cfg.sensor, self.map
        img, cargo_vis = self._scan(i)
        j = 1 - i
        partner_rel = self.pos[j] - self.pos[i]
        pd = float(np.linalg.norm(partner_rel))
        p_avail = pd <= s.comm_range
        v: List[float] = []
        v += [self.vel_b[i][0] / cfg.robot.max_v, self.vel_b[i][1] / cfg.robot.max_v,
              self.vel_b[i][2] / cfg.robot.max_omega, float(self.grip[i])]                      # 4
        if p_avail:
            pr = self._to_body(i, partner_rel) / s.comm_range
            dy = self.yaw[j] - self.yaw[i]
            v += [pr[0], pr[1], math.sin(dy), math.cos(dy), float(self.grip[j]), 1.0]           # 6
        else:
            v += [0.0] * 6
        cargo_avail = cargo_vis or self.held or (float(np.linalg.norm(self.cargo - self.pos[i])) <= s.near_range)
        cd = float(np.linalg.norm(self.cargo - self.pos[i]))
        if cargo_avail:
            cr = self._to_body(i, self.cargo - self.pos[i]) / s.max_range
            v += [cr[0], cr[1], 1.0]
        else:
            v += [0.0, 0.0, 0.0]
        v += [float(self.held), float(cd <= cfg.cargo.grip_range),
              self.n_drops / max(cfg.term.max_drops, 1)]                                          # 計 16
        if s.nav_hint:
            fd = self._to_body(i, m.flow_dir(self.pos[i]))
            v += [fd[0], fd[1], min(m.geo(self.cargo) / m.G0, 1.5)]
        else:
            v += [0.0, 0.0, 0.0]
        v += [float(self._in_goal()), self.t / self.horizon]                                # 計 21
        if s.cmd_obs:   # 上位プランナの指令: 速度(自機座標, max_v 比) / 役割 / 隊形モード / 隊形軸(自機座標)
            cb, ab = self._to_body(i, self.cmd) / cfg.robot.max_v, self._to_body(i, self.axis)
            v += [cb[0], cb[1], float(self.role[i]), float(self.mode), ab[0], ab[1]]          # 計 27
        else:
            v += [0.0] * 6
        vec = np.asarray(v, np.float32)
        assert vec.shape == (VEC_DIM,)
        return {"visual": img, "vector": vec}

    def state(self) -> np.ndarray:
        """CTDE の集中 Critic 用グローバル状態 (正規化済み, 実行時には使わないこと)。"""
        m, cfg = self.map, self.cfg
        S = np.array(m.size_m)
        parts = []
        for i in range(2):
            parts += [*(self.pos[i] / S), math.sin(self.yaw[i]), math.cos(self.yaw[i]),
                      self.vel_b[i][0] / cfg.robot.max_v, self.vel_b[i][1] / cfg.robot.max_v, float(self.grip[i])]
        parts += [*(self.cargo / S), float(self.held), min(m.geo(self.cargo) / m.G0, 1.5)]
        parts += [*(m.goal_pos / S), self.t / self.horizon]
        parts += [*(self.cmd / cfg.robot.max_v), *self.axis, float(self.mode), float(self.role[0]),
                  m.local_clearance_m(self.cargo), self.min_clear]                                   # 特権情報 (Critic 用)
        st = np.asarray(parts, np.float32)
        assert st.shape == (STATE_DIM,)
        return st

    # ---- metrics / render ---------------------------------------------------
    def get_metrics(self) -> dict:
        h = list(self.metrics_hist)
        if not h:
            return {}
        succ = [e for e in h if e["success"]]
        return dict(episodes=len(h), success_rate=len(succ) / len(h),
                    mean_goal_time=float(np.mean([e["steps"] for e in succ])) if succ else float("nan"),
                    mean_drops=float(np.mean([e["drops"] for e in h])),
                    mean_collisions=float(np.mean([e["collisions"] for e in h])),
                    mean_final_geo_frac=float(np.mean([e["final_geo_frac"] for e in h])))

    def render(self):
        if self.map is None:
            return None
        m, ppc = self.map, 6
        W, H = m.wall.shape
        img = np.where(m.wall[..., None], np.array([60, 60, 70]), np.array([225, 225, 215])).astype(np.uint8)
        if m.block_mask is not None:
            img[m.block_mask] = (150, 60, 60)      # 通行不能の塞ぎ壁は赤茶色で表示
        img = np.repeat(np.repeat(img, ppc, 0), ppc, 1)
        X, Y = np.meshgrid((np.arange(W * ppc) + .5) * m.res / ppc, (np.arange(H * ppc) + .5) * m.res / ppc, indexing="ij")

        def disc(c, r, col):
            img[(X - c[0]) ** 2 + (Y - c[1]) ** 2 <= r * r] = col

        disc(m.goal_pos, self.cfg.term.goal_radius, (120, 220, 120))
        if self.held:
            for i in range(2):
                n = max(int(np.linalg.norm(self.pos[i] - self.cargo) / 0.05), 1)
                for k in range(n):
                    q = self.cargo + (self.pos[i] - self.cargo) * k / n
                    disc(q, 0.04, (30, 30, 30))
        disc(self.cargo, self.cfg.cargo.radius, (230, 160, 40) if not self.held else (240, 90, 30))
        for i, col in enumerate([(50, 90, 230), (200, 50, 200)]):
            disc(self.pos[i], self.cfg.robot.radius, col)
            tip = self.pos[i] + self.cfg.robot.radius * np.array([math.cos(self.yaw[i]), math.sin(self.yaw[i])])
            disc(tip, 0.06, (255, 255, 255))
        rgb = img.transpose(1, 0, 2)[::-1].copy()
        if self.render_mode == "human":  # pragma: no cover
            import matplotlib.pyplot as plt
            if self._fig is None:
                plt.ion()
                self._fig, self._ax = plt.subplots()
            self._ax.clear()
            self._ax.imshow(rgb)
            self._ax.axis("off")
            plt.pause(0.001)
        return rgb

    def close(self):
        if self._fig is not None:  # pragma: no cover
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None


def make_env(config=None, **kw) -> CooperativeTransportEnv:
    return CooperativeTransportEnv(load_config(config) if not isinstance(config, EnvConfig) else config, **kw)

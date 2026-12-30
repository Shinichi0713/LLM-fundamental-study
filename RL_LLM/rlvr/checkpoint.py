"""
checkpoint.py -- 周期保存・ローテーション・ベスト保存・最新保存を行うチェックポイント管理 (PyTorch 非依存)

設定は CheckpointConfig (コード上で変更) と、train_mappo.py の CLI 引数 (指定したものだけ上書き) の両方で行える。

保存されるファイル (out_dir 内)
  ckpt_it000050.pt     周期保存 (full: actor/critic/vnorm/optimizer/curriculum/iteration/steps → resume 用)
  actor_it000050.pt    同じ周期の actor のみ (軽量・配備/評価用。save_actor_only=True のとき)
  latest.pt            最新の周期保存の複製 (毎回上書き。--resume latest で再開)
  best_<level>.pt      カリキュラム段階(level)ごとのベスト (直近 best_window エピソードの指標が最大)
  final.pt / actor_final.pt   学習終了時
  ※ 書き込みは一時ファイル → os.replace なので、保存中に落ちても壊れたファイルが残らない
"""
from __future__ import annotations

import os
import re
from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Tuple


@dataclass
class CheckpointConfig:
    out_dir: str = "runs"
    # --- 周期 ---
    save_every_iters: int = 50        # N イテレーションごとに保存 (0 = 無効)
    save_every_steps: int = 0         # N 環境ステップごとに保存 (0 = 無効)。iters と併用可 (どちらかを満たせば保存)
    keep_last: int = 5                # 周期保存ファイルの保持数。超えたら古い順に削除 (0 = 全て保持)
    # --- 追加保存 ---
    save_latest: bool = True          # 周期保存のたびに latest.pt を上書き
    save_actor_only: bool = True      # actor のみの軽量ファイルも保存
    save_final: bool = True           # 学習終了時に final.pt を保存
    # --- ベスト保存 ---
    save_best: bool = True
    best_metric: str = "success"      # "success" (成功率) | "return" (平均エピソード報酬)
    best_window: int = 50             # ベスト判定に使う直近エピソード数
    best_min_episodes: int = 20       # この数に満たない間はベスト判定しない
    prefix: str = "ckpt"


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


class CheckpointManager:
    """save_fn(path, kind) を受け取る (kind: "full" | "actor")。 train 側はこれを呼ぶだけでよい。

        mgr = CheckpointManager(cfg, save_fn)
        mgr.record_episode(level, success, ret)   # エピソード終了ごと
        mgr.step(it, steps, level)                # 1 イテレーション終了ごと
        mgr.finish(it, steps)                     # 学習終了時
    """

    def __init__(self, cfg: CheckpointConfig, save_fn: Callable[[str, str], None]):
        self.cfg, self.save_fn = cfg, save_fn
        os.makedirs(cfg.out_dir, exist_ok=True)
        self._bucket = 0
        self._eps: deque = deque(maxlen=max(cfg.best_window, 1))
        self._best: dict = {}
        pat = re.compile(rf"^{re.escape(cfg.prefix)}_it(\d+)\.pt$")
        self.periodic: List[int] = sorted(int(m.group(1)) for f in os.listdir(cfg.out_dir)
                                          if (m := pat.match(f)))   # 再開時に既存ファイルもローテーション対象にする

    # ---- paths / io -----------------------------------------------------------
    def path(self, name: str) -> str:
        return os.path.join(self.cfg.out_dir, name)

    def _write(self, name: str, kind: str) -> str:
        final = self.path(name)
        tmp = final + ".tmp"
        self.save_fn(tmp, kind)
        os.replace(tmp, final)
        return final

    def save_named(self, name: str, kind: str = "full") -> str:
        """任意の名前で保存 (例: BC 事前学習直後の重み)。 周期保存のローテーション対象にはならない。"""
        return self._write(name, kind)

    # ---- progress ---------------------------------------------------------------
    def set_progress(self, steps: int):
        """resume 時に呼ぶ。step 周期のバケットを現在位置に合わせる (再開直後の二重保存を防ぐ)。"""
        if self.cfg.save_every_steps > 0:
            self._bucket = steps // self.cfg.save_every_steps

    def record_episode(self, level: str, success: bool, ret: float):
        self._eps.append((level, float(success), float(ret)))

    def _window_metric(self, level: str) -> Tuple[int, float]:
        xs = [(s, r) for (lv, s, r) in self._eps if lv == level]
        if not xs:
            return 0, float("-inf")
        idx = 0 if self.cfg.best_metric == "success" else 1
        return len(xs), sum(x[idx] for x in xs) / len(xs)

    # ---- main hooks ---------------------------------------------------------------
    def step(self, it: int, steps: int, level: str = "all") -> List[str]:
        c, saved = self.cfg, []
        due = c.save_every_iters > 0 and it % c.save_every_iters == 0
        if c.save_every_steps > 0:
            b = steps // c.save_every_steps
            if b > self._bucket:
                due, self._bucket = True, b
        if due:
            saved += self._save_periodic(it)
        if c.save_best:
            n, val = self._window_metric(level)
            key = _safe(level)
            if n >= c.best_min_episodes and val > self._best.get(key, float("-inf")):
                self._best[key] = val
                saved.append(self._write(f"best_{key}.pt", "full"))
                if c.save_actor_only:
                    saved.append(self._write(f"actor_best_{key}.pt", "actor"))
        return saved

    def _save_periodic(self, it: int) -> List[str]:
        c = self.cfg
        out = [self._write(f"{c.prefix}_it{it:06d}.pt", "full")]
        if c.save_actor_only:
            out.append(self._write(f"actor_it{it:06d}.pt", "actor"))
        if c.save_latest:
            out.append(self._write("latest.pt", "full"))
        if it not in self.periodic:
            self.periodic.append(it)
        if c.keep_last > 0:
            while len(self.periodic) > c.keep_last:
                old = self.periodic.pop(0)
                for name in (f"{c.prefix}_it{old:06d}.pt", f"actor_it{old:06d}.pt"):
                    try:
                        os.remove(self.path(name))
                    except FileNotFoundError:
                        pass
        return out

    def finish(self, it: int, steps: int) -> List[str]:
        c, out = self.cfg, []
        if c.save_final:
            out.append(self._write("final.pt", "full"))
            if c.save_actor_only:
                out.append(self._write("actor_final.pt", "actor"))
            if c.save_latest:
                out.append(self._write("latest.pt", "full"))
        return out

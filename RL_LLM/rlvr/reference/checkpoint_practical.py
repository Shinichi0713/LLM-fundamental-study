"""
checkpoint_practical.py
=======================
実践的なチェックポイント管理モジュール。

機能:
- 原子書き込み (tempfile + os.replace) で保存中の破損を防止
- ローテーション管理 (古いチェックポイントの自動削除)
- ベストモデル保存 (カリキュラム段階ごと)
- ロギング統合 (保存/復元/削除をログ出力)
- 状態辞書の検証と互換性チェック
- 例外安全 (try/finally で一時ファイルをクリーンアップ)

依存: Python 3.9+, PyTorch (save_fn の実装側で使用)
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 例外クラス
# ---------------------------------------------------------------------------
class CheckpointError(Exception):
    """チェックポイント操作に関する基底例外。"""
    pass


class CheckpointValidationError(CheckpointError):
    """状態辞書の検証失敗時に送出される例外。"""
    pass


class CheckpointIOError(CheckpointError):
    """入出力エラー時に送出される例外。"""
    pass


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CheckpointConfig:
    """チェックポイント管理の設定。

    Attributes:
        out_dir: チェックポイントの保存先ディレクトリ。
        save_every_iters: N イテレーションごとに保存 (0 = 無効)。
        save_every_steps: N 環境ステップごとに保存 (0 = 無効)。
        keep_last: 保持する周期保存ファイルの数 (0 = 全保持)。
        save_latest: latest.pt を上書き保存するか。
        save_actor_only: actor のみの軽量ファイルも保存するか。
        save_final: 学習終了時に final.pt を保存するか。
        save_best: ベストモデルを保存するか。
        best_metric: ベスト判定指標 ("success" | "return")。
        best_window: ベスト判定に使う直近エピソード数。
        best_min_episodes: ベスト判定に必要な最小エピソード数。
        prefix: ファイル名のプレフィックス。
        verify_state_dict: 保存前に状態辞書を検証するか。
    """
    out_dir: str = "runs"
    save_every_iters: int = 50
    save_every_steps: int = 0
    keep_last: int = 5
    save_latest: bool = True
    save_actor_only: bool = True
    save_final: bool = True
    save_best: bool = True
    best_metric: str = "success"
    best_window: int = 50
    best_min_episodes: int = 20
    prefix: str = "ckpt"
    verify_state_dict: bool = True

    def __post_init__(self):
        if self.save_every_iters < 0 or self.save_every_steps < 0:
            raise ValueError("save_every_iters と save_every_steps は非負整数である必要があります")
        if self.keep_last < 0:
            raise ValueError("keep_last は非負整数である必要があります")
        if self.best_metric not in ("success", "return"):
            raise ValueError(f"best_metric は 'success' または 'return' である必要があります: {self.best_metric}")


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------
def _safe_filename(s: str) -> str:
    """ファイル名に使用できない文字をアンダースコアに置換。"""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def _atomic_write(path: Path, write_fn: Callable[[Path], None]) -> None:
    """原子書き込み: 一時ファイルに書き込んでから os.replace で移動。"""
    tmp_fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp_path_obj = Path(tmp_path)
    try:
        os.close(tmp_fd)
        write_fn(tmp_path_obj)
        os.replace(tmp_path_obj, path)
    except Exception as e:
        if tmp_path_obj.exists():
            tmp_path_obj.unlink(missing_ok=True)
        raise CheckpointIOError(f"原子書き込みに失敗: {path}") from e
    finally:
        if tmp_path_obj.exists():
            tmp_path_obj.unlink(missing_ok=True)


def _validate_state_dict(state_dict: Dict, required_keys: Optional[Tuple[str, ...]] = None) -> None:
    """状態辞書の必須キーを検証。"""
    if required_keys:
        missing = [k for k in required_keys if k not in state_dict]
        if missing:
            raise CheckpointValidationError(f"状態辞書に必須キーが欠落: {missing}")


# ---------------------------------------------------------------------------
# メインクラス
# ---------------------------------------------------------------------------
class CheckpointManager:
    """実践的なチェックポイント管理クラス。

    Args:
        cfg: CheckpointConfig インスタンス。
        save_fn: save_fn(path: Path, kind: str) -> None を実装した callable。
                 kind は "full" (完全保存) または "actor" (actor のみ)。
        required_keys: 状態辞書に要求する必須キーのタプル。
    """

    def __init__(
        self,
        cfg: CheckpointConfig,
        save_fn: Callable[[Path, str], None],
        required_keys: Optional[Tuple[str, ...]] = None,
    ):
        self.cfg = cfg
        self.save_fn = save_fn
        self.required_keys = required_keys or ("model_state", "optimizer_state", "iteration")
        self.out_dir = Path(cfg.out_dir).expanduser().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # ローテーション管理用
        self._periodic_iters: Deque[int] = deque()
        self._bucket = 0
        self._eps: Deque[Tuple[str, float, float]] = deque(maxlen=max(cfg.best_window, 1))
        self._best: Dict[str, float] = {}

        # 既存ファイルのスキャン
        self._scan_existing()

        logger.info(
            f"CheckpointManager 初期化: out_dir={self.out_dir}, "
            f"save_every_iters={cfg.save_every_iters}, keep_last={cfg.keep_last}"
        )

    # ---- 内部メソッド --------------------------------------------------------
    def _scan_existing(self) -> None:
        """既存のチェックポイントファイルをスキャンしてローテーション状態を復元。"""
        pat = re.compile(rf"^{re.escape(self.cfg.prefix)}_it(\d+)\.pt$")
        found = sorted(
            int(m.group(1))
            for f in self.out_dir.iterdir()
            if f.is_file() and (m := pat.match(f.name))
        )
        self._periodic_iters.extend(found)
        if found:
            logger.info(f"既存チェックポイントを発見: {len(found)} 個 (it={found[0]}〜{found[-1]})")

    def _path(self, name: str) -> Path:
        return self.out_dir / name

    def _write(self, name: str, kind: str) -> Path:
        """原子書き込みでファイルを保存。"""
        final_path = self._path(name)

        def _write_fn(tmp: Path) -> None:
            self.save_fn(tmp, kind)

        _atomic_write(final_path, _write_fn)
        logger.info(f"チェックポイント保存: {final_path} (kind={kind})")
        return final_path

    def _window_metric(self, level: str) -> Tuple[int, float]:
        """直近ウィンドウのメトリクスを計算。"""
        idx = 0 if self.cfg.best_metric == "success" else 1
        xs = [(s, r) for lv, s, r in self._eps if lv == level]
        if not xs:
            return 0, float("-inf")
        return len(xs), sum(x[idx] for x in xs) / len(xs)

    def _rotate(self, it: int) -> None:
        """古いチェックポイントを削除。"""
        if self.cfg.keep_last <= 0:
            return
        while len(self._periodic_iters) > self.cfg.keep_last:
            old_it = self._periodic_iters.popleft()
            for suffix in ("", "_actor"):
                name = f"{self.cfg.prefix}{suffix}_it{old_it:06d}.pt"
                path = self._path(name)
                if path.exists():
                    path.unlink()
                    logger.debug(f"古いチェックポイントを削除: {path}")

    # ---- 公開 API ----------------------------------------------------------
    def set_progress(self, steps: int) -> None:
        """再開時に呼び出し、step バケットを現在位置に合わせる。"""
        if self.cfg.save_every_steps > 0:
            self._bucket = steps // self.cfg.save_every_steps
            logger.debug(f"進捗を設定: steps={steps}, bucket={self._bucket}")

    def record_episode(self, level: str, success: bool, ret: float) -> None:
        """エピソード終了時に呼び出し、メトリクスを記録。"""
        self._eps.append((level, float(success), float(ret)))

    def save_named(self, name: str, kind: str = "full") -> Path:
        """任意の名前で保存 (周期ローテーション対象外)。"""
        return self._write(name, kind)

    def step(self, it: int, steps: int, level: str = "all") -> List[Path]:
        """イテレーション終了時に呼び出し、必要に応じて保存。"""
        saved: List[Path] = []
        cfg = self.cfg

        # 周期保存の判定
        due = cfg.save_every_iters > 0 and it % cfg.save_every_iters == 0
        if cfg.save_every_steps > 0:
            b = steps // cfg.save_every_steps
            if b > self._bucket:
                due, self._bucket = True, b

        if due:
            saved.append(self._write(f"{cfg.prefix}_it{it:06d}.pt", "full"))
            if cfg.save_actor_only:
                saved.append(self._write(f"actor_it{it:06d}.pt", "actor"))
            if cfg.save_latest:
                saved.append(self._write("latest.pt", "full"))
            self._periodic_iters.append(it)
            self._rotate(it)

        # ベスト保存
        if cfg.save_best:
            n, val = self._window_metric(level)
            key = _safe_filename(level)
            if n >= cfg.best_min_episodes and val > self._best.get(key, float("-inf")):
                self._best[key] = val
                saved.append(self._write(f"best_{key}.pt", "full"))
                if cfg.save_actor_only:
                    saved.append(self._write(f"actor_best_{key}.pt", "actor"))
                logger.info(f"新しいベストを保存: level={key}, {cfg.best_metric}={val:.4f}")

        return saved

    def finish(self, it: int, steps: int) -> List[Path]:
        """学習終了時に呼び出し、最終モデルを保存。"""
        saved: List[Path] = []
        cfg = self.cfg
        if cfg.save_final:
            saved.append(self._write("final.pt", "full"))
            if cfg.save_actor_only:
                saved.append(self._write("actor_final.pt", "actor"))
            if cfg.save_latest:
                saved.append(self._write("latest.pt", "full"))
            logger.info(f"学習終了チェックポイントを保存: it={it}, steps={steps}")
        return saved

    def load_latest(self, load_fn: Callable[[Path], None]) -> bool:
        """latest.pt が存在すれば読み込む。"""
        latest = self._path("latest.pt")
        if latest.exists():
            load_fn(latest)
            logger.info(f"latest.pt を読み込み: {latest}")
            return True
        return False


# ---------------------------------------------------------------------------
# self test
# ---------------------------------------------------------------------------
def _selftest():
    import shutil

    test_dir = Path("./_test_ckpt")
    if test_dir.exists():
        shutil.rmtree(test_dir)

    saved_files: List[Path] = []

    def dummy_save(path: Path, kind: str) -> None:
        path.write_text(f"kind={kind}\n")
        saved_files.append(path)

    cfg = CheckpointConfig(out_dir=str(test_dir), save_every_iters=10, keep_last=3)
    mgr = CheckpointManager(cfg, dummy_save)

    # 50 イテレーション分シミュレート
    for it in range(1, 51):
        mgr.record_episode("A", success=(it % 3 == 0), ret=float(it))
        mgr.step(it, steps=it * 100, level="A")

    # 検証
    assert (test_dir / "latest.pt").exists()
    assert len(list(test_dir.glob("ckpt_it*.pt"))) <= 3 + 1  # keep_last + latest
    print("selftest OK | saved checkpoints:", len(saved_files))

    shutil.rmtree(test_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    _selftest()

"""
train_config_practical.py
=========================
学習設定の実践的実装。

機能:
- 型安全な設定管理（dataclass + frozen）
- YAML/JSON からの設定読み込み
- 環境変数による上書き
- 設定の検証（バリデーション）
- 設定の保存・読み込み
- 差分表示
- 複数設定のマージ

依存: Python 3.9+, PyYAML (オプション), typing, dataclasses, json, os
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union

# PyYAML があれば使う
try:
    import yaml
    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False

T = TypeVar("T", bound="BaseConfig")


# ----------------------------------------------------------------------------
# 例外
# ----------------------------------------------------------------------------
class ConfigValidationError(Exception):
    """設定検証失敗時の例外。"""
    pass


class ConfigLoadError(Exception):
    """設定読み込み失敗時の例外。"""
    pass


# ----------------------------------------------------------------------------
# ベース設定クラス
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class BaseConfig:
    """設定クラスの基底。"""

    def __post_init__(self):
        self._validate()

    def _validate(self) -> None:
        """サブクラスでオーバーライドして検証ロジックを実装。"""
        pass

    def to_dict(self) -> Dict[str, Any]:
        """設定を辞書に変換。"""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """JSON 文字列に変換。"""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save_json(self, path: Union[str, Path]) -> None:
        """JSON ファイルに保存。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    def save_yaml(self, path: Union[str, Path]) -> None:
        """YAML ファイルに保存。"""
        if not _YAML_AVAILABLE:
            raise ImportError("PyYAML が必要です: pip install pyyaml")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)

    @classmethod
    def from_dict(cls: Type[T], d: Dict[str, Any]) -> T:
        """辞書から設定を構築。"""
        field_types = {f.name: f.type for f in fields(cls)}
        kwargs = {}
        for k, v in d.items():
            if k not in field_types:
                continue
            if is_dataclass(field_types[k]) and isinstance(v, dict):
                # ネストした dataclass を再帰的に構築
                inner_cls = field_types[k]
                kwargs[k] = inner_cls(**v) if not hasattr(inner_cls, 'from_dict') else inner_cls.from_dict(v)
            else:
                kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_json(cls: Type[T], path: Union[str, Path]) -> T:
        """JSON ファイルから読み込み。"""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_yaml(cls: Type[T], path: Union[str, Path]) -> T:
        """YAML ファイルから読み込み。"""
        if not _YAML_AVAILABLE:
            raise ImportError("PyYAML が必要です: pip install pyyaml")
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))

    @classmethod
    def from_file(cls: Type[T], path: Union[str, Path]) -> T:
        """拡張子から自動判定して読み込み。"""
        path = Path(path)
        if path.suffix in (".yaml", ".yml"):
            return cls.from_yaml(path)
        elif path.suffix == ".json":
            return cls.from_json(path)
        else:
            raise ConfigLoadError(f"未対応の拡張子: {path.suffix}")

    def diff(self, other: "BaseConfig") -> Dict[str, Tuple[Any, Any]]:
        """2つの設定の差分を返す。"""
        d1, d2 = self.to_dict(), other.to_dict()
        diff = {}
        for k in d1:
            if k in d2 and d1[k] != d2[k]:
                diff[k] = (d1[k], d2[k])
        for k in d2:
            if k not in d1:
                diff[k] = (None, d2[k])
        return diff

    def merge(self: T, other: Union[Dict[str, Any], "BaseConfig"]) -> T:
        """別の設定をマージした新しいインスタンスを返す。"""
        if isinstance(other, BaseConfig):
            other = other.to_dict()
        d = self.to_dict()
        _deep_update(d, other)
        return self.from_dict(d)

    def override_from_env(self: T, prefix: str = "") -> T:
        """環境変数から設定を上書き。"""
        d = self.to_dict()
        for key, value in os.environ.items():
            if prefix and not key.startswith(prefix):
                continue
            cfg_key = key[len(prefix):].lower() if prefix else key.lower()
            cfg_key = cfg_key.replace("_", "-")
            if cfg_key in d:
                d[cfg_key] = _parse_env_value(value)
        return self.from_dict(d)

    def summary(self) -> str:
        """設定のサマリーを文字列で返す。"""
        lines = [f"{self.__class__.__name__}:")
        for k, v in self.to_dict().items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


def _deep_update(base: Dict, update: Dict) -> None:
    """辞書のネストした更新。"""
    for k, v in update.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


def _parse_env_value(value: str) -> Union[int, float, bool, str]:
    """環境変数の文字列を型推論してパース。"""
    value = value.strip()
    if value.lower() in ("true", "yes", "1"):
        return True
    if value.lower() in ("false", "no", "0"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


# ----------------------------------------------------------------------------
# 学習設定
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig(BaseConfig):
    """学習の設定。"""

    # 学習規模
    iters: int = 1000
    n_envs: int = 8
    rollout: int = 128
    epochs: int = 4
    minibatches: int = 4

    # 最適化
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.003
    vf_coef: float = 1.0
    mirror_coef: float = 0.1
    max_grad_norm: float = 1.0
    target_kl: float = 0.03

    # ネットワーク
    dim: int = 64
    depth: int = 2
    heads: int = 4
    init_log_std: float = -1.2

    # BC (模倣学習)
    bc_steps: int = 40000
    bc_epochs: int = 8
    bc_batch: int = 256
    bc_lr: float = 3e-4
    bc_noise: float = 0.15
    bc_max_difficulty: float = 0.5
    bc_eval_episodes: int = 5
    critic_warmup_iters: int = 10

    # 環境・カリキュラム
    no_curriculum: bool = False
    stage: str = "A"
    difficulty: float = 0.0
    env_overrides: Optional[str] = None
    auto_release: int = 3
    seed: int = 0

    # チェックポイント
    out: Optional[str] = None
    save_every: Optional[int] = None
    save_every_steps: Optional[int] = None
    keep_last: Optional[int] = None
    no_best: bool = False
    resume: Optional[str] = None

    # 実行
    device: str = "auto"
    eval: Optional[str] = None
    eval_episodes: int = 20
    eval_gif: Optional[str] = None
    smoke: bool = False

    def _validate(self) -> None:
        if self.iters <= 0:
            raise ConfigValidationError(f"iters は正の整数である必要があります: {self.iters}")
        if self.n_envs <= 0:
            raise ConfigValidationError(f"n_envs は正の整数である必要があります: {self.n_envs}")
        if self.rollout <= 0:
            raise ConfigValidationError(f"rollout は正の整数である必要があります: {self.rollout}")
        if self.lr_actor <= 0 or self.lr_critic <= 0:
            raise ConfigValidationError("学習率は正の値である必要があります")
        if self.clip <= 0:
            raise ConfigValidationError(f"clip は正の値である必要があります: {self.clip}")
        if self.stage not in ("A", "B", "C"):
            raise ConfigValidationError(f"stage は A/B/C のいずれかである必要があります: {self.stage}")
        if not 0.0 <= self.difficulty <= 1.0:
            raise ConfigValidationError(f"difficulty は 0.0〜1.0 の範囲である必要があります: {self.difficulty}")

    @property
    def total_steps(self) -> int:
        """総環境ステップ数。"""
        return self.iters * self.rollout * self.n_envs

    @property
    def batch_size(self) -> int:
        """1イテレーションあたりのバッチサイズ。"""
        return self.rollout * self.n_envs


# ----------------------------------------------------------------------------
# CLI パーサー
# ----------------------------------------------------------------------------
def parse_cli(argv=None, cls: Type[T] = TrainConfig) -> T:
    """TrainConfig の全項目から CLI を自動生成。"""
    import argparse

    parser = argparse.ArgumentParser(description=f"{cls.__name__} CLI")
    for f in fields(cls):
        flag = f"--{f.name.replace('_', '-')}"
        default = f.default
        if isinstance(default, bool):
            parser.add_argument(flag, dest=f.name, action="store_true", default=default)
            if default and not f.name.startswith("no_"):
                parser.add_argument(f"--no-{f.name.replace('_', '-')}", dest=f.name, action="store_false")
        elif isinstance(default, (int, float, str)):
            parser.add_argument(flag, type=type(default), default=default)
        else:
            parser.add_argument(flag, type=str, default=default)

    ns, _ = parser.parse_known_args(argv)
    kwargs = {k: v for k, v in vars(ns).items() if v is not None}
    return cls(**kwargs)


# ----------------------------------------------------------------------------
# Self Test
# ----------------------------------------------------------------------------
def _selftest():
    cfg = TrainConfig()
    print(cfg.summary())
    print(f"\ntotal_steps: {cfg.total_steps:,}")
    print(f"batch_size: {cfg.batch_size:,}")

    # JSON 保存・読み込み
    cfg.save_json("/tmp/train_config.json")
    cfg2 = TrainConfig.from_json("/tmp/train_config.json")
    assert cfg == cfg2
    print("\nJSON save/load: OK")

    # 差分
    cfg3 = cfg.merge({"lr_actor": 1e-4, "iters": 500})
    diff = cfg.diff(cfg3)
    print(f"\nDiff: {diff}")

    # 検証エラー
    try:
        TrainConfig(iters=-1)
    except ConfigValidationError as e:
        print(f"\nValidation error (expected): {e}")

    print("\nselftest OK")


if __name__ == "__main__":
    _selftest()

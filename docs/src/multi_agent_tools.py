"""
tools.py
マルチAIエージェントフレームワーク - ツール定義とレジストリ

エージェントが使用するツールの定義、登録、実行を管理
"""

import json
import math
import time
import random
from typing import Dict, List, Any, Callable, Optional, get_type_hints
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


@dataclass
class ToolSchema:
    """ツールのスキーマ定義"""
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    required: List[str] = field(default_factory=list)
    returns: Dict[str, Any] = field(default_factory=dict)
    examples: List[Dict[str, Any]] = field(default_factory=list)


class BaseTool(ABC):
    """ツールの基底クラス"""

    def __init__(self, name: str, description: str):
        self.schema = ToolSchema(name=name, description=description)
        self.call_count = 0
        self.total_time = 0.0

    @abstractmethod
    def execute(self, **kwargs) -> Any:
        pass

    def __call__(self, **kwargs) -> Any:
        start = time.time()
        result = self.execute(**kwargs)
        self.call_count += 1
        self.total_time += time.time() - start
        return result

    def get_stats(self) -> Dict[str, Any]:
        return {
            "name": self.schema.name,
            "call_count": self.call_count,
            "total_time": round(self.total_time, 4),
            "avg_time": round(self.total_time / max(self.call_count, 1), 4)
        }


class CalculatorTool(BaseTool):
    """計算ツール"""

    def __init__(self):
        super().__init__("calculator", "Perform mathematical calculations")
        self.schema.parameters = {
            "expression": {"type": "string", "description": "Mathematical expression to evaluate"}
        }
        self.schema.required = ["expression"]
        self.schema.returns = {"type": "number"}

    def execute(self, expression: str) -> Any:
        allowed = {
            "math": math, "abs": abs, "round": round,
            "max": max, "min": min, "sum": sum,
            "pow": pow, "sqrt": math.sqrt,
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "log": math.log, "log10": math.log10, "exp": math.exp,
            "pi": math.pi, "e": math.e,
            "ceil": math.ceil, "floor": math.floor,
        }
        try:
            result = eval(expression, {"__builtins__": {}}, allowed)
            return {"result": result, "expression": expression}
        except Exception as e:
            return {"error": str(e), "expression": expression}


class SearchTool(BaseTool):
    """検索ツール（モック実装）"""

    def __init__(self, knowledge_base: Optional[Dict[str, Any]] = None):
        super().__init__("search", "Search for information in the knowledge base")
        self.knowledge_base = knowledge_base or {}
        self.schema.parameters = {
            "query": {"type": "string", "description": "Search query"},
            "top_k": {"type": "integer", "description": "Number of results", "default": 3}
        }
        self.schema.required = ["query"]
        self.schema.returns = {"type": "array"}

    def execute(self, query: str, top_k: int = 3) -> Any:
        results = []
        q_lower = query.lower()
        for key, value in self.knowledge_base.items():
            if q_lower in key.lower() or q_lower in str(value).lower():
                results.append({"key": key, "value": value})
        return {"results": results[:top_k], "query": query, "total_found": len(results)}


class FileTool(BaseTool):
    """ファイル操作ツール"""

    def __init__(self, base_path: str = "."):
        super().__init__("file", "Read and write files")
        self.base_path = base_path
        self.schema.parameters = {
            "operation": {"type": "string", "enum": ["read", "write", "list"], "description": "File operation"},
            "path": {"type": "string", "description": "File path"},
            "content": {"type": "string", "description": "Content to write (for write operation)"}
        }
        self.schema.required = ["operation", "path"]
        self.schema.returns = {"type": "object"}

    def execute(self, operation: str, path: str, content: Optional[str] = None) -> Any:
        import os
        full_path = os.path.join(self.base_path, path)
        try:
            if operation == "read":
                with open(full_path, "r", encoding="utf-8") as f:
                    return {"content": f.read(), "path": path}
            elif operation == "write":
                os.makedirs(os.path.dirname(full_path) or ".", exist_ok=True)
                with open(full_path, "w", encoding="utf-8") as f:
                    f.write(content or "")
                return {"status": "written", "path": path, "bytes": len(content or "")}
            elif operation == "list":
                files = os.listdir(full_path) if os.path.isdir(full_path) else []
                return {"files": files, "path": path}
            else:
                return {"error": f"Unknown operation: {operation}"}
        except Exception as e:
            return {"error": str(e), "path": path}


class HttpTool(BaseTool):
    """HTTPリクエストツール"""

    def __init__(self):
        super().__init__("http", "Make HTTP requests")
        self.schema.parameters = {
            "url": {"type": "string", "description": "URL to request"},
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"], "default": "GET"},
            "headers": {"type": "object", "description": "HTTP headers", "default": {}},
            "body": {"type": "string", "description": "Request body", "default": None}
        }
        self.schema.required = ["url"]
        self.schema.returns = {"type": "object"}

    def execute(self, url: str, method: str = "GET", headers: Optional[Dict] = None,
                body: Optional[str] = None) -> Any:
        try:
            import urllib.request
            import urllib.error
            req = urllib.request.Request(url, method=method)
            if headers:
                for k, v in headers.items():
                    req.add_header(k, v)
            if body and method in ("POST", "PUT"):
                req.data = body.encode("utf-8")
            with urllib.request.urlopen(req, timeout=10) as resp:
                return {
                    "status": resp.status,
                    "headers": dict(resp.headers),
                    "body": resp.read().decode("utf-8", errors="replace")[:5000]
                }
        except Exception as e:
            return {"error": str(e), "url": url, "method": method}


class MemoryTool(BaseTool):
    """エージェント間で共有するメモリツール"""

    def __init__(self):
        super().__init__("memory", "Store and retrieve shared memory")
        self.storage: Dict[str, Any] = {}
        self.schema.parameters = {
            "operation": {"type": "string", "enum": ["set", "get", "delete", "list"], "description": "Memory operation"},
            "key": {"type": "string", "description": "Memory key"},
            "value": {"type": "any", "description": "Value to store (for set operation)"}
        }
        self.schema.required = ["operation"]
        self.schema.returns = {"type": "object"}

    def execute(self, operation: str, key: Optional[str] = None,
                value: Any = None) -> Any:
        if operation == "set":
            if key is None:
                return {"error": "key is required for set"}
            self.storage[key] = value
            return {"status": "stored", "key": key}
        elif operation == "get":
            if key is None:
                return {"error": "key is required for get"}
            return {"value": self.storage.get(key), "key": key, "found": key in self.storage}
        elif operation == "delete":
            if key and key in self.storage:
                del self.storage[key]
                return {"status": "deleted", "key": key}
            return {"status": "not_found", "key": key}
        elif operation == "list":
            return {"keys": list(self.storage.keys())}
        return {"error": f"Unknown operation: {operation}"}


class TimerTool(BaseTool):
    """タイマー・スケジューリングツール"""

    def __init__(self):
        super().__init__("timer", "Get current time and measure durations")
        self.schema.parameters = {
            "operation": {"type": "string", "enum": ["now", "elapsed", "sleep"], "description": "Timer operation"},
            "seconds": {"type": "number", "description": "Seconds to sleep", "default": 0}
        }
        self.schema.required = ["operation"]
        self.schema.returns = {"type": "object"}
        self._marks: Dict[str, float] = {}

    def execute(self, operation: str, seconds: float = 0.0, mark_name: str = "default") -> Any:
        if operation == "now":
            return {"timestamp": time.time(), "iso": time.strftime("%Y-%m-%d %H:%M:%S")}
        elif operation == "elapsed":
            if mark_name in self._marks:
                elapsed = time.time() - self._marks[mark_name]
                return {"elapsed": round(elapsed, 4), "mark": mark_name}
            self._marks[mark_name] = time.time()
            return {"status": "mark_set", "mark": mark_name}
        elif operation == "sleep":
            time.sleep(seconds)
            return {"slept": seconds}
        return {"error": f"Unknown operation: {operation}"}


class DataAnalysisTool(BaseTool):
    """データ分析ツール"""

    def __init__(self):
        super().__init__("data_analysis", "Analyze numerical data")
        self.schema.parameters = {
            "data": {"type": "array", "description": "List of numbers"},
            "operation": {"type": "string", "enum": ["mean", "std", "min", "max", "sum", "summary"], "description": "Analysis operation"}
        }
        self.schema.required = ["data", "operation"]
        self.schema.returns = {"type": "object"}

    def execute(self, data: List[float], operation: str) -> Any:
        if not data:
            return {"error": "Empty data"}
        n = len(data)
        mean = sum(data) / n
        if operation == "mean":
            return {"mean": mean, "count": n}
        elif operation == "std":
            variance = sum((x - mean) ** 2 for x in data) / n
            return {"std": math.sqrt(variance), "mean": mean, "count": n}
        elif operation == "min":
            return {"min": min(data), "count": n}
        elif operation == "max":
            return {"max": max(data), "count": n}
        elif operation == "sum":
            return {"sum": sum(data), "count": n}
        elif operation == "summary":
            variance = sum((x - mean) ** 2 for x in data) / n
            return {
                "mean": mean, "std": math.sqrt(variance),
                "min": min(data), "max": max(data),
                "sum": sum(data), "count": n
            }
        return {"error": f"Unknown operation: {operation}"}


class ToolRegistry:
    """ツールレジストリ - ツールの登録・検索・実行を管理"""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> str:
        self._tools[tool.schema.name] = tool
        return tool.schema.name

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def get_schemas(self) -> List[Dict[str, Any]]:
        return [{
            "name": t.schema.name,
            "description": t.schema.description,
            "parameters": t.schema.parameters,
            "required": t.schema.required,
            "returns": t.schema.returns
        } for t in self._tools.values()]

    def execute(self, name: str, **kwargs) -> Any:
        tool = self.get(name)
        if not tool:
            return {"error": f"Tool \"{name}\" not found"}
        return tool(**kwargs)

    def get_stats(self) -> List[Dict[str, Any]]:
        return [t.get_stats() for t in self._tools.values() if t.call_count > 0]

    def create_default_registry(self) -> "ToolRegistry":
        """デフォルトのツールセットを登録"""
        self.register(CalculatorTool())
        self.register(SearchTool())
        self.register(FileTool())
        self.register(HttpTool())
        self.register(MemoryTool())
        self.register(TimerTool())
        self.register(DataAnalysisTool())
        return self

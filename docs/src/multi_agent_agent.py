"""
agent.py
マルチAIエージェントフレームワーク - エージェント基底クラスと実装

包括的なエージェントシステム:
- BaseAgent: すべてのエージェントの基底クラス
- LLMAgent: LLMを使った推論エージェント
- ToolAgent: ツール使用能力を持つエージェント
- ReactiveAgent: 環境変化に反応するエージェント
"""

import uuid
import time
import json
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import threading


class AgentStatus(Enum):
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    WAITING = "waiting"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class AgentConfig:
    """エージェント設定"""
    name: str
    role: str = "generalist"
    description: str = ""
    max_iterations: int = 10
    timeout: float = 60.0
    verbose: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Thought:
    """エージェントの思考ステップ"""
    step: int
    content: str
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    """エージェントのアクション"""
    action_type: str
    payload: Dict[str, Any]
    timestamp: float
    source_agent: str


class BaseAgent(ABC):
    """
    すべてのエージェントの基底クラス

    機能:
    - 一意なIDと名前の管理
    - 状態（Status）管理
    - 思考履歴の記録
    - メッセージ受信・送信
    - ライフサイクル管理（start/run/stop）
    """

    def __init__(self, config: AgentConfig):
        self.agent_id = str(uuid.uuid4())[:8]
        self.config = config
        self.status = AgentStatus.IDLE
        self.thought_history: List[Thought] = []
        self.action_history: List[Action] = []
        self.message_inbox: List[Dict[str, Any]] = []
        self.lock = threading.RLock()
        self._stop_event = threading.Event()
        self._iteration_count = 0

    @property
    def name(self) -> str:
        return self.config.name

    def log(self, message: str):
        """ログ出力"""
        if self.config.verbose:
            print(f"[{self.name}:{self.status.value}] {message}")

    def think(self, content: str, metadata: Optional[Dict] = None) -> Thought:
        """思考を記録"""
        thought = Thought(
            step=len(self.thought_history),
            content=content,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        self.thought_history.append(thought)
        self.log(f"THINK: {content[:100]}...")
        return thought

    def act(self, action_type: str, payload: Dict[str, Any]) -> Action:
        """アクションを実行・記録"""
        action = Action(
            action_type=action_type,
            payload=payload,
            timestamp=time.time(),
            source_agent=self.name
        )
        self.action_history.append(action)
        self.log(f"ACT: {action_type} -> {json.dumps(payload, default=str)[:100]}")
        return action

    def receive_message(self, message: Dict[str, Any]):
        """他エージェントからのメッセージを受信"""
        with self.lock:
            self.message_inbox.append(message)
        self.log(f"RECV from {message.get('from', 'unknown')}: {message.get('content', '')[:50]}...")

    def get_messages(self, clear: bool = True) -> List[Dict[str, Any]]:
        """受信メッセージを取得"""
        with self.lock:
            messages = self.message_inbox.copy()
            if clear:
                self.message_inbox.clear()
            return messages

    def send_message(self, to: Union[str, List[str]], content: Any, 
                     message_type: str = "chat") -> Action:
        """他エージェントへメッセージ送信"""
        payload = {
            "from": self.name,
            "to": to if isinstance(to, list) else [to],
            "content": content,
            "type": message_type,
            "timestamp": time.time()
        }
        return self.act("send_message", payload)

    @abstractmethod
    def step(self, observation: Optional[Dict[str, Any]] = None) -> Action:
        """1ステップの思考・行動を実行（サブクラスで実装）"""
        pass

    def run(self, max_steps: Optional[int] = None, 
            observation: Optional[Dict[str, Any]] = None) -> List[Action]:
        """エージェントを実行"""
        max_steps = max_steps or self.config.max_iterations
        actions = []
        self.status = AgentStatus.THINKING
        self._stop_event.clear()

        for i in range(max_steps):
            if self._stop_event.is_set():
                break
            self._iteration_count = i
            try:
                action = self.step(observation)
                actions.append(action)
                if action.action_type == "terminate":
                    break
            except Exception as e:
                self.status = AgentStatus.ERROR
                self.log(f"ERROR: {e}")
                raise

        self.status = AgentStatus.STOPPED
        return actions

    def stop(self):
        """エージェントを停止"""
        self._stop_event.set()
        self.status = AgentStatus.STOPPED

    def reset(self):
        """エージェント状態をリセット"""
        self.thought_history.clear()
        self.action_history.clear()
        self.message_inbox.clear()
        self.status = AgentStatus.IDLE
        self._iteration_count = 0
        self._stop_event.clear()

    def get_state(self) -> Dict[str, Any]:
        """現在の状態を取得"""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "status": self.status.value,
            "role": self.config.role,
            "thought_count": len(self.thought_history),
            "action_count": len(self.action_history),
            "pending_messages": len(self.message_inbox),
            "iteration": self._iteration_count,
        }


class MockLLM:
    """モックLLM（実際の実装ではOpenAI, Anthropic, ローカルモデル等に置き換え）"""
    def __init__(self, responses: Optional[List[str]] = None):
        self.responses = responses or []
        self.call_count = 0
        self.history: List[Dict] = []

    def generate(self, prompt: str, **kwargs) -> str:
        """テキスト生成"""
        self.call_count += 1
        self.history.append({"prompt": prompt, "kwargs": kwargs})
        if self.call_count <= len(self.responses):
            return self.responses[self.call_count - 1]
        return f"[MockLLM Response #{self.call_count}]: Processed: {prompt[:50]}..."

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """チャット形式"""
        self.call_count += 1
        self.history.append({"messages": messages, "kwargs": kwargs})
        if self.call_count <= len(self.responses):
            return self.responses[self.call_count - 1]
        return f"[MockLLM Chat #{self.call_count}]: Acknowledged."


class LLMAgent(BaseAgent):
    """
    LLMを使った推論エージェント

    ReActパターン（Reasoning + Acting）をサポート
    """

    def __init__(self, config: AgentConfig, llm: Optional[MockLLM] = None):
        super().__init__(config)
        self.llm = llm or MockLLM()
        self.system_prompt = self._build_system_prompt()
        self.chat_history: List[Dict[str, str]] = []

    def _build_system_prompt(self) -> str:
        return f"""You are {self.name}, a {self.config.role} agent.
{self.config.description}

Respond in the following format:
THOUGHT: <your reasoning>
ACTION: <action_type> | <JSON payload>
"""

    def step(self, observation: Optional[Dict[str, Any]] = None) -> Action:
        """ReActパターンで1ステップ実行"""
        self.status = AgentStatus.THINKING

        # 観測・メッセージをプロンプトに構築
        context = self._build_context(observation)

        # LLMで推論
        response = self.llm.generate(context)

        # 応答をパース
        thought_text, action = self._parse_response(response)
        self.think(thought_text)

        self.status = AgentStatus.ACTING
        self.act(action.action_type, action.payload)
        return action

    def _build_context(self, observation: Optional[Dict] = None) -> str:
        lines = [self.system_prompt]

        # 思考履歴を追加
        if self.thought_history:
            lines.append("\n=== Previous Thoughts ===")
            for t in self.thought_history[-5:]:
                lines.append(f"Step {t.step}: {t.content}")

        # 受信メッセージを追加
        messages = self.get_messages(clear=False)
        if messages:
            lines.append("\n=== Messages ===")
            for m in messages:
                lines.append(f"From {m.get('from', '?')}: {m.get('content', '')}")

        # 観測を追加
        if observation:
            lines.append(f"\n=== Observation ===\n{json.dumps(observation, default=str)}")

        lines.append("\n=== Your Turn ===")
        return "\n".join(lines)

    def _parse_response(self, response: str) -> tuple:
        """LLM応答を思考とアクションにパース"""
        thought = ""
        action_type = "noop"
        payload = {}

        if "THOUGHT:" in response:
            parts = response.split("ACTION:")
            thought = parts[0].replace("THOUGHT:", "").strip()
            if len(parts) > 1:
                action_part = parts[1].strip()
                if "|" in action_part:
                    action_type, payload_str = action_part.split("|", 1)
                    action_type = action_type.strip()
                    try:
                        payload = json.loads(payload_str.strip())
                    except:
                        payload = {"raw": payload_str}
                else:
                    action_type = action_part
        else:
            thought = response

        return thought, Action(
            action_type=action_type,
            payload=payload,
            timestamp=time.time(),
            source_agent=self.name
        )

    def chat_step(self, user_message: str) -> str:
        """チャット形式で1ステップ実行"""
        self.chat_history.append({"role": "user", "content": user_message})
        response = self.llm.chat(self.chat_history)
        self.chat_history.append({"role": "assistant", "content": response})
        self.think(f"Chat response: {response[:80]}")
        return response


class ToolAgent(LLMAgent):
    """
    ツール使用能力を持つエージェント

    登録されたツールをLLMの推論に基づいて呼び出す
    """

    def __init__(self, config: AgentConfig, llm: Optional[MockLLM] = None):
        super().__init__(config, llm)
        self.tools: Dict[str, Callable] = {}
        self.tool_schemas: Dict[str, Dict] = {}

    def register_tool(self, name: str, func: Callable, schema: Dict[str, Any]):
        """ツールを登録"""
        self.tools[name] = func
        self.tool_schemas[name] = schema
        self.log(f"Registered tool: {name}")

    def step(self, observation: Optional[Dict[str, Any]] = None) -> Action:
        """ツール使用を含む1ステップ実行"""
        self.status = AgentStatus.THINKING

        context = self._build_context_with_tools(observation)
        response = self.llm.generate(context)
        thought_text, action = self._parse_response(response)
        self.think(thought_text)

        # ツール呼び出しの場合は実行
        if action.action_type in self.tools:
            self.status = AgentStatus.ACTING
            result = self._execute_tool(action.action_type, action.payload)
            action.payload["_result"] = result
            self.think(f"Tool {action.action_type} result: {str(result)[:100]}")

        self.act(action.action_type, action.payload)
        return action

    def _build_context_with_tools(self, observation: Optional[Dict] = None) -> str:
        base = self._build_context(observation)
        if self.tool_schemas:
            tool_desc = "\n=== Available Tools ===\n"
            for name, schema in self.tool_schemas.items():
                tool_desc += f"- {name}: {schema.get('description', 'No description')}\n"
            base += tool_desc + "\nTo use a tool: ACTION: tool_name | {\"param\": \"value\"}"
        return base

    def _execute_tool(self, tool_name: str, params: Dict[str, Any]) -> Any:
        """ツールを実行"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool \"{tool_name}\" not found")
        try:
            return self.tools[tool_name](**params)
        except Exception as e:
            return {"error": str(e)}


class ReactiveAgent(BaseAgent):
    """
    条件-アクションルールベースの反応型エージェント

    高速で決定的な応答が必要な場面に適する
    """

    def __init__(self, config: AgentConfig):
        super().__init__(config)
        self.rules: List[tuple] = []  # (condition_func, action_func)

    def add_rule(self, condition: Callable[[Dict], bool], 
                 action: Callable[[Dict], Action]):
        """条件-アクションルールを追加"""
        self.rules.append((condition, action))

    def step(self, observation: Optional[Dict[str, Any]] = None) -> Action:
        """ルールに基づいてアクションを決定"""
        self.status = AgentStatus.THINKING
        obs = observation or {}

        for condition, action_func in self.rules:
            if condition(obs):
                self.status = AgentStatus.ACTING
                action = action_func(obs)
                action.source_agent = self.name
                action.timestamp = time.time()
                self.think(f"Rule matched: {action.action_type}")
                self.act(action.action_type, action.payload)
                return action

        # デフォルト: 何もしない
        return self.act("noop", {"reason": "no_rule_matched"})

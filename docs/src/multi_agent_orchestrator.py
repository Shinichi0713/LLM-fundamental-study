"""
orchestrator.py
マルチAIエージェントフレームワーク - オーケストレータ

複数エージェントの調整・スケジューリング・通信仲介を担当
- エージェントの登録・管理
- タスクの分配・委譲
- エージェント間通信の仲介
- 競合解決・優先順位付け
- ワークフロー実行（順次・並列・ハイブリッド）
"""

import time
import uuid
import json
from typing import Dict, List, Any, Optional, Callable, Union, Type
from dataclasses import dataclass, field
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from multi_agent_agent import BaseAgent, AgentConfig, Action, AgentStatus


class WorkflowType(Enum):
    SEQUENTIAL = "sequential"      # 順次実行
    PARALLEL = "parallel"          # 並列実行
    HYBRID = "hybrid"              # ハイブリッド
    CONSENSUS = "consensus"        # 合意形成
    HIERARCHICAL = "hierarchical"  # 階層型


@dataclass
class Task:
    """オーケストレータが管理するタスク"""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    assigned_to: Optional[str] = None  # エージェント名
    priority: int = 5  # 1-10, 低いほど優先
    dependencies: List[str] = field(default_factory=list)
    status: str = "pending"  # pending, running, completed, failed
    result: Any = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    """エージェント間メッセージ"""
    msg_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    sender: str = ""
    recipients: List[str] = field(default_factory=list)
    content: Any = None
    msg_type: str = "chat"  # chat, task, result, broadcast, system
    timestamp: float = field(default_factory=time.time)
    in_reply_to: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgentRegistry:
    """エージェント登録・管理システム"""

    def __init__(self):
        self._agents: Dict[str, BaseAgent] = {}
        self._agents_by_role: Dict[str, List[str]] = {}
        self._lock = threading.RLock()

    def register(self, agent: BaseAgent) -> str:
        """エージェントを登録"""
        with self._lock:
            self._agents[agent.name] = agent
            role = agent.config.role
            if role not in self._agents_by_role:
                self._agents_by_role[role] = []
            self._agents_by_role[role].append(agent.name)
        return agent.name

    def unregister(self, name: str) -> bool:
        """エージェントを登録解除"""
        with self._lock:
            if name not in self._agents:
                return False
            agent = self._agents.pop(name)
            role = agent.config.role
            if role in self._agents_by_role:
                self._agents_by_role[role].remove(name)
        return True

    def get(self, name: str) -> Optional[BaseAgent]:
        return self._agents.get(name)

    def get_by_role(self, role: str) -> List[BaseAgent]:
        names = self._agents_by_role.get(role, [])
        return [self._agents[n] for n in names if n in self._agents]

    def list_all(self) -> List[BaseAgent]:
        return list(self._agents.values())

    def list_names(self) -> List[str]:
        return list(self._agents.keys())

    def count(self) -> int:
        return len(self._agents)


class MessageBus:
    """エージェント間メッセージングの仲介（Pub/Subパターン）"""

    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = {}  # topic -> callbacks
        self._history: List[Message] = []
        self._lock = threading.RLock()

    def subscribe(self, topic: str, callback: Callable[[Message], None]):
        """トピックを購読"""
        with self._lock:
            if topic not in self._subscribers:
                self._subscribers[topic] = []
            self._subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: Callable[[Message], None]):
        with self._lock:
            if topic in self._subscribers:
                self._subscribers[topic].remove(callback)

    def publish(self, message: Message):
        """メッセージを発行"""
        with self._lock:
            self._history.append(message)

        # ブロードキャスト
        if "broadcast" in self._subscribers:
            for cb in self._subscribers["broadcast"]:
                try:
                    cb(message)
                except Exception as e:
                    print(f"MessageBus error: {e}")

        # 宛先別
        for recipient in message.recipients:
            topic = f"agent:{recipient}"
            if topic in self._subscribers:
                for cb in self._subscribers[topic]:
                    try:
                        cb(message)
                    except Exception as e:
                        print(f"MessageBus error: {e}")

        # 送信者別
        sender_topic = f"from:{message.sender}"
        if sender_topic in self._subscribers:
            for cb in self._subscribers[sender_topic]:
                try:
                    cb(message)
                except Exception as e:
                    print(f"MessageBus error: {e}")

    def get_history(self, sender: Optional[str] = None,
                    msg_type: Optional[str] = None,
                    limit: int = 100) -> List[Message]:
        """メッセージ履歴を取得"""
        results = self._history
        if sender:
            results = [m for m in results if m.sender == sender]
        if msg_type:
            results = [m for m in results if m.msg_type == msg_type]
        return results[-limit:]

    def clear_history(self):
        self._history.clear()


class Orchestrator:
    """
    マルチAIエージェントオーケストレータ

    機能:
    - エージェントのライフサイクル管理
    - タスクのスケジューリングと分配
    - エージェント間通信の仲介
    - ワークフロー実行（順次・並列・合意形成）
    - 競合解決と優先順位付け
    """

    def __init__(self, max_workers: int = 4, verbose: bool = False):
        self.registry = AgentRegistry()
        self.message_bus = MessageBus()
        self.tasks: Dict[str, Task] = {}
        self.verbose = verbose
        self.max_workers = max_workers
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.RLock()
        self._setup_default_routing()

    def _log(self, message: str):
        if self.verbose:
            print(f"[Orchestrator] {message}")

    def _setup_default_routing(self):
        """デフォルトのメッセージルーティングを設定"""
        # エージェントへのメッセージを自動的に配送
        def route_to_agent(msg: Message):
            for recipient in msg.recipients:
                agent = self.registry.get(recipient)
                if agent:
                    agent.receive_message({
                        "from": msg.sender,
                        "content": msg.content,
                        "type": msg.msg_type,
                        "msg_id": msg.msg_id,
                        "metadata": msg.metadata
                    })

        self.message_bus.subscribe("broadcast", route_to_agent)
        for name in self.registry.list_names():
            self.message_bus.subscribe(f"agent:{name}", route_to_agent)

    def add_agent(self, agent: BaseAgent) -> str:
        """エージェントを登録"""
        name = self.registry.register(agent)
        # 新しいエージェントのメッセージルーティングを設定
        def route_to_agent(msg: Message):
            if agent.name in msg.recipients:
                agent.receive_message({
                    "from": msg.sender,
                    "content": msg.content,
                    "type": msg.msg_type,
                    "msg_id": msg.msg_id,
                    "metadata": msg.metadata
                })
        self.message_bus.subscribe("broadcast", route_to_agent)
        self.message_bus.subscribe(f"agent:{agent.name}", route_to_agent)
        self._log(f"Agent \"{name}\" registered (role={agent.config.role})")
        return name

    def remove_agent(self, name: str):
        """エージェントを登録解除"""
        agent = self.registry.get(name)
        if agent:
            agent.stop()
        self.registry.unregister(name)
        self._log(f"Agent \"{name}\" removed")

    def send_message(self, sender: str, recipients: Union[str, List[str]],
                     content: Any, msg_type: str = "chat",
                     in_reply_to: Optional[str] = None) -> Message:
        """エージェント間メッセージを送信"""
        if isinstance(recipients, str):
            recipients = [recipients]
        msg = Message(
            sender=sender,
            recipients=recipients,
            content=content,
            msg_type=msg_type,
            in_reply_to=in_reply_to
        )
        self.message_bus.publish(msg)
        self._log(f"Message {msg.msg_id}: {sender} -> {recipients} ({msg_type})")
        return msg

    def broadcast(self, sender: str, content: Any, msg_type: str = "broadcast") -> Message:
        """全エージェントにブロードキャスト"""
        all_names = self.registry.list_names()
        return self.send_message(sender, all_names, content, msg_type)

    def create_task(self, description: str, assigned_to: Optional[str] = None,
                    priority: int = 5, dependencies: Optional[List[str]] = None,
                    metadata: Optional[Dict] = None) -> Task:
        """タスクを作成"""
        task = Task(
            description=description,
            assigned_to=assigned_to,
            priority=priority,
            dependencies=dependencies or [],
            metadata=metadata or {}
        )
        self.tasks[task.task_id] = task
        self._log(f"Task {task.task_id} created: {description[:50]}")
        return task

    def assign_task(self, task_id: str, agent_name: str) -> bool:
        """タスクをエージェントに割り当て"""
        task = self.tasks.get(task_id)
        agent = self.registry.get(agent_name)
        if not task or not agent:
            return False
        task.assigned_to = agent_name
        self.send_message(
            sender="orchestrator",
            recipients=agent_name,
            content={"task_id": task_id, "description": task.description, **task.metadata},
            msg_type="task"
        )
        task.status = "running"
        self._log(f"Task {task_id} assigned to {agent_name}")
        return True

    def run_task(self, task_id: str, observation: Optional[Dict] = None,
                 max_steps: int = 10) -> Task:
        """単一タスクを実行"""
        task = self.tasks.get(task_id)
        if not task or not task.assigned_to:
            raise ValueError(f"Task {task_id} not found or not assigned")

        agent = self.registry.get(task.assigned_to)
        if not agent:
            task.status = "failed"
            return task

        self._log(f"Running task {task_id} with {agent.name}")
        try:
            actions = agent.run(max_steps=max_steps, observation=observation)
            task.result = [a.__dict__ for a in actions]
            task.status = "completed"
            task.completed_at = time.time()
            self.send_message(
                sender=agent.name,
                recipients="orchestrator",
                content={"task_id": task_id, "status": "completed", "actions": len(actions)},
                msg_type="result"
            )
        except Exception as e:
            task.status = "failed"
            task.result = str(e)
            self._log(f"Task {task_id} failed: {e}")

        return task

    def run_sequential(self, task_ids: List[str],
                       observation: Optional[Dict] = None,
                       max_steps: int = 10) -> List[Task]:
        """タスクを順次実行"""
        results = []
        for tid in task_ids:
            task = self.run_task(tid, observation, max_steps)
            results.append(task)
            if task.status == "failed":
                self._log(f"Sequential workflow stopped at task {tid}")
                break
        return results

    def run_parallel(self, task_ids: List[str],
                     observation: Optional[Dict] = None,
                     max_steps: int = 10) -> List[Task]:
        """タスクを並列実行"""
        futures = {}
        for tid in task_ids:
            future = self._executor.submit(self.run_task, tid, observation, max_steps)
            futures[future] = tid

        results = []
        for future in as_completed(futures):
            tid = futures[future]
            try:
                task = future.result()
                results.append(task)
            except Exception as e:
                self._log(f"Parallel task {tid} failed: {e}")
                task = self.tasks.get(tid)
                if task:
                    task.status = "failed"
                    task.result = str(e)
                    results.append(task)

        return results

    def run_consensus(self, task_description: str,
                      agent_names: List[str],
                      max_steps: int = 10) -> Dict[str, Any]:
        """
        複数エージェントに同じタスクを実行させ、合意形成を行う
        """
        self._log(f"Consensus workflow: {task_description[:50]} with {agent_names}")

        # 各エージェントにタスクを割り当て
        task_ids = []
        for name in agent_names:
            task = self.create_task(task_description, assigned_to=name, priority=1)
            task_ids.append(task.task_id)

        # 並列実行
        results = self.run_parallel(task_ids, max_steps=max_steps)

        # 結果を集約
        consensus_result = {
            "task": task_description,
            "participants": agent_names,
            "results": {},
            "agreement": None
        }

        for task in results:
            if task.status == "completed"::
                consensus_result["results"][task.assigned_to] = task.result

        # 簡易的な合意判定（結果の比較）
        if len(consensus_result["results"]) > 1:
            # ここでは結果の数を比較（実際にはより高度な合意ロジックを実装可能）
            consensus_result["agreement"] = "partial"
        elif len(consensus_result["results"]) == len(agent_names):
            consensus_result["agreement"] = "full"
        else:
            consensus_result["agreement"] = "none"

        return consensus_result

    def run_hierarchical(self, manager_name: str, worker_names: List[str],
                         task_description: str, max_steps: int = 10) -> Dict[str, Any]:
        """
        階層型ワークフロー: マネージャーがタスクを分割し、ワーカーが実行
        """
        self._log(f"Hierarchical workflow: manager={manager_name}, workers={worker_names}")

        # マネージャーにタスク分割を依頼
        manager = self.registry.get(manager_name)
        if not manager:
            raise ValueError(f"Manager {manager_name} not found")

        # マネージャーにサブタスク分割を実行させる
        subtasks_msg = self.send_message(
            sender="orchestrator",
            recipients=manager_name,
            content={"task": task_description, "workers": worker_names, "action": "decompose"},
            msg_type="task"
        )

        # サブタスクを作成・割り当て
        subtask_results = []
        for i, worker_name in enumerate(worker_names):
            subtask_desc = f"[{task_description}] Subtask #{i+1} for {worker_name}"
            subtask = self.create_task(subtask_desc, assigned_to=worker_name, priority=2)
            result = self.run_task(subtask.task_id, max_steps=max_steps)
            subtask_results.append(result)

        # 結果を集約
        return {
            "manager": manager_name,
            "workers": worker_names,
            "subtasks": [t.__dict__ for t in subtask_results]
        }

    def get_system_state(self) -> Dict[str, Any]:
        """システム全体の状態を取得"""
        return {
            "agents": [a.get_state() for a in self.registry.list_all()],
            "tasks": {tid: {
                "description": t.description,
                "status": t.status,
                "assigned_to": t.assigned_to,
                "priority": t.priority
            } for tid, t in self.tasks.items()},
            "message_count": len(self.message_bus._history),
            "agent_count": self.registry.count()
        }

    def reset_all(self):
        """全エージェント・タスク・メッセージをリセット"""
        for agent in self.registry.list_all():
            agent.reset()
        self.tasks.clear()
        self.message_bus.clear_history()
        self._log("All agents and tasks reset")

    def shutdown(self):
        """オーケストレータをシャットダウン"""
        for agent in self.registry.list_all():
            agent.stop()
        self._executor.shutdown(wait=True)
        self._log("Orchestrator shutdown")

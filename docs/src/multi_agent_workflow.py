"""
workflow.py
マルチAIエージェントフレームワーク - ワークフロー定義と実行

複雑なマルチエージェントワークフローを宣言的に定義・実行
"""

import time
import uuid
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from concurrent.futures import ThreadPoolExecutor

from multi_agent_agent import BaseAgent, Action
from multi_agent_orchestrator import Orchestrator, Task, Message


class StepType(Enum):
    SEQUENTIAL = "sequential"      # 順次実行
    PARALLEL = "parallel"          # 並列実行
    CONDITIONAL = "conditional"   # 条件分岐
    LOOP = "loop"                  # ループ
    MAP_REDUCE = "map_reduce"      # Map-Reduce
    AGENT_CALL = "agent_call"      # 単一エージェント呼び出し
    BROADCAST = "broadcast"        # ブロードキャスト
    GATHER = "gather"              # 結果収集
    CUSTOM = "custom"              # カスタム関数


@dataclass
class WorkflowStep:
    """ワークフローの個別ステップ"""
    step_id: str = field(default_factory=lambda: str(uuid.uuid4())[:6])
    step_type: StepType = StepType.SEQUENTIAL
    name: str = ""
    description: str = ""
    agent_names: List[str] = field(default_factory=list)
    task_template: str = ""
    condition: Optional[Callable[[Dict[str, Any]], bool]] = None
    loop_condition: Optional[Callable[[Dict[str, Any]], bool]] = None
    max_iterations: int = 10
    custom_func: Optional[Callable] = None
    input_mapping: Dict[str, str] = field(default_factory=dict)
    output_mapping: Dict[str, str] = field(default_factory=dict)
    next_steps: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowResult:
    """ワークフロー実行結果"""
    workflow_id: str = ""
    status: str = "pending"  # pending, running, completed, failed
    steps_results: Dict[str, Any] = field(default_factory=dict)
    final_output: Any = None
    start_time: float = 0.0
    end_time: float = 0.0
    error: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        if self.end_time and self.start_time:
            return self.end_time - self.start_time
        return 0.0


class Workflow:
    """
    宣言的マルチエージェントワークフロー

    使用例:
        workflow = Workflow("code_review")
        workflow.add_step(WorkflowStep(
            step_type=StepType.AGENT_CALL,
            name="analyze",
            agent_names=["analyzer"],
            task_template="Analyze this code: {code}"
        ))
        workflow.add_step(WorkflowStep(
            step_type=StepType.PARALLEL,
            name="review",
            agent_names=["reviewer1", "reviewer2"],
            task_template="Review: {analyze_result}"
        ))
        result = workflow.execute(orchestrator, context={"code": "..."})
    """

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.steps: Dict[str, WorkflowStep] = {}
        self.entry_point: Optional[str] = None
        self._step_order: List[str] = []

    def add_step(self, step: WorkflowStep, after: Optional[str] = None) -> str:
        """ステップを追加"""
        self.steps[step.step_id] = step
        if after and after in self.steps:
            idx = self._step_order.index(after)
            self._step_order.insert(idx + 1, step.step_id)
        else:
            self._step_order.append(step.step_id)

        if self.entry_point is None:
            self.entry_point = step.step_id

        return step.step_id

    def add_sequential(self, name: str, agent_names: List[str],
                       task_template: str, **kwargs) -> str:
        """順次実行ステップを追加"""
        step = WorkflowStep(
            step_type=StepType.SEQUENTIAL,
            name=name,
            agent_names=agent_names,
            task_template=task_template,
            **kwargs
        )
        return self.add_step(step)

    def add_parallel(self, name: str, agent_names: List[str],
                     task_template: str, **kwargs) -> str:
        """並列実行ステップを追加"""
        step = WorkflowStep(
            step_type=StepType.PARALLEL,
            name=name,
            agent_names=agent_names,
            task_template=task_template,
            **kwargs
        )
        return self.add_step(step)

    def add_conditional(self, name: str, condition: Callable,
                        true_step: str, false_step: str, **kwargs) -> str:
        """条件分岐ステップを追加"""
        step = WorkflowStep(
            step_type=StepType.CONDITIONAL,
            name=name,
            condition=condition,
            next_steps=[true_step, false_step],
            **kwargs
        )
        return self.add_step(step)

    def add_loop(self, name: str, agent_names: List[str],
                 task_template: str, loop_condition: Callable,
                 max_iterations: int = 10, **kwargs) -> str:
        """ループステップを追加"""
        step = WorkflowStep(
            step_type=StepType.LOOP,
            name=name,
            agent_names=agent_names,
            task_template=task_template,
            loop_condition=loop_condition,
            max_iterations=max_iterations,
            **kwargs
        )
        return self.add_step(step)

    def add_map_reduce(self, name: str, agent_name: str,
                       map_template: str, reduce_template: str,
                       input_list_key: str, **kwargs) -> str:
        """Map-Reduceステップを追加"""
        step = WorkflowStep(
            step_type=StepType.MAP_REDUCE,
            name=name,
            agent_names=[agent_name],
            task_template=map_template,
            metadata={"reduce_template": reduce_template, "input_list_key": input_list_key},
            **kwargs
        )
        return self.add_step(step)

    def add_custom(self, name: str, func: Callable,
                   **kwargs) -> str:
        """カスタム関数ステップを追加"""
        step = WorkflowStep(
            step_type=StepType.CUSTOM,
            name=name,
            custom_func=func,
            **kwargs
        )
        return self.add_step(step)

    def _resolve_template(self, template: str, context: Dict[str, Any]) -> str:
        """テンプレート文字列をコンテキストで解決"""
        try:
            return template.format(**context)
        except KeyError as e:
            return template  # 解決できない場合はそのまま返す

    def _execute_step(self, step: WorkflowStep, orchestrator: Orchestrator,
                      context: Dict[str, Any]) -> Any:
        """単一ステップを実行"""
        task_desc = self._resolve_template(step.task_template, context)

        if step.step_type == StepType.SEQUENTIAL:
            results = []
            for agent_name in step.agent_names:
                task = orchestrator.create_task(task_desc, assigned_to=agent_name, priority=1)
                result_task = orchestrator.run_task(task.task_id, observation={"context": context})
                results.append(result_task.result)
            return results[0] if len(results) == 1 else results

        elif step.step_type == StepType.PARALLEL:
            task_ids = []
            for agent_name in step.agent_names:
                task = orchestrator.create_task(task_desc, assigned_to=agent_name, priority=1)
                task_ids.append(task.task_id)
            result_tasks = orchestrator.run_parallel(task_ids, observation={"context": context})
            return [t.result for t in result_tasks]

        elif step.step_type == StepType.AGENT_CALL:
            if not step.agent_names:
                raise ValueError("AGENT_CALL requires at least one agent")
            task = orchestrator.create_task(task_desc, assigned_to=step.agent_names[0], priority=1)
            result_task = orchestrator.run_task(task.task_id, observation={"context": context})
            return result_task.result

        elif step.step_type == StepType.BROADCAST:
            orchestrator.broadcast("orchestrator", task_desc, msg_type="task")
            return {"broadcasted": True, "recipients": step.agent_names}

        elif step.step_type == StepType.GATHER:
            # エージェントからの応答を待機・収集
            import time
            time.sleep(0.5)  # 簡易的な待機
            messages = orchestrator.message_bus.get_history(msg_type="result", limit=50)
            return [m.content for m in messages]

        elif step.step_type == StepType.CONDITIONAL:
            if step.condition and step.condition(context):
                return {"branch": "true", "next": step.next_steps[0] if step.next_steps else None}
            else:
                return {"branch": "false", "next": step.next_steps[1] if len(step.next_steps) > 1 else None}

        elif step.step_type == StepType.LOOP:
            results = []
            iteration = 0
            while iteration < step.max_iterations:
                if step.loop_condition and not step.loop_condition(context):
                    break
                task = orchestrator.create_task(task_desc, assigned_to=step.agent_names[0], priority=1)
                result_task = orchestrator.run_task(task.task_id, observation={"context": context, "iteration": iteration})
                results.append(result_task.result)
                context[f"{step.name}_last_result"] = result_task.result
                iteration += 1
            return {"iterations": iteration, "results": results}

        elif step.step_type == StepType.MAP_REDUCE:
            input_list = context.get(step.metadata.get("input_list_key", ""), [])
            map_results = []
            for item in input_list:
                item_context = {**context, "item": item}
                item_task = self._resolve_template(step.task_template, item_context)
                task = orchestrator.create_task(item_task, assigned_to=step.agent_names[0], priority=1)
                result_task = orchestrator.run_task(task.task_id, observation={"context": item_context})
                map_results.append(result_task.result)

            # Reduce phase
            reduce_context = {**context, "map_results": map_results}
            reduce_task_desc = self._resolve_template(step.metadata.get("reduce_template", ""), reduce_context)
            if reduce_task_desc:
                task = orchestrator.create_task(reduce_task_desc, assigned_to=step.agent_names[0], priority=1)
                result_task = orchestrator.run_task(task.task_id, observation={"context": reduce_context})
                return {"map_results": map_results, "reduce_result": result_task.result}
            return {"map_results": map_results}

        elif step.step_type == StepType.CUSTOM:
            if step.custom_func:
                return step.custom_func(context, orchestrator)
            return {"error": "No custom function provided"}

        return {"error": f"Unknown step type: {step.step_type}"}

    def execute(self, orchestrator: Orchestrator,
                context: Optional[Dict[str, Any]] = None,
                max_steps: int = 100) -> WorkflowResult:
        """ワークフローを実行"""
        result = WorkflowResult(
            workflow_id=str(uuid.uuid4())[:8],
            status="running",
            start_time=time.time(),
            context=context or {}
        )

        execution_context = (context or {}).copy()
        executed_steps = set()
        step_count = 0

        try:
            for step_id in self._step_order:
                if step_count >= max_steps:
                    break
                if step_id in executed_steps:
                    continue

                step = self.steps[step_id]
                step_result = self._execute_step(step, orchestrator, execution_context)
                result.steps_results[step.name or step_id] = step_result
                execution_context[f"{step.name}_result"] = step_result
                executed_steps.add(step_id)
                step_count += 1

                # 条件分岐の処理
                if step.step_type == StepType.CONDITIONAL and step.next_steps:
                    branch = step_result.get("branch")
                    next_step = step_result.get("next")
                    if next_step and next_step in self.steps:
                        # 分岐先のステップを次に実行
                        pass

            result.status = "completed"
            result.final_output = execution_context

        except Exception as e:
            result.status = "failed"
            result.error = str(e)

        result.end_time = time.time()
        return result


class WorkflowLibrary:
    """プリセットワークフローライブラリ"""

    @staticmethod
    def create_debate_workflow(topic: str, num_debaters: int = 3,
                                num_rounds: int = 2) -> Workflow:
        """
        ディベートワークフロー
        複数エージェントが議論し、最終的に合意形成
        """
        wf = Workflow("debate", f"Debate on: {topic}")

        # 各デベーターに立場を割り当て
        for i in range(num_debaters):
            wf.add_step(WorkflowStep(
                step_type=StepType.AGENT_CALL,
                name=f"debater_{i+1}_opening",
                agent_names=[f"debater_{i+1}"],
                task_template=f"State your position on \"{topic}\". Round 1."
            ))

        # 反駁ラウンド
        for round_num in range(2, num_rounds + 1):
            for i in range(num_debaters):
                wf.add_step(WorkflowStep(
                    step_type=StepType.AGENT_CALL,
                    name=f"debater_{i+1}_round{round_num}",
                    agent_names=[f"debater_{i+1}"],
                    task_template=f"Respond to others\' arguments on \"{topic}\". Round {round_num}."
                ))

        # 合意形成
        wf.add_step(WorkflowStep(
            step_type=StepType.AGENT_CALL,
            name="consensus",
            agent_names=["moderator"],
            task_template=f"Summarize the debate on \"{topic}\" and identify areas of agreement."
        ))

        return wf

    @staticmethod
    def create_mapreduce_workflow(items: List[str], map_agent: str,
                                   reduce_agent: str) -> Workflow:
        """
        Map-Reduceワークフロー
        大量のデータを分散処理して集約
        """
        wf = Workflow("mapreduce", "Distributed processing workflow")
        wf.add_step(WorkflowStep(
            step_type=StepType.MAP_REDUCE,
            name="process_items",
            agent_names=[map_agent],
            task_template="Process item: {item}",
            metadata={
                "reduce_template": "Synthesize these results: {map_results}",
                "input_list_key": "items"
            }
        ))
        return wf

    @staticmethod
    def create_research_workflow(query: str) -> Workflow:
        """
        研究ワークフロー
        検索→分析→要約のパイプライン
        """
        wf = Workflow("research", f"Research on: {query}")

        wf.add_step(WorkflowStep(
            step_type=StepType.AGENT_CALL,
            name="search",
            agent_names=["researcher"],
            task_template=f"Search for information about: {query}"
        ))

        wf.add_step(WorkflowStep(
            step_type=StepType.PARALLEL,
            name="analyze",
            agent_names=["analyst_1", "analyst_2"],
            task_template=f"Analyze the findings about: {query}"
        ))

        wf.add_step(WorkflowStep(
            step_type=StepType.AGENT_CALL,
            name="summarize",
            agent_names=["writer"],
            task_template=f"Write a comprehensive summary about: {query}"
        ))

        return wf

"""
example_multi_agent.py
マルチAIエージェントフレームワーク - 使用例・デモ

包括的なマルチエージェントシステムの使用例:
1. 単一エージェントの実行
2. 複数エージェント間の通信
3. ワークフロー実行（順次・並列・合意形成）
4. ツールを使ったエージェント
5. 研究ワークフローの実行
"""

import json
from multi_agent_agent import (
    BaseAgent, LLMAgent, ToolAgent, ReactiveAgent,
    AgentConfig, MockLLM, AgentStatus
)
from multi_agent_orchestrator import Orchestrator, Task, Message, WorkflowType
from multi_agent_tools import (
    ToolRegistry, CalculatorTool, SearchTool,
    FileTool, MemoryTool, DataAnalysisTool
)
from multi_agent_workflow import Workflow, WorkflowStep, StepType, WorkflowLibrary


def demo_1_single_agent():
    """デモ1: 単一LLMエージェントの実行"""
    print("=" * 60)
    print("デモ1: 単一LLMエージェント")
    print("=" * 60)

    # モックLLM（実際の実装ではOpenAI/Anthropic/ローカルモデルに置き換え）
    llm = MockLLM(responses=[
        "THOUGHT: ユーザーはPythonのリスト内包表記について質問しています\nACTION: explain | {\"topic\": \"list_comprehension\", \"language\": \"python\"}",
        "THOUGHT: 説明が完了しました\nACTION: terminate | {\"status\": \"success\"}"
    ])

    config = AgentConfig(
        name="tutor",
        role="teacher",
        description="Pythonプログラミングの講師エージェント",
        verbose=True
    )

    agent = LLMAgent(config, llm=llm)

    # エージェント実行
    print("\n--- エージェント実行 ---")
    actions = agent.run(max_steps=3, observation={"user_query": "リスト内包表記を教えて"})

    print(f"\n実行されたアクション数: {len(actions)}")
    for i, act in enumerate(actions):
        print(f"  Step {i+1}: {act.action_type} -> {act.payload}")

    print(f"\n思考履歴 ({len(agent.thought_history)}件):")
    for t in agent.thought_history:
        print(f"  [{t.step}] {t.content[:60]}...")

    print(f"\nエージェント状態: {agent.get_state()}")
    return agent


def demo_2_multi_agent_communication():
    """デモ2: 複数エージェント間の通信"""
    print("\n" + "=" * 60)
    print("デモ2: 複数エージェント間の通信")
    print("=" * 60)

    orch = Orchestrator(verbose=True)

    # エージェント作成
    researcher = LLMAgent(
        AgentConfig(name="researcher", role="research", verbose=True),
        llm=MockLLM(responses=[
            "THOUGHT: 量子コンピューティングについて調査します\nACTION: search | {\"query\": \"quantum computing basics\"}",
            "THOUGHT: 調査結果をanalystに送ります\nACTION: send_message | {\"to\": \"analyst\", \"content\": \"量子ビットは重ね合わせと量子もつれが特徴です\"}"
        ])
    )

    analyst = LLMAgent(
        AgentConfig(name="analyst", role="analysis", verbose=True),
        llm=MockLLM(responses=[
            "THOUGHT: researcherからの情報を分析します\nACTION: analyze | {\"topic\": \"quantum_superposition\"}",
            "THOUGHT: 分析完了\nACTION: terminate | {\"status\": \"done\"}"
        ])
    )

    # オーケストレータに登録
    orch.add_agent(researcher)
    orch.add_agent(analyst)

    print("\n--- エージェント登録 ---")
    print(f"登録済みエージェント: {orch.registry.list_names()}")

    # メッセージ送信
    print("\n--- メッセージ送信 ---")
    orch.send_message(
        sender="user",
        recipients="researcher",
        content={"task": "量子コンピューティングについて調査してください"},
        msg_type="task"
    )

    # researcherを実行
    print("\n--- researcher実行 ---")
    actions = researcher.run(max_steps=2)

    # researcherがanalystにメッセージを送信
    print("\n--- researcher -> analyst メッセージ ---")
    msg = orch.send_message(
        sender="researcher",
        recipients="analyst",
        content="量子ビットは重ね合わせと量子もつれが特徴です",
        msg_type="chat"
    )

    # analystの受信メッセージを確認
    print(f"\nanalystの受信メッセージ: {analyst.get_messages()}")

    # analystを実行
    print("\n--- analyst実行 ---")
    actions = analyst.run(max_steps=2)

    print(f"\nシステム状態: {json.dumps(orch.get_system_state(), indent=2, default=str)}")
    return orch


def demo_3_tools():
    """デモ3: ツールを使ったエージェント"""
    print("\n" + "=" * 60)
    print("デモ3: ツールを使ったエージェント")
    print("=" * 60)

    # ツールレジストリ作成
    registry = ToolRegistry()
    registry.create_default_registry()

    print(f"\n登録済みツール: {registry.list_tools()}")

    # ツール実行
    print("\n--- 計算ツール ---")
    result = registry.execute("calculator", expression="sqrt(2) * pi")
    print(f"sqrt(2) * pi = {result}")

    print("\n--- 検索ツール ---")
    search_tool = SearchTool(knowledge_base={
        "Python": "プログラミング言語",
        "Rust": "システムプログラミング言語",
        "TypeScript": "JavaScriptのスーパーセット"
    })
    registry.register(search_tool)
    result = registry.execute("search", query="Rust", top_k=2)
    print(f"検索結果: {result}")

    print("\n--- データ分析ツール ---")
    data = [10, 20, 30, 40, 50]
    result = registry.execute("data_analysis", data=data, operation="summary")
    print(f"データ分析結果: {result}")

    print("\n--- メモリツール ---")
    registry.execute("memory", operation="set", key="user_name", value="Alice")
    result = registry.execute("memory", operation="get", key="user_name")
    print(f"メモリ取得: {result}")

    print(f"\nツール使用統計: {registry.get_stats()}")
    return registry


def demo_4_workflow():
    """デモ4: ワークフロー実行"""
    print("\n" + "=" * 60)
    print("デモ4: ワークフロー実行")
    print("=" * 60)

    # オーケストレータとエージェント設定
    orch = Orchestrator(verbose=True)

    # モックLLMを持つエージェント群
    for name, role in [("searcher", "search"), ("analyzer", "analysis"), ("writer", "writing")]:
        agent = LLMAgent(
            AgentConfig(name=name, role=role, verbose=True),
            llm=MockLLM(responses=[
                f"THOUGHT: {name}がタスクを実行します\nACTION: work | {\"agent\": name}",
                "THOUGHT: 完了\nACTION: terminate | {\"status\": \"done\"}"
            ])
        )
        orch.add_agent(agent)

    # ワークフロー作成
    wf = Workflow("research_pipeline", "研究パイプライン")

    # ステップ1: 検索（agent_call）
    wf.add_step(WorkflowStep(
        step_type=StepType.AGENT_CALL,
        name="search",
        agent_names=["searcher"],
        task_template="Search for information about: {topic}"
    ))

    # ステップ2: 並列分析
    wf.add_step(WorkflowStep(
        step_type=StepType.PARALLEL,
        name="analyze",
        agent_names=["analyzer"],
        task_template="Analyze the search results for: {topic}"
    ))

    # ステップ3: 要約
    wf.add_step(WorkflowStep(
        step_type=StepType.AGENT_CALL,
        name="summarize",
        agent_names=["writer"],
        task_template="Write a summary about: {topic}"
    ))

    # ワークフロー実行
    print("\n--- ワークフロー実行 ---")
    result = wf.execute(orch, context={"topic": "機械学習の基礎"})

    print(f"\nワークフローID: {result.workflow_id}")
    print(f"ステータス: {result.status}")
    print(f"実行時間: {result.duration:.4f}秒")
    print(f"ステップ結果: {json.dumps(result.steps_results, indent=2, default=str)}")

    return wf, orch


def demo_5_reactive_agent():
    """デモ5: 反応型エージェント"""
    print("\n" + "=" * 60)
    print("デモ5: 反応型エージェント（ルールベース）")
    print("=" * 60)

    agent = ReactiveAgent(
        AgentConfig(name="monitor", role="monitoring", verbose=True)
    )

    # ルールを追加
    # ルール1: 温度が高い場合、アラートを発報
    agent.add_rule(
        condition=lambda obs: obs.get("temperature", 0) > 80,
        action=lambda obs: Action(
            action_type="alert",
            payload={"level": "high", "temperature": obs.get("temperature")},
            timestamp=0,
            source_agent="monitor"
        )
    )

    # ルール2: 温度が異常に高い場合、シャットダウン
    agent.add_rule(
        condition=lambda obs: obs.get("temperature", 0) > 100,
        action=lambda obs: Action(
            action_type="shutdown",
            payload={"reason": "overheating", "temperature": obs.get("temperature")},
            timestamp=0,
            source_agent="monitor"
        )
    )

    # ルール3: バッテリーが低い場合、警告
    agent.add_rule(
        condition=lambda obs: obs.get("battery", 100) < 20,
        action=lambda obs: Action(
            action_type="warning",
            payload={"battery": obs.get("battery"), "message": "Low battery"},
            timestamp=0,
            source_agent="monitor"
        )
    )

    # テスト観測
    test_cases = [
        {"temperature": 85, "battery": 50},
        {"temperature": 105, "battery": 30},
        {"temperature": 60, "battery": 10},
        {"temperature": 50, "battery": 80},  # 何もマッチしない
    ]

    print("\n--- 反応型エージェント実行 ---")
    for obs in test_cases:
        action = agent.step(obs)
        print(f"  観測: {obs} -> アクション: {action.action_type} {action.payload}")

    print(f"\n思考履歴 ({len(agent.thought_history)}件):")
    for t in agent.thought_history:
        print(f"  [{t.step}] {t.content}")

    return agent


def demo_6_consensus():
    """デモ6: 合意形成ワークフロー"""
    print("\n" + "=" * 60)
    print("デモ6: 合意形成ワークフロー")
    print("=" * 60)

    orch = Orchestrator(verbose=True)

    # 複数のエージェントが同じ問題を解く
    for i in range(3):
        agent = LLMAgent(
            AgentConfig(name=f"solver_{i+1}", role="solver", verbose=True),
            llm=MockLLM(responses=[
                f"THOUGHT: solver_{i+1}が問題を解きます\nACTION: solve | {\"approach\": \"method_{i+1}\"}",
                "THOUGHT: 解決\nACTION: terminate | {\"answer\": 42}"
            ])
        )
        orch.add_agent(agent)

    print("\n--- 合意形成実行 ---")
    result = orch.run_consensus(
        task_description="2+2*2は何ですか？",
        agent_names=["solver_1", "solver_2", "solver_3"],
        max_steps=2
    )

    print(f"\n合意形成結果: {json.dumps(result, indent=2, default=str)}")
    return orch


def demo_7_tool_agent_integration():
    """デモ7: ツールエージェント統合"""
    print("\n" + "=" * 60)
    print("デモ7: ツールエージェント統合")
    print("=" * 60)

    # ツールレジストリ
    tool_registry = ToolRegistry()
    tool_registry.create_default_registry()

    # ツールエージェント作成
    llm = MockLLM(responses=[
        "THOUGHT: 計算が必要です\nACTION: calculator | {\"expression\": \"2**10 + 100\"}",
        "THOUGHT: 結果を確認しました\nACTION: terminate | {\"status\": \"done\"}"
    ])

    agent = ToolAgent(
        AgentConfig(name="math_agent", role="calculator", verbose=True),
        llm=llm
    )

    # ツール登録
    for name in tool_registry.list_tools():
        tool = tool_registry.get(name)
        agent.register_tool(name, tool, tool.schema.__dict__)

    print(f"\nエージェントに登録されたツール: {list(agent.tools.keys())}")

    # エージェント実行
    print("\n--- ツールエージェント実行 ---")
    actions = agent.run(max_steps=2)

    for i, act in enumerate(actions):
        print(f"  Step {i+1}: {act.action_type}")
        if "_result" in act.payload:
            print(f"    結果: {act.payload['_result']}")

    return agent


def main():
    """全デモを実行"""
    print("\n" + "█" * 60)
    print("  マルチAIエージェントフレームワーク - 総合デモ")
    print("█" * 60)

    demos = [
        ("単一LLMエージェント", demo_1_single_agent),
        ("複数エージェント通信", demo_2_multi_agent_communication),
        ("ツール使用", demo_3_tools),
        ("ワークフロー実行", demo_4_workflow),
        ("反応型エージェント", demo_5_reactive_agent),
        ("合意形成", demo_6_consensus),
        ("ツールエージェント統合", demo_7_tool_agent_integration),
    ]

    results = []
    for name, demo_func in demos:
        try:
            result = demo_func()
            results.append((name, "成功"))
            print(f"\n✅ {name}: 完了")
        except Exception as e:
            results.append((name, f"失敗: {e}"))
            print(f"\n❌ {name}: エラー - {e}")

    print("\n" + "=" * 60)
    print("デモ実行サマリー")
    print("=" * 60)
    for name, status in results:
        icon = "✅" if status == "成功" else "❌"
        print(f"  {icon} {name}: {status}")


if __name__ == "__main__":
    main()

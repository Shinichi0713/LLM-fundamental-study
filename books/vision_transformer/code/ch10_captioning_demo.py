"""第10章: 画像キャプション（画像説明）の処理フロー確認

ViT系の画像エンコーダを使った「画像 -> 説明文」タスクの流れを確認する。
※学習は行わない。学習済みモデルを利用する想定の最小デモ。

注意:
- 実行には transformers / timm など追加依存が必要になる場合があります。
- モデルによっては初回に重みダウンロードが発生します。
"""

from pathlib import Path


def run_with_transformers(image_path: str) -> None:
    """transformersの学習済みキャプションモデルを使う例（任意）。

    例として BLIP の image-captioning パイプラインを想定。
    環境に依存するため、importは関数内で行う。
    """
    from PIL import Image
    from transformers import pipeline

    image = Image.open(image_path).convert("RGB")

    # 小さめの学習済みモデル例（環境に応じて変更可）
    captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    result = captioner(image)

    print("=== caption result ===")
    for item in result:
        print(item["generated_text"])


def explain_flow() -> None:
    """モデルを実行しない場合でも、処理フローを確認できる説明出力。"""
    print("=== 画像キャプションの処理フロー（概念） ===")
    print("1. 画像を読み込む")
    print("2. 画像エンコーダ（ViTなど）で画像をパッチ特徴に変換する")
    print("3. 画像特徴を言語モデルが扱える表現に変換する（射影/クロスアテンション等）")
    print("4. 言語モデルが単語（トークン）を順番に生成する")
    print("5. 生成されたトークン列を文章として返す")
    print()
    print("ポイント: ViTは『画像を説明可能な特徴表現にする部品』として使われる。")


def main() -> None:
    image_path = "sample.jpg"

    explain_flow()

    if not Path(image_path).exists():
        print(f"[INFO] 画像ファイルが見つかりません: {image_path}")
        print("sample.jpg を置くと、学習済みモデルでのデモ実行を試せます。")
        return

    # 依存ライブラリがある環境でのみ実行する
    try:
        run_with_transformers(image_path)
    except Exception as e:
        print("[INFO] デモ実行はスキップしました（依存関係やモデル環境が未準備の可能性があります）。")
        print(f"reason: {e}")
        print("必要に応じて: pip install transformers")


if __name__ == "__main__":
    main()

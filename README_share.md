# Platonov型ピリオダイゼーション × 状態空間モデル（Streamlitアプリ）

このアプリは、Platonovの期分けに基づくトレーニング計画を、状態空間モデルで可視化・評価するStreamlitアプリです。

## 1. ローカルで実行（研究者向け最短手順）
```bash
# 仮想環境は任意（推奨）
python -m venv .venv
# Windows: .\.venv\Scripts\Activate
# macOS/Linux: source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
ブラウザで `http://localhost:8501` が開きます。

## 2. Streamlit Community Cloud で公開（**最も簡単**）
1. GitHub にリポジトリを作成して、`app.py` と `requirements.txt`（このフォルダの中身）をpush  
2. https://share.streamlit.io/ （Streamlit Community Cloud）にGitHub連携でログイン  
3. 「New app」→ 対象リポジトリを選択 → Branchと`app.py`を指定してDeploy  
4. 数十秒待つとURLが発行され、誰でもブラウザからアクセスできます

## 3. Hugging Face Spaces で公開（無料枠あり）
1. https://huggingface.co/spaces を開き、右上「Create new Space」→ **Streamlit** テンプレートを選択  
2. 作成したSpaceに、このフォルダの `app.py` と `requirements.txt` をアップロード  
3. 自動でビルドされ、公開URLが発行されます

## 4. Dockerで配布（環境差分なしで再現）
Docker Desktop をインストールした相手なら、次の2コマンドで再現できます。
```bash
# ビルド
docker build -t periodization-app .
# 実行（8501番で公開）
docker run --rm -p 8501:8501 periodization-app
```
ブラウザで `http://localhost:8501` を開きます。

## 5. 研究室やLAN内に一時公開（同一ネットワークのPCからアクセス）
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
- Windows ファイアウォールで 8501/TCP を許可してください
- アクセスURL例：`http://<あなたのPCのIPアドレス>:8501`

## 6. リポジトリに含める推奨ファイル
- `app.py`, `requirements.txt`
- `README.md`（この説明）
- `Dockerfile`（任意）
- `LICENSE`（配布条件を明示、例：MIT）

## 7. 連絡事項
- 本アプリは学術・研究目的のMVPです。指標の意味やパラメータは各競技・対象者に合わせて調整してください。
- バージョン管理（Git）を用い、変更履歴と結果の再現性を保つことを推奨します。

# Gemini 要素作業 TAS 社内引き継ぎ書

この手順書は `daily-work-cycle-splitter` の Gemini 要素作業区分機能（`tas_proto.elemental`）を社内環境でセットアップし、検証・評価を進めるための引き継ぎ資料です。従来の骨格推定（YOLOX-m / RTMPose-m）とは独立しており、GPU なしの Windows PC または Linux 環境で動きます。

社内環境で GitHub Copilot を使って実験準備、各水準の検証、80 分長尺検証、結果まとめ図解 HTML レポート作成、トラブル切り分けを順に進める場合は、[Muse 指示プロンプト集](copilot-prompts.md)を併用してください。

この手順書では社内 GCP 組織の権限申請手続きそのものや、動画ファイル・認証鍵の保管先運用ルールの策定は扱いません。社内管理者の規定に従って準備してください。

---

## 1. 社内環境セットアップ

### 1.1 前提ツール

- Python 3.12（`uv` を使うと `uv.lock` に沿って環境をそろえられます）
- FFmpeg と FFprobe（`drawtext` フィルターと `libx264` が有効なもの）
- Google Cloud CLI（`gcloud`）

GPU や PyTorch は不要です。`tas_proto.elemental` だけを使う場合、リポジトリ直下で `PYTHONPATH=src` を設定すれば標準ライブラリと FFmpeg、Google Cloud CLI のみで実行できます。全自動テスト（`pytest`）を動かす場合は `uv sync --frozen` を使ってください。

### 1.2 Google Cloud / Vertex AI の準備

1. 社内用の Google Cloud プロジェクトを用意し、課金アカウントを紐付けます。
2. 対象プロジェクトで Vertex AI API（`aiplatform.googleapis.com`）を有効にします。
3. 利用者に Vertex AI 実行権限（例: `roles/aiplatform.user`）を付与します。
4. 実行端末で Application Default Credentials（ADC）を認証します。

```powershell
# ユーザーアカウントで ADC を設定する場合
gcloud auth application-default login
gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT_ID>

# トークン取得を確認する（文字列が返れば成功）
gcloud auth application-default print-access-token --quiet
```

組織から配布された ADC JSON ファイルを使う場合は、リポジトリの外にファイルを置き、`TAS_AUTH=adc-file` と `GOOGLE_APPLICATION_CREDENTIALS` にそのファイルパスを設定します。認証鍵やトークンはリポジトリに置かないでください。

### 1.3 モデルと処理地域

| 役割 | モデル ID | 利用経路 | 予約・送信に対応する location | 注意事項 |
| --- | --- | --- | --- | --- |
| 粗観測・拡大確認・粗分割 | `gemini-3.8-flash` | Vertex AI（ADC） | `global`、`us`、`eu` | Lite 版・Cyber 版は設定検証で拒否されます |
| 高精度観測・区間分析 | `gemini-4-argon` | Vertex AI のみ（ADC） | `global` のみ | 日本リージョン（`asia-northeast1` 等）は提供されていません |

- Argon を使う水準（`standard` で `TAS_ARGON_FRACTION > 0`、`full`、`--mode segment`）では `TAS_LOCATION=global` が必須です。
- Flash のみで動かす場合（`--tier cheap`、または `--tier standard` かつ `TAS_ARGON_FRACTION=0`）は、`us` や `eu` の複数リージョン接続先（`aiplatform.us.rep.googleapis.com` / `aiplatform.eu.rep.googleapis.com`）を選べます。
- 費用ガード（`BudgetedGemini`）は、`STANDARD_LOCATIONS` に載っていない地域（例: `asia-northeast1`）への新規送信を認証前に停止します。事前に `--plan` 出力の `certified_for_vertex` が `true` か確認してください。

### 1.4 環境変数一覧

コマンドは `.env` ファイルを自動読み込みしません。使用する変数だけをシェルに設定するか、`--config` で TOML 設定ファイルを渡してください（優先順は 既定値 < `--config` < 環境変数 `TAS_*` < CLI 引数 です）。ひな形はリポジトリ直下の `.env.example` にあります。

| 環境変数 | 既定値 | 説明 |
| --- | --- | --- |
| `TAS_PROJECT` | （空・必須） | Vertex AI の GCP プロジェクト ID |
| `TAS_LOCATION` | `global` | Vertex AI の処理地域（Argon 使用時は `global` 固定） |
| `TAS_AUTH` | `adc` | 認証方式（`adc` または `adc-file`） |
| `TAS_FLASH_MODEL` | `gemini-3.8-flash` | Flash モデル ID |
| `TAS_ARGON_MODEL` | `gemini-4-argon` | Argon モデル ID |
| `TAS_MODE` | `tiered` | 実行モード（`tiered` または `segment`） |
| `TAS_TIER` | `standard` | `tiered` モードの水準（`cheap` / `standard` / `full`） |
| `TAS_FPS` | `2` | `tiered` モードの全編サンプリング fps（`2` または `4`） |
| `TAS_SECOND_OBSERVATION` | `true` | `tiered` モードの 2 回目観測を有効にするか |
| `TAS_SECOND_OFFSET_S` | `0.25` | 2 回目観測のフレーム時刻ずれ（`0.125` または `0.25` 秒） |
| `TAS_CHUNK_S` | `120` | `tiered` モードの担当区間長（1〜180 秒） |
| `TAS_OVERLAP_S` | `12` | `tiered` モードの前後余白（`chunk_s / 2` 未満） |
| `TAS_COARSE_RESOLUTION` | `HIGH` | 粗観測・区間分析の映像解像度（`LOW` / `MEDIUM` / `HIGH`） |
| `TAS_ZOOM_RESOLUTION` | `HIGH` | 拡大確認の映像解像度（`LOW` / `MEDIUM` / `HIGH`） |
| `TAS_COARSE_OUTPUT_TOKENS` | `16384` | `tiered` 粗観測の出力上限（`full` は最大 32,768、Flash のみは最大 65,536） |
| `TAS_ZOOM_OUTPUT_TOKENS` | `8192` | `tiered` 拡大確認の出力上限（Argon 使用時は最大 32,768） |
| `TAS_FLASH_COARSE_THINKING` | `LOW` | Flash 粗観測・粗分割の推論レベル（`LOW` / `MEDIUM` / `HIGH`） |
| `TAS_FLASH_ZOOM_THINKING` | `HIGH` | Flash 拡大確認の推論レベル（`LOW` / `MEDIUM` / `HIGH`） |
| `TAS_WORKERS` | `1` | ステージ内の処理ワーカー数（1〜8。API 予約と送信は直列ロックで保護） |
| `TAS_ARGON_FRACTION` | `0.2` | `standard` / `full` で Argon 拡大確認に回す候補窓の割合（0〜1） |
| `TAS_CHEAP_ZOOM_FRACTION` | `0.3` | `cheap` で Flash 拡大確認に回す候補窓の割合（0〜1） |
| `TAS_AUDIT_FRACTION` | `0.08` | 候補のない 10 秒区間を抜き取り確認する割合（0〜1） |
| `TAS_MIN_CONFIDENCE` | `0.7` | 採用する最小信頼度（0〜1） |
| `TAS_HAND_CROP` | `0.2,0.35,0.6,0.65` | 拡大確認の手元クロップ既定枠（`x,y,width,height` の正規化座標） |
| `TAS_SEGMENT_FLASH_FPS` | `0.125` | 区間分析の Flash 粗分割 fps（既定は 8 秒に 1 枚） |
| `TAS_SEGMENT_ARGON_FPS` | `1.0` | 区間分析の Argon 観測 fps |
| `TAS_SEGMENT_OVERLAP_S` | `30.0` | 区間分析の隣接区間の重なり合計（秒） |
| `TAS_SEGMENT_MAX_S` | `1800` | 区間分析の 1 回あたり最大入力長（重なり込み、1〜1800 秒） |
| `TAS_SEGMENT_FLASH_OUTPUT_TOKENS` | `2048` | 区間分析の Flash 出力上限（1〜65,536） |
| `TAS_SEGMENT_ARGON_OUTPUT_TOKENS` | `16384` | 区間分析の Argon 出力上限（1〜32,768） |
| `TAS_SEGMENT_ARGON_THINKING` | `MEDIUM` | 区間分析の Argon 推論レベル（`LOW` / `MEDIUM` / `HIGH`） |
| `TAS_SEGMENT_INCLUDE_HANDS` | `true` | 区間分析で左右手マイクロイベントを出力するか（`false` で主タイムラインのみ） |
| `TAS_BUDGET_JPY` | `1000` | 予算上限（円） |
| `TAS_JPY_PER_USD` | `165` | 円換算レート（1 ドルあたりの円） |
| `TAS_BUDGET_USD` | `6.5` | 予算上限（米ドル）。円換算上限と低い方を採用 |
| `TAS_PRICING_FILE` | （空） | 外部単価表 TOML のパス（同梱の Standard PayGo 単価を下限として適用） |

---

## 2. 動画の入手と準備

### 2.1 EPIC-KITCHENS-100 公式動画の入手

> **利用条件（必須確認）**
> EPIC-KITCHENS-100 のライセンスは CC BY-NC 4.0（非商用）です。社内でも研究・技術検証用途に限定し、取得した動画や評価結果を商用判断・製品学習・外部再配布に使わないでください。動画ファイルと注釈 CSV はリポジトリの外に保管してください。

1. 公式ダウンロードスクリプトを任意の作業フォルダへ取得します。
   - 配布元: [University of Bristol EPIC-KITCHENS-100](https://data.bristol.ac.uk/data/dataset/2g1n6qdydwa9u22shpxqzp0t8m)
   - ダウンローダ: [epic-kitchens/epic-kitchens-download-scripts](https://github.com/epic-kitchens/epic-kitchens-download-scripts)

```powershell
git clone https://github.com/epic-kitchens/epic-kitchens-download-scripts.git
cd epic-kitchens-download-scripts

# これまでの検証で使った P30_107 のみ取得する例（Python 標準ライブラリのみで動作）
python epic_downloader.py --videos --extension-only --specific-videos P30_107 --output-path D:\work\epic-kitchens
```

複数本まとめて取得する場合は `--specific-videos P30_107,P01_101,...` のようにカンマ区切りで指定します。ダウンロード速度が遅い場合は、公式リポジトリに記載された Academic Torrents 等の案内も参照してください。

### 2.2 公式注釈 CSV の取得と整形

1. 公式注釈リポジトリから `EPIC_100_train.csv` を取得します（これまでの検証ではコミット `ea8b40457a400c3fffa1c7f406ef3dc169cc2522` を参照しました）。
   - 配布元: [epic-kitchens/epic-kitchens-100-annotations](https://github.com/epic-kitchens/epic-kitchens-100-annotations)
2. 評価スクリプト（`tas_proto.elemental.evaluate`）が読む `start_s,end_s,label` 形式の CSV を作成します。
   - `video_id == "P30_107"` などの対象行を抽出し、`start_timestamp` / `stop_timestamp`（`HH:MM:SS.ff`）を動画先頭からの秒数へ変換します。
   - 検証 A（0〜600 秒）で使った 7 作業群の対応表は次のとおりです。ラベル定義 JSON のキー名と正解 CSV の `label` 列を一致させてください。

| 作業群（ラベル名） | 検証 A（`P30_107` 0〜600 秒）で対応付けた公式動詞（33 動詞） |
| --- | --- |
| `take`（取る） | `take`、`take-from`、`pick-up`、`remove`、`remove-from` |
| `put`（置く） | `put`、`put-in`、`put-on`、`put-inside`、`put-into`、`place`、`hang`、`distribute` |
| `rinse`（すすぐ） | `rinse` |
| `wash`（洗う・拭く） | `wash`、`scrub`、`wipe`、`apply`、`clean`、`dry` |
| `operate`（設備を操作する） | `turn-on`、`turn-off`、`open`、`close`、`adjust` |
| `empty`（中身を空ける） | `empty`、`empty-into`、`scrape-out` |
| `move`（物を動かす・扱う） | `move`、`shake`、`split`、`split-into`、`inspect` |

抜粋動画や連結動画を作った場合は、先頭・中間・末尾付近の復号画像ハッシュを元動画と照合し、時刻ずれがないことを確認してください。

### 2.3 80 分連結動画の作り方

長尺（80 分）の通し検証を行う場合は、複数の EPIC-KITCHENS-100 動画を FFmpeg で連結します。解像度・フレームレート・画素形式をそろえてから連結すると、時刻ずれやデコード失敗を防げます。

1. 各動画を同じ解像度・フレームレート（例: 1280x720、30 fps、音声なし）に統一します。
2. 合計約 80 分になるよう並べた連結リスト `concat_list.txt` を作成します。

```text
file 'normalized/P30_107.mp4'
file 'normalized/P01_101.mp4'
file 'normalized/P02_102.mp4'
```

3. FFmpeg の concat demuxer で連結します。

```powershell
ffmpeg -f concat -safe 0 -i concat_list.txt -c copy -movflags +faststart epic-kitchens-80min.mp4
```

4. 各元動画の実長（`ffprobe` で取得）を累積オフセットとして公式注釈 CSV の `start_s` / `end_s` に加算し、連結後の正解 CSV を作成します。

### 2.4 自社映像を使う場合の条件

自社映像を Vertex AI へ送信する前に、次の社内確認を完了してください。

- 国外処理の可否確認として、`gemini-4-argon` は `global` エンドポイントのみで提供されており日本国内リージョンに固定できない点を共有し、映像を国外リージョンで処理してよいか法務・情報セキュリティ・現場管理者の承認を取得します。国内処理が必須の場合は、Argon を使う構成（`standard` の Argon 拡大、`full`、`segment`）は実行せず承認が得られるまで保留します。
- 保管・閲覧権限の管理として、現場映像、中間生成クリップ（`--cache-dir` 配下）、出力タイムライン、正解 CSV はアクセス制御された社内ストレージに保管し、閲覧権限を検証関係者に限定します。個人端末や公開リポジトリへ持ち出さないでください。
- 作業ラベルと 2 人正解の整備として、厨房データ（EPIC-KITCHENS）の精度は製造工程へそのまま換算できないため、対象工程を 1 つ選び、短い手直し・遮蔽・左右同時作業の扱いを含めてラベル定義を決めます。2 人が独立して区切った正解データで人同士の一致率と確認工数を先に測ってください。

---

## 3. 実行手順

### 3.1 共通の初期設定

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:TAS_PROJECT = '<YOUR_GCP_PROJECT_ID>'
$env:TAS_LOCATION = 'global'
$env:TAS_AUTH = 'adc'

# 換算レートと予算上限を設定する（例: 1ドル170円換算で上限3,000円）
$env:TAS_JPY_PER_USD = '170'
$env:TAS_BUDGET_JPY = '3000'
$env:TAS_BUDGET_USD = '20'
```

### 3.2 各水準のコマンド例

どの水準でも、まず `--plan` を付けて送信せずに `plan.json` を出力し、`certified_for_vertex`、`max_single_reservation_jpy`、`required_budget_jpy`、`fits_budget` を確認してください。問題がなければ `--plan` を外して実行します。冒頭の一部だけ試す場合は `--limit-seconds 180` などを追加します。

#### 区間分析モード・主タイムラインのみ

検証 A で左右手マイクロイベントが出力の 64〜74% を占め `MAX_TOKENS` の原因になったため、社内検証では `--no-segment-include-hands`（または `TAS_SEGMENT_INCLUDE_HANDS=false`）と出力上限・推論レベルの明示設定を推奨します。

```powershell
$env:TAS_SEGMENT_OVERLAP_S = '30'
$env:TAS_SEGMENT_MAX_S = '330'
$env:TAS_SEGMENT_ARGON_THINKING = 'LOW'

# 1. 事前見積もり（送信なし）
python -m tas_proto.elemental 'D:\work\videos\sample_10min.mp4' `
  --labels examples/elemental-labels.json `
  --output runs/segment-main-only `
  --cache-dir runs/cache-segment `
  --mode segment `
  --no-segment-include-hands `
  --segment-flash-output-tokens 2048 `
  --segment-argon-output-tokens 10240 `
  --plan

# 2. plan.json の fits_budget が true であることを確認してから実行
python -m tas_proto.elemental 'D:\work\videos\sample_10min.mp4' `
  --labels examples/elemental-labels.json `
  --output runs/segment-main-only `
  --cache-dir runs/cache-segment `
  --mode segment `
  --no-segment-include-hands `
  --segment-flash-output-tokens 2048 `
  --segment-argon-output-tokens 10240
```

従来の左右手マイクロイベント込みで動かす場合は、`--no-segment-include-hands` を外すか `TAS_SEGMENT_INCLUDE_HANDS=true` にしてください（既定は `true`）。左右手を含める場合は 1 区間を短くする（例: `TAS_SEGMENT_MAX_S=180`）か出力上限を広げる（例: `--segment-argon-output-tokens 16384`）と打ち切りを抑えられます。

#### `cheap` 水準

Flash のみで実行する低コスト比較用の水準です。

```powershell
python -m tas_proto.elemental 'D:\work\videos\sample_4min.mp4' `
  --labels examples/elemental-labels.json `
  --output runs/tiered-cheap `
  --cache-dir runs/cache-tiered `
  --tier cheap `
  --coarse-output-tokens 12288 `
  --zoom-output-tokens 8192 `
  --plan
```

#### `standard` 水準

Flash 2 回粗観測、Flash 拡大確認、難所のみ Argon 拡大確認を行う既定水準です。

```powershell
python -m tas_proto.elemental 'D:\work\videos\sample_4min.mp4' `
  --labels examples/elemental-labels.json `
  --output runs/tiered-standard `
  --cache-dir runs/cache-tiered `
  --tier standard `
  --coarse-output-tokens 12288 `
  --zoom-output-tokens 8192 `
  --plan
```

#### `full` 水準

Flash と Argon で全編を各 1 回粗観測し、続けて拡大確認を行う水準です。

```powershell
python -m tas_proto.elemental 'D:\work\videos\sample_4min.mp4' `
  --labels examples/elemental-labels.json `
  --output runs/tiered-full `
  --cache-dir runs/cache-tiered `
  --tier full `
  --coarse-output-tokens 12288 `
  --zoom-output-tokens 8192 `
  --plan
```

### 3.3 費用ガードと予約の仕組み

送信前の予算保護（`BudgetedGemini`）は次の仕組みで動きます。

#### 送信前の実予約（1,048,576 トークン上限方式）

- `gemini-4-argon` は入出力合計の上限 1,048,576 トークンを使い、出力が指定した `maxOutputTokens` に達したときの最大額を 1 件ごとに予約します。世界共通の標準単価（入力 $4/1M、出力 $20/1M）では `((1,048,576 − maxOutputTokens) × 4 + maxOutputTokens × 20) ÷ 1,000,000` で計算します。
  - `maxOutputTokens=10,240` のとき 1 件あたり $4.358144（170 円換算で 740.88 円、190 円換算で 828.05 円）
  - `maxOutputTokens=16,384` のとき 1 件あたり $4.456448（170 円換算で 757.60 円、190 円換算で 846.73 円）
- `gemini-3.8-flash` は入力上限 1,048,576 トークンと出力上限 `maxOutputTokens` を別々に積算して予約します（`maxOutputTokens=2,048` の `global` 標準単価で $1.588224、170 円換算 270.00 円）。

#### 精算と直列ロック

- 応答が返り使用トークン（`usageMetadata`）が整合すると、予約額を実使用量ベースの推定額へ置き換えます。
- 通信中断や不正な応答で使用量を確定できない場合は予約額を残し、同じ `--cache-dir/requests.sqlite3` を使う以後の送信をすべて止めます。

#### `--plan` の各項目の読み方

- `estimated_usd` / `estimated_jpy`: 計画用の使用量試算の合計（区間分析は 1 フレーム 1,120 トークン、通常モードは高解像度 285 / その他 75 トークンの前提）
- `max_single_reservation_usd` / `max_single_reservation_jpy`: 1 件あたりの最大実予約額
- `required_budget_usd` / `required_budget_jpy`: 送信順（`send_order`）に並べたとき、先行要求の試算精算額累計に当該要求の実予約額を足した最大値
- `fits_budget`: `required_budget` が予算上限未満（`< limit`）かどうか。`false` のときは実行途中で止まる恐れがあるため、予算枠を見直すか範囲を縮めてください

#### 換算レートと予算上限の設定

- `TAS_BUDGET_JPY / TAS_JPY_PER_USD` と `TAS_BUDGET_USD` の低い方が適用されます。
- 検証時は実勢レートより安全側の換算（例: 実勢約 162〜163 円に対して 170 円または 190 円）を設定し、税・為替変動・過去の別キャッシュ分の支出は別途予算から差し引いて管理してください。
- 複数回の実行で通算予算を管理する場合は、同じ `--cache-dir` を共有します（キャッシュ再利用も有効になります）。

### 3.4 評価スクリプトの使い方と合格線の考え方

完了後の `timeline.json`（または `timeline.csv`）を正解 CSV と照合します。

```powershell
python -m tas_proto.elemental.evaluate `
  --truth 'D:\work\truth\P30_107_600s.csv' `
  --prediction runs/segment-main-only/timeline.json `
  --output runs/segment-main-only/evaluation.json
```

冒頭だけ評価したい場合は `--duration 240` のように秒数を指定します。出力 JSON には ±1 秒・±2 秒・±5 秒ごとの一致数・見落とし数・誤検出数・適合率・一致率・境界 F1、誤差中央値・95 パーセンタイル（±5 秒対応組）、作業名時間一致率、未知時間（`predicted_unknown_s`）が入ります。

#### 研究検証段階の暫定合格線

検証 A で使った暫定基準は次のとおりです。

- 応答の完結: 全要求が `STOP`、`MAX_TOKENS` 0 件、末尾 30 秒に説明のない欠落なし
- つなぎ目統合: 重複・欠落・架空境界（`unsupported_merged_transition`）各 0 件
- 未使用区間の精度目安: ±1 秒境界 F1 が 0.60 以上、作業名時間一致率が 70% 以上、未知時間が 5% 以下（あわせて見落とし件数と ±2 秒・±5 秒の F1 も確認）

#### 現場導入時の合格線の考え方

厨房映像（1 秒未満の動作や同時作業が多い）での F1 0.60 をそのまま製造現場へ当てはめず、対象工程の 2 人正解から「人同士の境界 F1」「作業名一致率」「未知区間の人手確認時間」を測ったうえで現場基準を定めてください。

---

## 4. これまでの検証結果の要約

すべて研究・検証用途の EPIC-KITCHENS-100 元動画 `P30_107`（CC BY-NC）を用い、Vertex AI `global` / ADC で実施した実測値です。金額は 1 ドル 170 円換算に統一しています（税・請求書確定額は含みません）。

| 検証 | 対象範囲・方式 | ±1 秒 F1（±2 秒 / ±5 秒） | 作業名一致率 | 未知時間 | 実費（USD / 170 円換算） | 主な結果と所見 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| パイロット 4 分 | `standard`（0〜240 秒、2 fps＋10 fps 拡大） | 0.625（0.664 / 0.704） | 65.53% | 74.775 秒 | $2.7829（473.09 円） | 33 件送信。拡大 2 件で出力上限到達。未知時間が長い |
| パイロット 4 分 | `cheap`（0〜240 秒、Flash のみ） | 0.438（0.466 / 0.502） | 67.04% | 26.000 秒 | $0.2749（46.73 円・追加分） | `standard` キャッシュ 6 件再利用＋4 件送信。見落とし 116 件 |
| パイロット中断分 | 初回中断 2 件＋未確定予約 1 件 | — | — | — | $0.6594（112.10 円相当） | 確定 $0.1521＋未確定予約 $0.5073 |
| 区間分析 3 分 | `segment`（0〜180 秒、Flash 0.125 fps / Argon 1 fps） | 0.634（0.653 / 0.673） | 72.62% | 6.000 秒 | $0.359521（61.12 円） | 1 区間完結（Flash 分割提案なし）。誤差中央値 0.280 秒、見落とし 70 件 |
| 検証 A 10 分（公式） | `segment`（0〜600 秒、後半 6 分 240〜600 秒を公式採点） | 0.463（0.553 / 0.566） | 69.06% | 60.000 秒（16.67%） | $1.134270（192.83 円） | 不合格。Flash は 304.0 秒を自律提案したが、Argon 1 区間目が `MAX_TOKENS` で破棄 |
| 検証 A（参考・2 区間目単独） | 289〜600 秒（311 秒） | 0.548（0.656 / 0.672） | 81.22% | 11.000 秒（3.54%） | — | 出力 10,166 / 10,240 トークンで辛うじて完結。作業名・未知は合格線超え |
| 検証 A（参考・オフライン診断） | 破棄された 1 区間目 `main` を取り出して統合（後半 6 分） | 0.571（0.661 / 0.673） | 79.68% | 13.000 秒（3.61%） | — | 重なり 289〜319 秒で重複・欠落・架空境界各 0 件、食い違い 2 秒のみ |

実費累計（未確定予約込み）は **$5.211090**（170 円換算で **885.89 円**）です。内訳はパイロットと区間分析 3 分が $4.076821（693.06 円）、検証 A が $1.134270（192.83 円）です。

### 検証 A の不合格理由と診断結果

1. Flash（75 枚）は洗い物から食材準備へ切り替わる 304.0 秒を自律提案し、強制分割なしで 2 区間（0〜319 秒、289〜600 秒）に分けられました。
2. Argon 1 区間目が出力上限 10,240 トークンに達して `MAX_TOKENS` で打ち切られ、応答全体が破棄されたため 0〜289 秒が未知になりました。
3. 生テキストの文字数内訳を実測したところ、左右手マイクロイベント（`left`・`right`）が出力の 64〜74% を占めており、主タイムライン `main` 自体は 26〜36%（約 2,700〜3,700 トークン相当）に収まっていました。この診断に基づき、今回 `--no-segment-include-hands`（`TAS_SEGMENT_INCLUDE_HANDS=false`）を追加しました。
4. 検証 B（冒頭 3 分・出力短縮比較）は、個人予算残額 707.17 円が Argon 1 件の実予約 740.88 円を下回ったため見送りました。

---

## 5. 既知の制約

### 1 fps での境界精度の限界

検証 A の後半 6 分では 1 秒未満の短い動作（19 区間）や同時作業（50 区間）が多く、出力打ち切りを除いたオフライン診断でも ±1 秒 F1 は 0.571（2 区間目単独 0.548）にとどまりました（±2 秒では 0.656〜0.661）。短い動作の境界精度が必要な工程では、`TAS_SEGMENT_ARGON_FPS=2` との比較や現場基準の再設計が必要です。

### 出力打ち切り対策

左右手マイクロイベントを有効にしたまま 5 分超の密な映像を 1 区間で読むと、10,240 トークン上限に到達する恐れがあります。区間分析では `--no-segment-include-hands` で主タイムラインに絞るか、区間上限（`TAS_SEGMENT_MAX_S`）を短くするか、出力上限（`--segment-argon-output-tokens`）を引き上げてください。なお、出力上限を上げると 1 件あたりの予約額も増えます。

### 80 分コストと Batch 待ち行列

検証 A の実測単価を 80 分（重なり 30 秒・16 区間）へ引き延ばした推測では、オンライン標準単価は左右手ありで約 $9.07（170 円換算 約 1,543 円）、主タイムライン中心（出力 70% 減）でも約 $6.79（約 1,154 円）となり、入力トークン費が大半を占めます。80 分で 1,000 円以内を狙うには Batch 料金（半額前提で主タイムライン中心 約 $3.39＝約 577 円の推測）や解像度・fps の見直しが必要です。ただし現行コマンドはオンライン推論向けであり、Vertex AI の Batch 推論には翌朝までの完了保証がない点（待ち行列による遅延リスク）にも注意してください。

### 国内処理条件

`gemini-4-argon` は Vertex AI の `global` のみ提供されており、日本国内リージョンへ限定できません。国内処理が必須の社内映像には Argon 構成を使えません。

### 未確認事項

両区間が完結した状態での実映像つなぎ目統合（実送信）、80〜120 分通しの完走と費用、製造現場の映像と 2 人正解での精度、Batch 推論の適用可否と所要時間、クラウド請求書の確定額は社内環境での検証項目として残っています。

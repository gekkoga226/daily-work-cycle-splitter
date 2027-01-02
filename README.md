# daily-work-cycle-splitter — 1日分の工場動画をサイクル作業に分割するリポジトリ

1日分の固定カメラ動画（分割 MP4）を繰り返し作業サイクルごとに分割します。動画を時刻で索引化し、YOLOX-m COCO と RTMPose-m Body7 で人物ごとの骨格を抽出します。`tas-state` はこの骨格から席ごとの主作業者と姿勢の時系列を生成します。

初回セットアップから画面操作までの手順は [Windows 操作マニュアル](docs/setup-and-operation-manual.html) を参照してください。

1サイクルの動画を要素作業に分ける方法は [Geminiによる要素作業の区分](#geminiによる要素作業の区分) および [社内引き継ぎ書](docs/corporate-handover.md) を参照してください。

---

## 重要: ライセンス・利用範囲の制約（必ず確認）

> **【ローカル検証限定】RTMPose-m Body7 重み**
>
> - 本パッケージの骨格推定重み（`rtmpose_m_body7_256x192.onnx` / OpenMMLab 公式 `rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip`）は、複合データセット（Body7: AI Challenger / MS COCO / CrowdPose / MPII / sub-JHMDB / Halpe / PoseTrack18）で学習されており、非商用条件の混在リスクがあります。
> - **ローカル環境での技術検証のみに限定して使用してください。**
> - 本番運用や再配布には、その用途で利用できるモデルを選び、利用条件を確認してください。

---

## 1. Windows PC の前提要件

| 項目 | 要件・推奨 | 確認コマンド |
|---|---|---|
| OS | Windows 11 64-bit (x86_64) | `winver` |
| GPU / NVIDIA ドライバ | NVIDIA GPU（例: RTX 5080 / RTX 3060）かつ **CUDA 13.0 以上対応ドライバ**（`nvidia-smi` 表示の `CUDA Version >= 13.0`）。システム側への CUDA Toolkit 別途導入は不要（venv 内の `nvidia-*` ホイールから読み込み）。 | `nvidia-smi` |
| パッケージマネージャ | `uv`（開発確認版: `0.11.8`。Python 3.12.13 も自動取得可能） | `uv --version` |
| 動画ツール | `ffmpeg` および `ffprobe` が PATH に通っていること（libx264 / lavfi 対応） | `ffmpeg -version` |
| ディスク空き容量 | 展開先ドライブに **4 GB 以上** の空き推奨（仮想環境＋CUDA/cuDNN ホイール＋uv キャッシュ＋モデル重み約 150 MB）。C ドライブ圧迫を防ぐため、空き容量の大きいドライブ（D ドライブ等）への展開を推奨。 | — |
| ネットワーク | 初回セットアップ時のみ PyPI・GitHub Releases・OpenMMLab 公式配布元への HTTPS 通信が必要 | — |

> **RTX 5080（Blackwell / sm_120）での補足**
> - `onnxruntime-gpu[cuda,cudnn]==1.30.0` は CUDA 13.0 / cuDNN 9.x ビルドであり、RTX 50 シリーズ対応の最新 NVIDIA Windows ドライバと整合します。
> - RTX 5080 実機での動作は未検証です。初回実行時は、下記スモークテストで両モデルの `CUDAExecutionProvider` が有効であることを確認してください。

---

## 2. クローンとセットアップ

PowerShell でリポジトリをクローンし、`setup.ps1` を実行します。

```powershell
git clone https://github.com/gekkoga226/daily-work-cycle-splitter.git
cd daily-work-cycle-splitter
.\setup.ps1
```

スクリプトの実行ポリシーで起動できない場合は、操作マニュアルのセットアップ手順を参照してください。

`setup.ps1` は自動的に以下を順番に実行します。

1. `uv` / `ffmpeg` / `ffprobe` / `nvidia-smi` の存在とバージョンを確認
2. `UV_CACHE_DIR` / `UV_PYTHON_INSTALL_DIR` / `PIP_CACHE_DIR` / `XDG_CACHE_HOME` / `TEMP` / `TMP` をすべて展開先配下の `.cache\` に固定（C ドライブ消費を抑制）
3. `uv sync --frozen` で `uv.lock` 固定版の仮想環境 `.venv\` を構築
4. `scripts/fetch_models.py` で公式配布元から ONNX モデル重み 2 本を取得し SHA256 照合（既にハッシュ一致のファイルがある場合は再取得せずスキップ）
5. `scripts/smoke_test.py` で GPU 環境・プロバイダ・10 秒ダミー動画の検出＋骨格通しパイプラインを実行し合否を判定

### オプション指定の例

```powershell
# 仮想環境やモデル保存先を指定する場合
.\setup.ps1 -VenvDir D:\envs\tas-venv -ModelsDir D:\models

# モデル取得をスキップしてスモークテストだけ再実行する場合
.\.venv\Scripts\python.exe .\scripts\smoke_test.py

# 既存モデル重みの SHA256 整合性だけ検証する場合
.\.venv\Scripts\python.exe .\scripts\fetch_models.py --verify-only
```

---

## 3. スモークテスト合否の見方

`scripts/smoke_test.py` は次の 6 項目を自動検査し、すべて `[PASS]` のときに末尾へ **`SMOKE TEST: PASS`**（終了コード `0`）を出力します。

| チェック項目 | 合格条件 | 失敗（`[FAIL]`）時の主な原因と対処 |
|---|---|---|
| `NVIDIA GPU / Driver` | `nvidia-smi` が成功し GPU を検出、かつ CUDA UMD が 13.0 以上 | NVIDIA ドライバ未導入または旧版。最新の NVIDIA Windows ドライバへ更新する。 |
| `Package Hygiene` | `onnxruntime-gpu` / `rtmlib` / `opencv-python-headless` / `supervision` が存在し、CPU 版 `onnxruntime`・GUI 版 `opencv-python`・禁止パッケージ（`torch` / `ultralytics` / `boxmot`）が存在しない | 手動 `pip install` 等で依存が壊れた可能性。`.venv` を削除して `uv sync --frozen` で作り直す。 |
| `FFmpeg / FFprobe` | `ffmpeg` / `ffprobe` が実行可能 | FFmpeg を導入して PATH に通す。 |
| `Model Weights (Manifest SHA256)` | `models/manifest.json` 記載の 2 ファイルが存在し、サイズ・SHA256 が完全一致 | `scripts/fetch_models.py` を実行してモデルを取得・再検証する。 |
| `ONNX Runtime CUDA EP` | `ort.preload_dlls(directory="")` 実行後、検出・骨格セッション双方のアクティブプロバイダ先頭が `CUDAExecutionProvider` であり、CPU へ暗黙フォールバックしていない | 最も多い原因はドライバの CUDA 13.0 非対応、または venv 内 `nvidia-*` DLL の欠損。ドライバ版と `uv sync --frozen` 状態を確認する。 |
| `E2E Pipeline (10s Dummy Video)` | 1920x1080 / 30fps / 10 秒（300 フレーム、人なしテストパターン）で YOLOX-m ＋ RTMPose-m が最後まで完走し、骨格出力形状 `(N, 17, 2)`・`(N, 17)` が正常 | FFmpeg による `libx264` エンコード失敗、VRAM 不足、モデル入出力不整合など。出力されたエラー原文と Hint を確認する。 |

> スモークテストでは、人が映っていない 10 秒のダミー動画を使ってパイプラインと GPU 実行を確認します。骨格推定の精度を測るには、人物が映った動画を別途用意してください。

---

## 4. `uv` ロック化と `rtmlib==0.0.16` 依存競合の解決方法

`rtmlib==0.0.16` の PyPI メタデータは、実行環境によらず以下を直接依存に要求します。

- `onnxruntime`（CPU 専用版 → `onnxruntime-gpu` とファイル競合し GPU 実行が壊れる）
- `opencv-python` / `opencv-contrib-python`（GUI 版 → `opencv-python-headless` と競合する）

通常の `uv sync` ではこれらが同時に解決・導入されてしまいます。本パッケージでは `pyproject.toml` の `[tool.uv]` セクションに **`exclude-dependencies`** を設定することで解決しています。

```toml
[tool.uv]
environments = [
    "sys_platform == 'win32' and platform_machine == 'AMD64'",
    "sys_platform == 'linux' and platform_machine == 'x86_64'",
]
exclude-dependencies = [
    "onnxruntime",
    "opencv-python",
    "opencv-contrib-python",
]
```

この設定により以下を両立しています。

1. `uv lock` の時点で CPU 版 `onnxruntime`、GUI 版 `opencv-python`、`opencv-contrib-python` がロックグラフから完全に除外される。
2. どの PC でも `uv sync --frozen` 1 コマンドだけで `onnxruntime-gpu[cuda,cudnn]==1.30.0` と `opencv-python-headless==5.1.0.95` を含む 47 パッケージが完全再現され、手動 `--no-deps` 操作が不要になる。
3. `uv.lock` には Windows (`win32 / AMD64`) と Linux (`linux / x86_64`) 向けのホイール情報が含まれる。

導入後に CPU 版 `onnxruntime` が混入していないことは次で確認できます（`onnxruntime-gpu` のみ表示され、`onnxruntime` 単独が出ないこと）。

```powershell
uv pip list --python .\.venv\Scripts\python.exe | Select-String -Pattern "onnxruntime|opencv|rtmlib|supervision"
```

---

## 5. フォルダ構成

主な追跡ファイルと、セットアップ後に生成されるファイル・フォルダは次のとおりです。括弧内はセットアップ後に生成されます。

```text
daily-work-cycle-splitter/
├── .python-version          # Python 3.12 指定
├── pyproject.toml           # 固定版依存定義 + [tool.uv] exclude-dependencies
├── uv.lock                  # 47 依存パッケージ完全ロック（Win64 / Linux64）
├── setup.ps1                # Windows セットアップ（BOM付きUTF-8）
├── README.md                # 本書
├── docs/                    # Windows セットアップ・操作マニュアル
├── models/
│   ├── manifest.json        # モデルURL・サイズ・SHA256・ライセンス注意マニフェスト
│   ├── (yolox_m_coco.onnx)           # setup.ps1 / fetch_models.py で取得
│   └── (rtmpose_m_body7_256x192.onnx) # setup.ps1 / fetch_models.py で取得
├── scripts/
│   ├── fetch_models.py      # マニフェスト基準のモデル取得・SHA256照合
│   └── smoke_test.py        # GPU / EP / 10秒ダミー動画 E2E スモークテスト
├── src/                     # CLI とローカル Web UI
├── tests/                   # 自動テスト
├── (.venv/)                 # setup.ps1 が作成する仮想環境
└── (.cache/)                # setup.ps1 が作成するキャッシュと一時領域
```

---

## 6. GPU 実行と人物追跡の実装

1. **`onnxruntime.preload_dlls(directory="")` の必須呼び出し**:
   - `onnxruntime-gpu==1.30.0`（CUDA 13.0 / cuDNN 9.x）は、仮想環境内の `nvidia-*` ホイールから DLL を読み込むため、`rtmlib` や `InferenceSession` を初期化する前に必ず `import onnxruntime as ort; ort.preload_dlls(directory="")` を実行してください。呼ばないと `cublasLt64_13.dll` 解決に失敗し、静かに `CPUExecutionProvider` へフォールバックします。
2. `tas-extract` は YOLOX の COCO クラス 0（人物）の検出スコアを保持して追跡に渡します。追跡は NumPy と SciPy を使った ByteTrack 方式の二段階マッチングです。

## 7. 動画索引化・骨格抽出の CLI

セットアップ後、展開先で次を実行します。モデルは既定で作業ディレクトリの `models` を参照します。

```powershell
$env:TAS_CACHE_DIR = Join-Path $PWD '.cache'
.\.venv\Scripts\tas-ingest.exe .\data\raw --output .\runs\sample\timeline.json
.\.venv\Scripts\tas-extract.exe .\runs\sample\timeline.json --models-dir .\models --output .\runs\sample\tracks_pose.parquet
.\.venv\Scripts\zone_editor.exe init .\zones.json --camera-id cam01 --resolution 1920 1080
.\.venv\Scripts\zone_editor.exe validate .\zones.json
```

- `tas-ingest` はフォルダ内の MP4 をファイル名順に読みます。撮影順が異なる場合は各ファイルを撮影順に列挙してください。パスは索引ファイルの位置を基準に記録します。
- `segments[i].pts[frame_idx] × time_base` は映像ストリームの表示時刻（秒）です。統一時刻へ変換するには先頭 PTS を引いてから time_base を掛け、start_sec を足します。`samples` は `[グリッド番号, 元フレーム番号]` の配列で、Parquet の timeline_sec はグリッド番号 ÷ fps です。最近傍が同距離なら先のフレームを選びます。
- 作成時刻は録画開始時刻と仮定します。正の録画空白は `recording_gap` に記録し、その期間はサンプルを作りません。時刻欠落または重複時は警告を出し、指定順で連続とみなします。
- 間引きは既定 2 fps。索引作成時の `--fps` を抽出が引き継ぎます。抽出時にも `--fps 1` などで再指定できます。出力と `TAS_CACHE_DIR` は同一ドライブに置いてください。
- `zone_editor init` でひな形を生成し、各ゾーンの `polygon_norm` に画像左上を原点とする `[x / 幅, y / 高さ]` の頂点を外周順に入力します。複数ゾーンでは各 zone_id を一意にします。編集後に validate を実行してください。

## 8. 席の状態列と合成データ

セットアップ先の PowerShell で実行します。出力は対象席ごとにサンプル時刻あたり 1 行です。複数の `workstation` がある場合は `--seat-zone-id` で対象を指定し、席ごとに出力先を変えてください。

```powershell
$env:TAS_CACHE_DIR = Join-Path $PWD '.cache'
.\.venv\Scripts\tas-state.exe .\runs\sample\tracks_pose.parquet .\zones.json --timeline .\runs\sample\timeline.json --output .\runs\sample\seat_states.parquet

.\.venv\Scripts\python.exe -m tas_proto.synth_generator .\runs\synth --minutes 5 --cycles 2 --seed 20261221 --events crossing helper handover occlusion interruption speed
.\.venv\Scripts\tas-state.exe .\runs\synth\tracks_pose.parquet .\runs\synth\zones.json --output .\runs\synth\seat_states.parquet
```

新しく抽出した骨格には実際の抽出 fps と各録画区間の開始・終了秒を Parquet メタデータ `tas.grid` に保存します。この形式では骨格とゾーンの 2 ファイルで、終端の無検出や録画空白まで復元できます。従来の骨格には `--timeline` を渡し、抽出時に fps を上書きした場合は同じ `--fps` を指定してください。両方を省略した旧形式では 2 fps で 0 秒から最終検出時刻までを出力します。空の旧形式は索引なしでは 0 行です。

| 列・メタデータ | 読み方 |
|---|---|
| `timeline_sec`, `seat_zone_id`, `primary_track_id` | 時刻と席が行のキー。ID は当該席の追跡 ID。遮蔽の猶予中は直前の ID を保持し、確定前と空席では null。 |
| `occupancy_state`, `worker_handover` | occupied・empty・occluded・handover。ID 交代を確定した最初の 1 行にフラグを立てる。empty には最初の滞在確認待ちを含む。 |
| `active_zone_id`, `zone_onehot` | 現在位置と、直近 2 秒の各ゾーン・空席・遮蔽の滞在比率。配列の順序はスキーマメタデータ `tas.zone_order` の JSON を参照。 |
| `sub_workers_count` | 対象台で滞在を確認した補助者数。録画空白など主作業者を決められない遮蔽では null。 |
| `pose_features`, `valid_pose_ratio` | 肩中心基準の左右手首・肘の相対座標、左右手首速度（正規化距離/秒）、両手間距離、腕上げ、画像面で鉛直から測った体幹角（rad）。有効割合は COCO 17 関節のうち信頼度 0.5 以上の割合。 |
| `wrist_xy`, `wrist_track_id` | 固定カメラ上の左・右手首の x, y（両軸とも画像高を単位とする）と追跡 ID。席確定待ちの行は単独の追跡 ID が連続して主作業者に確定した場合に照合で利用する。 |
| `pose_missing`, `recording_gap` | 利用できる姿勢特徴がない行と録画空白のマスク。部分欠損は個々の特徴が null。照合では欠損次元を除外する。 |

合成器の `--minutes` は 5・30・120 分から選べます。`--events` を省略すると通常サイクルです。速度変化は前半 0.7 倍・後半 1.5 倍、中断は中央で 12 秒間動作を停止します。指定ディレクトリの `truth.json` に半開区間のサイクル境界と注入イベントの時刻（秒、0.1 秒単位）を保存します。handover の区間は両者が並ぶ期間で、区間終端が交代時刻です。

## 9. 見本照合・境界精緻化・候補出力スキーマ

`tas-match` は席の状態列と見本定義（または手本バンク）を照合して粗候補 `candidates_coarse.json` を出力します。900 秒未満の見本では、同一カメラ・単一ゾーンで手首の動きが観測でき、ランドマーク指定がない場合に手首軌跡（`wrist_trajectory`）を使います。その他の短い見本は部分系列 DTW、900 秒以上は階層ランドマーク DP で照合します。旧形式の席状態で手首軌跡を利用するには、手本側・照合先とも既存の骨格から `tas-state` を再実行します。

`tas-refine` は各候補の開始・終了境界の前後を高 fps（5〜10 fps）で再解析し、`candidates.json` と Excel 確認用の `candidates.csv`（UTF-8 BOM 付き）を出力します。

```powershell
$env:TAS_CACHE_DIR = Join-Path $PWD '.cache'
# 1. 見本照合（粗候補生成）
.\.venv\Scripts\tas-match.exe .\runs\sample\seat_states.parquet .\data\annotations\template.json --output .\runs\sample\candidates_coarse.json

# 2a. 境界精緻化（元動画＋タイムライン索引から境界前後のみ 5〜10 fps 再デコード）
.\.venv\Scripts\tas-refine.exe .\runs\sample\candidates_coarse.json --timeline .\runs\sample\timeline.json --zones .\zones.json --models-dir .\models --fps 10 --radius 12 --output .\runs\sample\candidates.json

# 2b. 境界精緻化（5〜10 fps の細密状態列 Parquet を直接使う場合。合成データ検証向け）
.\.venv\Scripts\tas-refine.exe .\runs\synth\candidates_coarse.json --fine-states .\runs\synth\seat_states_fine.parquet --fps 5 --output .\runs\synth\candidates.json

# 3. 確認済み候補を手本バンクへ追記（正例 / 負例。微調整時刻は --start-sec / --end-sec で上書き可）
.\.venv\Scripts\tas-bank-add.exe .\runs\sample\candidates.json CYC-001 --id cycle_pos_02 --label positive --bank .\data\annotations\template_bank.json
.\.venv\Scripts\tas-bank-add.exe .\runs\sample\candidates.json CYC-004 --id other_task_01 --label negative --bank .\data\annotations\template_bank.json
```

- `tas-bank-add` が生成する `template_bank.json` は `{"schema_version": "1.0", "templates": [...]}` 形式です。各要素は `template.json` スキーマに `label`（`"positive"` / `"negative"`）および出力ファイル基準の相対パス `states_path`（任意で `fine_states_path` / `timeline_path` / `zones_path`）を持ち、`tas-match` / `tas-refine` にそのまま渡せます。負例（`negative`）と tIoU ≥ 0.5 で重なる正例候補は信頼度が減点され、フラグ `negative_overlap` が付きます。
- 候補の重複除去（Temporal NMS）は tIoU ≥ 0.3 で信頼度上位を採用します。信頼度 0.50 未満は候補から除外され、0.80 以上が `auto_ok`、0.50 以上 0.80 未満が `review` に分類されます。

### 候補出力スキーマ（`candidates_coarse.json` / `candidates.json` / `candidates.csv`）

htmx + FastAPI UI で扱う候補データの入出力は、`tas_proto.schemas.candidates()` で検証します。

#### トップレベル JSON フィールド

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `schema_version` | `string` | 必須 | 固定値 `"1.0"`。 |
| `stage` | `string` | 必須 | `"coarse"`（`tas-match` 出力）または `"refined"`（`tas-refine` 出力）。 |
| `run_id` | `string` | 必須 | 実行識別子（既定は `seat_states.parquet` 親ディレクトリ名、`--run-id` で上書き可）。 |
| `seat_zone_id` | `string` | 必須 | 対象席ゾーン ID。 |
| `states_path` | `string` | 必須 | 候補 JSON の親ディレクトリを基準とした `seat_states.parquet` への POSIX 相対パス。 |
| `template_path` | `string` | 必須 | 候補 JSON の親ディレクトリを基準とした見本定義または手本バンクへの POSIX 相対パス。 |
| `candidates` | `array<object>` | 必須 | 開始時刻昇順の候補配列（0 件の場合は `[]`）。 |

#### `candidates[]` 各要素のフィールド

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `cycle_id` | `string` | 必須 | 実行内で一意の候補 ID（例: `"CYC-001"`）。`tas-refine` 後も同一 ID を保持する。 |
| `template_id` | `string` | 必須 | 一致した正例見本（またはバンク内エントリ）の ID。 |
| `start_sec`, `end_sec` | `number` | 必須 | 候補区間の開始・終了時刻（統一タイムライン秒、小数点以下最大 6 桁、`0 <= start_sec < end_sec`）。 |
| `duration_sec` | `number` | 必須 | 所要時間（秒、`end_sec - start_sec`）。 |
| `start_hms`, `end_hms` | `string` | 必須 | 表示用の時分秒文字列（`"HH:MM:SS.d"`、0.1 秒丸め）。 |
| `confidence` | `number` | 必須 | 手首軌跡では手本の平均位置からの変動に対する二乗誤差の改善率を手ごとに計算して平均する。DTW・ランドマーク DP では類似度 0.55・アンカー余白 0.25・尺妥当性 0.10・姿勢品質 0.10 を重みとする。負例重なり時は減点。 |
| `triage_level` | `string` | 必須 | `"auto_ok"`（`confidence >= 0.80`）または `"review"`（`0.50 <= confidence < 0.80`）。 |
| `coarse_start_sec`, `coarse_end_sec` | `number` | `stage=="refined"` で必須 | 精緻化前（`tas-match` 時点）の開始・終了時刻（秒）。UI での補正幅表示に使用する。 |
| `boundary_refined` | `boolean` | 必須 | 開始・終了の両境界が高 fps 再解析で確定できた場合 `true`。`stage=="coarse"` や片側未解決時は `false`。 |
| `start_margin_score`, `end_margin_score` | `number` | 必須 | 手首軌跡では前半・後半の適合度、DTW・ランドマーク DP では開始・終了アンカーの一致度（`0.0〜1.0`）。精緻化した境界は高 fps 照合スコア（`1 - best_cost`）へ更新される。 |
| `flags` | `array<string>` | 必須 | 注意フラグ配列。現仕様の値: `"worker_handover"`（区間内で作業者交代あり）、`"negative_overlap"`（負例と重複）、`"start_unresolved"` / `"end_unresolved"`（高 fps 精緻化で境界未確定のため粗境界を維持）。 |
| `evidence` | `object` | 必須 | 照合根拠オブジェクト（下表参照）。 |

#### `candidates[].evidence` オブジェクト

| フィールド | 型 | 説明 |
|---|---|---|
| `method` | `string` | `"wrist_trajectory"` または `"subsequence_dtw"`（見本 < 900 秒）、`"landmark_dp"`（見本 ≥ 900 秒）。 |
| `wrist_rms` | `array<number>` | 手首軌跡方式の左・右手首の RMS 変位。使用しない手は 0。この方式ではランドマーク数・DTW 距離は `null`、`path` は空配列。 |
| `matched_landmarks` | `integer \| null` | `landmark_dp` で一致したアンカー・ランドマーク総数（開始・終了含む）。`subsequence_dtw` では `null`。 |
| `total_landmarks` | `integer \| null` | `landmark_dp` の全アンカー・ランドマーク数。`subsequence_dtw` では `null`。 |
| `dtw_distance_norm` | `number \| null` | `subsequence_dtw` の正規化距離（0 以上）。`landmark_dp` では `null`。 |
| `pose_quality` | `number` | 候補区間内の平均有効関節割合（`0.0〜1.0`）。 |
| `occluded_ratio` | `number` | 候補区間内の遮蔽・欠損行比率（`0.0〜1.0`）。 |
| `path` | `array<object>` | 一致経路の代表点配列。各要素は `{"id": string, "offset_sec": number, "timeline_sec": number}`。 |

#### `candidates.csv`（`tas-refine` 同時出力）

UTF-8（BOM 付き）で出力し、列順は `cycle_id`, `template_id`, `start_sec`, `end_sec`, `duration_sec`, `start_hms`, `end_hms`, `confidence`, `triage_level`, `coarse_start_sec`, `coarse_end_sec`, `boundary_refined`, `start_margin_score`, `end_margin_score`, `flags`（JSON 配列文字列）に固定します。

## 10. ローカル Web UI（htmx + FastAPI）

ローカルWeb UIで、動画登録・処理実行、ゾーン描画、手本指定、候補レビュー、出力・精度集計の5画面を操作できます。htmxは同梱済みで、外部CDN・外部フォントは使いません（オフライン動作）。

```powershell
# セットアップ後（setup.ps1 実行済み）に起動
uv run tas-ui
# ブラウザで表示された localhost のURLを開く
```

- 合成データのデモ工程が同梱されており、起動直後に候補レビュー画面を試せます。
- 候補レビューでは境界前後フレームの確認、OK/NG判定、境界時刻の微調整、手本バンクへの追加ができます。
- 精度集計は正解CSVと候補を照合し、Recall・誤検出数・境界誤差（中央値・@1s・P95）を表示します。
- UI は localhost 専用で、認証機能はありません。

## Geminiによる要素作業の区分

1サイクル分の動画を渡すと、作業の切り替わりを検出し、各区間に作業名を付けます。手や物の観測にはGeminiを使います。FFmpegは音声を外し、画像を等間隔に取り出して番号を付けます。

社内環境でのセットアップ、EPIC-KITCHENS-100 動画と正解 CSV の準備、各水準の実行例、これまでの検証結果と制約は [社内引き継ぎ書](docs/corporate-handover.md) にまとめています。

対応するモデルと接続先では、送信するたびに公式のトークン上限から費用を予約します。上限を確認できない場合や、これまでの使用額と予約額の合計が予算に達する場合は認証前に止めます。`--plan` で映像を送らずに見積もれます。

### 準備

1. Python 3.12とFFmpegを用意します。FFmpegは `ffprobe` と `drawtext` フィルターを含むものを使ってください。このコマンドの実行にGPUは不要です。
2. `examples/elemental-labels.json` をコピーし、工程に合わせて作業名と開始条件を書きます。`unknown`（未知）、`waiting`（待機）、`walking`（歩行）、`rework`（手直し）は残してください。モデルはこのファイルの作業名から選びます。
3. PowerShellで作業フォルダを開き、次の環境変数を設定します。`.env.example` にその他の設定名が載っています。

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
```

### 見積もりと実行

最初に `--plan` を付けて、映像を送らずに見積もります。次は先頭60秒を試す例です。`--limit-seconds` を外すと全編になります。

```powershell
python -m tas_proto.elemental 'D:\videos\cycle.mp4' `
  --labels examples/elemental-labels.json --output runs/elemental-standard `
  --tier standard --limit-seconds 60 --plan
```

`runs/elemental-standard/plan.json` で見積もりを確認できます。既定の `runs/elemental-cache` には画像と応答が保存され、設定と素材が同じ要求を再利用します。映像、ラベルの正解CSV、実行結果、認証情報は公開リポジトリに置かないでください。

### 観測の設定

| 水準 | 全編の観測 | 候補の見直し |
| --- | --- | --- |
| `cheap` | Flashで1回 | 難しい候補を優先し、候補窓の最大約3割をFlashで確認 |
| `standard`（既定） | Flashで2回 | Flashで全件を確認し、判定が難しい窓を優先してArgonでも見直す |
| `full` | FlashとArgonで各1回 | `standard` と同様 |

全編は既定で毎秒2枚です。`TAS_FPS=4` で毎秒4枚にできます。120秒ごとの担当区間に前後12秒を足します。2回目は区間の切れ目と画像を取る時刻をずらします。画像のずれは既定で0.25秒で、`TAS_SECOND_OFFSET_S=0.125` に変更できます。`TAS_SECOND_OBSERVATION=false` で、`standard` は1回になり、`full` は両モデルで同じ時刻の画像を見ます。

見直し窓は最大10秒です。毎秒10枚で全景と手元の拡大を同時に見ます。近い候補は同じ窓に入れ、切り替わりは個別に記録します。候補がなかった10秒区間も一部を見直します。抜き取る割合は `TAS_AUDIT_FRACTION` で指定でき、既定は0.08です。0にすると抜き取りを止めます。

Argonで見直す上限は、候補を含む窓の総数に既定の20%を掛け、端数を切り上げて求めます。候補のない抜き取り窓は分母から外します。例えば候補を含む窓が11件なら、上限は3件です。

Flashは `gemini-3.8-flash`、Argonは `gemini-4-argon` です。既定はVertex AIの `global` とADCです。新規送信を予約できる接続先はFlashが `global`、`us`、`eu`、Argonが `global` です。モデルIDを `TAS_FLASH_MODEL` や `TAS_ARGON_MODEL` で変更する場合は、そのモデルの単価と上限の根拠が必要です。国内処理が必須の映像を扱うときは、管理者と処理先を確認してください。 [Flashの提供地域](https://docs.cloud.google.com/gemini/platform/models/gemini/3-8-flash)・[Argonの提供地域](https://docs.cloud.google.com/gemini/platform/models/gemini/4-argon)

`--config` でTOML設定を渡せます。キーは環境変数名から `TAS_` を外し、小文字にした名前です。環境変数、`--tier` の順にファイルの設定を上書きします。例えば `chunk_s = 60` で1回に見る範囲を短くできます。

#### 区間分析モード

`--mode segment` ではFlashが粗くサンプリングした映像から分割時刻を提案し、Argonが各区間の作業名と開始・終了を記録します。主タイムラインと手の記録にはArgonの観測を使い、主タイムラインの空白は `unknown` で埋めます。実行にはVertex AIの `global` が必要です。

```powershell
python -m tas_proto.elemental 'D:\videos\cycle.mp4' `
  --labels examples/elemental-labels.json --output runs/elemental-segment `
  --mode segment --limit-seconds 180 --plan
```

| 設定 | 既定値 |
| --- | --- |
| `TAS_SEGMENT_FLASH_FPS` | 0.125 fps（8秒に1枚） |
| `TAS_SEGMENT_ARGON_FPS` | 1 fps |
| `TAS_SEGMENT_OVERLAP_S` | 30秒（隣接する入力の重なり全体） |
| `TAS_SEGMENT_MAX_S` | 1,800秒（重なりを含む1回の入力上限） |
| `TAS_SEGMENT_FLASH_OUTPUT_TOKENS` | 2,048トークン（`--segment-flash-output-tokens` でも指定可） |
| `TAS_SEGMENT_ARGON_OUTPUT_TOKENS` | 16,384トークン（`--segment-argon-output-tokens` でも指定可） |
| `TAS_SEGMENT_ARGON_THINKING` | `MEDIUM`（`LOW` / `MEDIUM` / `HIGH`） |
| `TAS_SEGMENT_INCLUDE_HANDS` | `true`（`false` または `--no-segment-include-hands` で主タイムラインのみ出力） |

`TAS_SEGMENT_INCLUDE_HANDS=false`（または `--no-segment-include-hands`）を指定すると、左右の手のマイクロイベントを省略し、主タイムライン（`main`）のみを出力する指示と応答スキーマへ切り替わります。出力上限に達して応答が途中で切れるのを防ぐ対策として使えます。通常モード（`--mode tiered`）の出力上限も `TAS_COARSE_OUTPUT_TOKENS`（`--coarse-output-tokens`）と `TAS_ZOOM_OUTPUT_TOKENS`（`--zoom-output-tokens`）で設定できます。

主な作業と左右の手をそれぞれ照合します。切り替わり前後の作業名が一致し、1フレーム以内に対応する切り替わりが一つずつあれば、秒への丸め誤差を考慮して同じ時刻にそろえます。観測が重なる範囲では、採用する観測が切り替わって生じた作業名の変化も確かめます。両方の観測が一致した区間は残し、作業名が食い違う区間や、どちらの観測にも裏付けがない境界の周囲は `unknown` にします。手の観測がない時間や左右手を省略した設定では手の記録を作りません。

確認用の出力は、分割候補を記録する `flash_splits.json`、Argonの観測を記録する `argon_segments.json`、要確認箇所を記録する `segment_anomalies.json` です。要確認の理由と時刻を残し、手の記録には `hand` で左右を示します。Flashの分割時刻の近くでArgonが切り替わりを検出できなかった箇所も記録します。

`plan.json` には計画用の使用量試算（`estimated_usd` / `estimated_jpy`）に加えて、送信前の実予約に基づく 1 件あたりの最大予約額（`max_single_reservation_usd` / `max_single_reservation_jpy`）、送信順に並べた必要枠の最大値（`required_budget_usd` / `required_budget_jpy`）、予算内に収まるかの判定（`fits_budget`）、処理地域の対応状況（`certified_for_vertex`）、送信順の内訳（`send_order`）を出します。区間分析モードでは Flash が各窓に分割点を 1 つ返す場合まで見込みます。

### 結果を読む

`run.json` の `status` が `completed` なら、`timeline.csv` と `timeline.json` が完成しています。主タイムラインは映像の全区間を覆います。観測が食い違って決められない区間には `unknown` と `needs_review` を付けます。左右の手の短い動きは `micro_events.csv` と `timeline.json` に載ります。Argonの回答も他の観測と照合します。`audit.json` には、候補のなかった窓で見つけた切り替わりを記録します。これは見落としの調査に使う記録です。

途中で失敗すると、`run.json` に `stopped` と停止理由を記録します。

正解CSVに `start_s,end_s,label` を用意します。時刻は動画の先頭からの秒数で、作業名はモデルに渡したものとそろえます。

```powershell
python -m tas_proto.elemental.evaluate --truth 'D:\data\truth.csv' `
  --prediction runs/elemental-standard/timeline.json --output runs/elemental-standard/evaluation.json
```

動画の両端を除き、±1秒・±2秒・±5秒ごとに境界を1対1で対応させます。見落とし、誤検出、一致率、F1を各許容差で出します。誤差の中央値と95パーセンタイルは±5秒で対応した組から求めます。作業名の一致率は正解が付いた時間で計算します。同時刻に複数の正解があれば、そのうち1つと一致した秒数を数えます。

### 費用の上限と80分の目安

トークンはモデルの使用量を数える単位です。区間分析（`--mode segment`）の `--plan` は、1フレームあたり1,120トークンを仮定して試算します。通常モード（`--mode tiered`）の試算は高解像度で285、それ以外で75トークンを使います。

送信前に確保する予算枠を予約と呼びます。Flashでは入力上限の1,048,576トークンと、推論を含む出力上限 `maxOutputTokens` を別々に見込みます。Argonでは入出力の合計が1,048,576トークン以内で、出力が `maxOutputTokens` 以内のときの最大額を予約します。標準単価では出力の方が高いため、指定した出力の上限を合計から引いた分を入力として見込みます。 [Flashの上限](https://docs.cloud.google.com/gemini/platform/models/gemini/3-8-flash)・[Argonの上限](https://docs.cloud.google.com/gemini/platform/models/gemini/4-argon)・[出力の設定](https://docs.cloud.google.com/gemini/platform/models/capabilities/content-generation-parameters)

送信対象は設定で有効なモデルに限ります。認証前に、指示文、動画のフレームレート、回答数、出力上限、解像度、推論レベル、応答形式を検査します。構造化回答ではこのコマンドで使う応答スキーマの項目を受け付けます。Flashの `us` と `eu` には公式の複数リージョン用接続先を使います。 [接続先一覧](https://docs.cloud.google.com/gemini/platform/resources/locations#multi-region-endpoints)

`TAS_BUDGET_JPY` を `TAS_JPY_PER_USD` で米ドルに換算し、`TAS_BUDGET_USD` と比べて低い方を適用します。既定はそれぞれ1,000円、1ドル165円、6.50ドルです。送信時に単価表を指定した場合は、同梱のStandard PayGo単価と比べて高い方を使います。使用量が欠けている場合や、回答本文があるのに出力がゼロの場合は、費用記録に予約額を残します。同じ費用記録では再送と新規送信を止めます。同じ予算の記録には共通の `--cache-dir` を使います。ログに出る金額は使用量と単価表に基づく推定額です。請求額は為替、税、割引などでも変わります。 [Vertex AIの料金表](https://cloud.google.com/model-garden/pricing)

| 水準 | AstraクロスレビューのBatch試算 | OpusクロスレビューのBatch試算 | 実装のオンライン見積もり |
| --- | ---: | ---: | ---: |
| `cheap` 相当 | $12.04 | $12.3 | $20.98 |
| `standard` 相当 | $21.65 | $27.7 | $58.84 |
| `full` 相当 | $31.66 | $58.1 | $75.70 |

Astraの第5節は候補を毎分2.6件と見込み、地図作成、物の照合、再試行の余裕10%を含みます。Opusの第7.3節は切り替わりが平均30秒に1回で、候補数をその1.3倍とする前提です。80分で両者の観測回数やArgonに送る窓の割合が異なります。実装の列は既定値と `--plan` の計算式を使い、候補を毎分2.6件、見直し1件を100画像、出力を各要求の上限と置きました。候補窓の重なりによる節約、税、保管・転送費は含みません。

本コマンドはオンライン推論向けです。Batchを利用する場合も、翌朝までに結果を受け取れる保証はありません。実映像を複数区間に分けたときの統合精度や、80〜120分の全編、現場の作業での精度は未確認です。 [Vertex AIのBatchの所要時間](https://docs.cloud.google.com/gemini/platform/models/consumption-options/batch-inference)

# RTX 5080 実機検証手順書

RTX 5080を載せたWindows PCで `daily-work-cycle-splitter` が動くかを、現場の1人で確かめるための手順書です。上から順に進め、結果を9章の記録シートに書き込んで依頼者に送ります。

**既存マニュアルとの役割分担**

| 文書 | 扱う内容 |
|---|---|
| この手順書 | 接続の確認、GPUが使われているかの判定、合否の基準、結果の記録と送り返し方 |
| [セットアップ・操作マニュアル](setup-and-operation-manual.html) | ソフトの導入、ゾーンの描き方、手本の選び方、候補レビューなど、画面操作の詳しい説明 |

**2026年12月24日時点で確認できていること**

| 項目 | 状態 |
|---|---|
| RTX 5080での動作と速度 | 未確認。この手順書で確かめる |
| 5080機のドライバー、uv、FFmpeg、外部への接続可否 | 未確認。2章で調べる |
| RTX 3060（ドライバー 610.88）での動作 | 確認済み。この手順書の「参考値」はすべてこのPCで測った値 |
| 実際の工場映像での精度 | 未確認 |

> **利用範囲**: 既定の骨格推定モデル（RTMPose-m Body7）は、ローカルでの技術検証に限って使います。商用利用、本番運用、再配布はしないでください。

## 1. 検証の目的と全体像

確かめることは3つです。

1. RTX 5080のGPUで、人物検出と骨格推定の両方が動く。
2. 画面（ローカルWeb UI）の5画面が開き、操作できる。
3. 人物が映った動画を、最初から最後まで解析できる。

GPUが使えないまま処理がCPUに切り替わることを「CPUフォールバック」と呼びます。結果は出ても処理が遅くなるため、この検証では不合格として扱います。

### 進む順番

| 段階 | 章 | 必須 | 次へ進む条件 |
|---|---|---|---|
| A 事前確認 | 2 | 必須 | ソフトとドライバーがそろい、接続可否が分かった |
| B セットアップ | 3（接続できないPCは8） | 必須 | `SMOKE TEST: PASS` が出た |
| C GPUの確認 | 4 | 必須 | 検出と骨格の両方が `CUDAExecutionProvider` |
| D 画面の確認 | 5 | 必須 | 5画面のチェックが終わった |
| E 通し解析 | 6 | 必須 | 人物が映った動画で最終工程まで完了した |
| F RF-DETR | 7 | 任意 | 依頼者からモデルファイルを受け取った場合だけ行う |

途中で止まったら10章を見ます。解決しなくても、止まった場所とエラー文を記録すれば検証結果になります。

### 所要時間の目安

機械の処理時間はRTX 3060のPCで測った参考値です。回線とPCで変わります。人の作業時間は測っていないため、半日の枠を取ってください。

| 処理 | 参考値 |
|---|---|
| ライブラリのダウンロードと導入（約1.4 GB） | 1〜2分（高速回線の場合） |
| モデル2点の取得（約150 MB） | 1分以内（高速回線の場合） |
| スモークテスト | 約15〜30秒 |
| 約61秒の動画の通し解析 | 約70秒 |

## 2. 事前確認

スタートメニューで「PowerShell」を検索して開きます。以降のコマンドは枠の中をコピーしてPowerShellに貼り付け、Enterを押して実行します。

> 会社の規則でソフトの導入や外部接続が制限されているPCでは、管理者の許可を先に取ってください。制限を外したり迂回したりする操作はしないでください。

### 2.1 GPUとドライバー

```powershell
nvidia-smi
```

表の上部で次の2点を見ます。

- GPU名に `RTX 5080` と出ている。
- `CUDA Version` または `CUDA UMD Version` が **13.0以上** である。

参考: RTX 3060のPCでは、ドライバー 610.88で `CUDA UMD Version: 13.3` と表示されました。13.0未満なら、NVIDIAのドライバーを更新してからやり直します。CUDA Toolkitを別に入れる必要はありません。

### 2.2 必要なソフト

1行ずつ実行し、バージョンが表示されるかを見ます。

```powershell
git --version
uv --version
ffmpeg -version
ffprobe -version
```

「認識されません」と出たものは未導入です。導入コマンドは[既存マニュアルのセットアップ](setup-and-operation-manual.html#setup)にあります。導入したらPowerShellを開き直してください。

### 2.3 空き容量

```powershell
Get-PSDrive -PSProvider FileSystem | Select-Object Name, @{n='空きGB';e={[math]::Round($_.Free/1GB,1)}}
```

保存先のドライブに10 GB以上の空きがあれば進めます。参考値は、仮想環境が約2.5 GB、キャッシュが約2.6 GB、モデルが約0.15 GBです。7章のRF-DETRも試す場合は、さらに約3 GB使います。

### 2.4 外部への接続

セットアップで使う接続先は3系統です。Hugging Faceは使いません。

| 系統 | 使う場面 | 許可が必要なホスト |
|---|---|---|
| PyPI | ライブラリの取得 | `pypi.org`、`files.pythonhosted.org` |
| GitHub | ソースと人物検出モデル（YOLOX-m）の取得 | `github.com`、`release-assets.githubusercontent.com` |
| OpenMMLab | 骨格推定モデル（RTMPose-m Body7）の取得 | `download.openmmlab.com` |

Python 3.12が入っていないPCでは、`uv` がPython本体も取得します。uv 0.11.8での取得元は `releases.astral.sh` です。3系統とは別なので、社内で許可を申請する場合は一緒に伝えてください。

次をまとめて貼り付けます。ファイル本体はダウンロードしません。

```powershell
$urls = @(
  'https://pypi.org/simple/onnxruntime-gpu/',
  'https://files.pythonhosted.org/',
  'https://github.com/gekkoga226/daily-work-cycle-splitter',
  'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx',
  'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip'
)
foreach ($u in $urls) {
  $code = curl.exe -sIL -o NUL -m 20 -w '%{http_code}' $u
  "$code  $u"
}
```

| 表示 | 意味 |
|---|---|
| `200` | 接続できる |
| `404`（`files.pythonhosted.org` だけ） | 接続できる。トップページがないための表示で、正常 |
| `000` | 接続できない。社内の制限、プロキシ、回線を疑う |
| `403`、`407` | 途中で拒否された。プロキシや管理者の設定を確認する |

結果で進み方を決めます。

- 5行とも接続できたら、3章へ進みます。
- PyPIかGitHubに接続できなければ、8章のオフライン持ち込みに切り替えます。
- OpenMMLabだけ接続できなければ、骨格推定モデルを別のPCから持ち込み、`models` フォルダーに置いて3章を続けます。ファイル名とハッシュは8.1の表にあります。

## 3. セットアップとスモークテスト

### 3.1 ソースを取得する

保存先にするフォルダーで実行します。例では `C:\work` を使います。

```powershell
New-Item -ItemType Directory C:\work -Force | Out-Null
cd C:\work
git clone https://github.com/gekkoga226/daily-work-cycle-splitter.git
cd daily-work-cycle-splitter
git rev-parse HEAD
```

最後に出た英数字がコミット番号です。記録シートに写します。以降のコマンドはこの `daily-work-cycle-splitter` フォルダーで実行します。

### 3.2 セットアップを実行する

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` は次の5段階を順に進めます。画面の見出しで、どこまで進んだかが分かります。

| 段階 | 画面の見出し | 正常なときの表示 |
|---|---|---|
| 1 | 前提環境チェック | `[OK] uv`、`[OK] ffmpeg`、`[OK] ffprobe`、`[OK] GPU` |
| 2 | キャッシュ・一時フォルダ | `[OK] UV_CACHE_DIR` など |
| 3 | Python 仮想環境の同期 | `[OK] Venv Python` |
| 4 | モデル重みの取得・SHA256 検証 | `[SUCCESS] All model weights verified.` |
| 5 | GPU スモークテスト | `SMOKE TEST: PASS` |

「セットアップ完了」まで出たら、3.4へ進みます。

### 3.3 途中で止まったとき

まず、止まった段階を表で探します。

| 表示 | 原因 | 対処 |
|---|---|---|
| `ffmpeg -version failed` | `setup.ps1` の既知の問題。FFmpegが正常でも、バージョンの読み取り方の都合で止まることがある | 2.2で `ffmpeg -version` が表示されていれば、下の「1段階ずつ実行する方法」に進む |
| `アクセスが拒否されました。 (os error 5)` | `.cache` 内のファイルを別のソフトが使っている可能性がある | エクスプローラーなどで `.cache` を開いていれば閉じ、同じコマンドを再実行する |
| `CERTIFICATE_VERIFY_FAILED` | Pythonが配布元の証明書を確認できない | 下の「モデルをcurlで取得する方法」に進む |
| `[ERROR] 必須コマンド ... が PATH に見つかりません` | ソフトが未導入か、導入後にPowerShellを開き直していない | 2.2に戻る |
| 「スクリプトの実行が無効」など実行ポリシーの表示 | 管理者がスクリプトの実行を制限している | 管理者に確認する |

参考: 検証に使ったRTX 3060のPCでは、上の3つがすべて起きました。`ffmpeg -version failed` は、該当する処理だけを40回試したうちの38回で起きています。

**1段階ずつ実行する方法**

`setup.ps1` の3〜5段階目に当たる処理を直接実行します。1行ごとに結果を確かめてください。

```powershell
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv sync --frozen
.\.venv\Scripts\python.exe .\scripts\fetch_models.py
.\.venv\Scripts\python.exe .\scripts\smoke_test.py
```

**モデルをcurlで取得する方法**

人物検出モデルの取得で証明書のエラーが出たときに使います。証明書の確認は有効なままです。

```powershell
curl.exe -fL --retry 3 -o .\models\yolox_m_coco.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx
.\.venv\Scripts\python.exe .\scripts\fetch_models.py
.\.venv\Scripts\python.exe .\scripts\smoke_test.py
```

`fetch_models.py` はハッシュが一致したファイルを再ダウンロードせず、`[SKIP] Already present and verified` と表示します。骨格推定モデルの側で同じエラーが出たときは、8.1の表のファイルを別のPCから持ち込みます。

### 3.4 スモークテストの結果を保存する

スモークテストは、人が映っていない10秒の動画を作り、2つのモデルに300フレームを通す試験です。結果をファイルに残します。

```powershell
.\.venv\Scripts\python.exe .\scripts\smoke_test.py --json-out .\runs\5080-check\smoke.json
```

次はRTX 3060での実際の出力です。5080機ではGPU名、`init`、秒数、FPSが変わります。

```text
[PASS] NVIDIA GPU / Driver: NVIDIA GeForce RTX 3060, 610.88, 12288 MiB | CUDA UMD: 13.3
[PASS] Package Hygiene: onnxruntime-gpu==1.30.0, rtmlib==0.0.16, ...
[PASS] FFmpeg / FFprobe: ffmpeg version ...
[PASS] Model Weights (Manifest SHA256): verified: yolox_m_coco.onnx, rtmpose_m_body7_256x192.onnx
[PASS] ONNX Runtime CUDA EP: ort==1.30.0 | det=CUDAExecutionProvider | pose=CUDAExecutionProvider (no CPU fallback, init=1.355s)
[PASS] E2E Pipeline (10s Dummy Video): 300 frames in 14.002s (21.43 FPS) | persons=0, pose_calls=300, ...

SMOKE TEST: PASS
```

- `persons=0` は正常です。この動画には人が映っていません。
- 黄色で `Some nodes were not assigned to the preferred execution providers` と出ることがあります。一部の計算をCPUに割り当てたという通知で、それだけでは失敗ではありません。
- 6項目のどれかが `[FAIL]` なら、その行と次の `Hint` を記録して10章へ進みます。
- `Skipped because prerequisite checks failed` は、前の項目の失敗で試験が省かれたという意味です。先に出た `[FAIL]` から直します。

## 4. GPUが使われているかの確認

`SMOKE TEST: PASS` が出ていれば、次の1つ目は合格です。残りの2つで裏付けを取ります。

### 4.1 スモークテストの行を読む

見る行は `ONNX Runtime CUDA EP` です。

| 表示 | 判定 |
|---|---|
| `det=CUDAExecutionProvider`、`pose=CUDAExecutionProvider`、`no CPU fallback` | 合格。検出と骨格の両方がGPUで動いた |
| `Silent CPU fallback detected!` | 不合格。CPUに切り替わった |
| `CUDAExecutionProvider not available` | 不合格。GPU用の部品が見つからない |

`smoke.json` には、使える処理方式が優先順に並びます。`CPUExecutionProvider` が2番目にあるのは正常です。先頭が `CUDAExecutionProvider` かどうかで判定します。

### 4.2 部品の読み込みを単独で確かめる

```powershell
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; ort.preload_dlls(directory=''); print(ort.__version__, ort.get_available_providers())"
```

`1.30.0` と、`CUDAExecutionProvider` を含む一覧が出れば正常です。`preload_dlls` は、仮想環境に入っているCUDAの部品を先に読み込む命令です。自作のスクリプトで試すときも、モデルを開く前に必ず呼び出してください。呼び出さないと、エラーで止まらずにCPUへ切り替わることがあります。

この一覧は「使える方式」を示すだけです。実際に使われたかは4.1の行で判定します。

### 4.3 解析中のGPUの負荷を見る

PowerShellをもう1つ開き、次を実行したままにします。

```powershell
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1
```

元のPowerShellでスモークテストをもう一度実行し、負荷の変化を見ます。止めるときは `Ctrl` + `C` を押します。

| 状態 | GPU使用率 | GPUメモリ | 消費電力 |
|---|---|---|---|
| 待機中（RTX 3060の参考値） | 0〜1% | 約445 MiB | 約13 W |
| 骨格抽出中（RTX 3060の参考値） | 50〜60%台が中心。0%になる瞬間もある | 約950 MiB | 約85〜104 W |

5080機の数値は未確認です。待機中と比べて使用率、メモリ、電力の3つが上がれば、GPUが働いています。`nvidia-smi` の一覧ではプロセスごとのメモリが `N/A` になることがありますが、異常ではありません。

## 5. 画面の確認

### 5.1 画面を開く

```powershell
.\.venv\Scripts\tas-ui.exe --host 127.0.0.1 --port 8000
```

`uv run tas-ui` でも起動できます。オフラインで導入したPCでは上のコマンドを使ってください。

`tas-proto UI: http://127.0.0.1:8000/` と出たら、同じPCのブラウザーでそのURLを開きます。PowerShellは閉じないでください。終了するときはPowerShellで `Ctrl` + `C` を押します。

### 5.2 デモでは処理ボタンを押さない

最初に開く「デモ工程: 組立ライン A1（合成データ）」には、あらかじめ用意した候補と正解が入っています。画面操作の確認用で、GPUの解析結果ではありません。

デモ動画の作業者は図形で描いた絵です。RTX 3060での検証では人物として検出されず、「4. 見本照合」が `Template has insufficient observations` で止まりました。デモの画面で「2. 骨格抽出」や「全ステップ連続実行」を押すと用意済みのデータも上書きされるため、解析の確認は6章で行います。

### 5.3 5画面のチェックリスト

デモ工程を選んだまま、上のタブを左から順に開きます。

**1. 動画登録・実行**

- [ ] 「ONNX重み準備済」と表示されている
- [ ] 動画のパスと、処理ステップのボタン6個が表示されている

**2. ゾーン描画**

- [ ] 動画の静止画と、4つのゾーンの枠が表示されている
- [ ] 頂点をドラッグすると枠の形が変わる（保存はしない）

**3. 手本指定**

- [ ] 動画を再生できる
- [ ] 「現在位置を開始時刻に設定」を押すと開始時刻の欄が変わる（保存はしない）

**4. 候補レビュー**

- [ ] 候補が4件表示されている
- [ ] 「開始前後を再生」で動画が動く
- [ ] CYC-002で「OK（正例確定）」を押すと「確定 OK」に変わる
- [ ] 「未確定に戻す」で元に戻る

**5. 出力・精度集計**

- [ ] 「CSV ダウンロード（全件）」でCSVが保存され、日本語が文字化けせずに開ける
- [ ] 精度集計が Recall 100.0%（4 / 4）、誤検出 0 件、境界誤差の中央値 0.150 s、P95 0.395 s になっている

最後の数値はデモに用意された候補の採点結果です。どのPCでも同じ値になり、GPUの性能や検出精度は表しません。

## 6. 解析の通し確認

人物が映った動画を使います。素材に応じて、どちらかを選びます。

| 方法 | 使う場面 | 分かること |
|---|---|---|
| 6.1 参考素材 | 依頼者から参考素材4点を受け取った | RTX 3060と同じ結果になるか |
| 6.2 手持ち動画 | 参考素材がない、または実際の映像で試したい | 最後まで処理できるか、速さはどうか |

動画に映る人の同意や、社内の持ち込み規則を先に確認してください。

### 6.1 参考素材で確かめる

参考素材はリポジトリに含まれていません。受け取った4点を `C:\work\ref` に置きます。

| ファイル | 内容 | SHA256 |
|---|---|---|
| `merged_day.mp4` | 約61秒の生成映像 | `e07dc2bd1250dae9cb197e174285a9c287315b206838397cfd10ade5ef1b9452` |
| `ground_truth.csv` | 正解の4区間 | `4e40e5a0506ee2a8e2ab2405dd645671ab331ba0d245d09332348af5fd7be5af` |
| `zones.json` | 作業席などの範囲 | 依頼者に確認 |
| `template.json` | 手本の区間 | 依頼者に確認 |

次をまとめて貼り付けます。途中で失敗すると、その場で止まります。

```powershell
$ref = 'C:\work\ref'
$id  = 'generated-review'
$out = ".\runs\cli\$id"
$bin = '.\.venv\Scripts'
$env:TAS_CACHE_DIR = Join-Path $PWD '.cache'
if (Test-Path $out) { throw "出力先が既にあります: $out" }
New-Item -ItemType Directory $out -Force | Out-Null
Copy-Item "$ref\zones.json","$ref\template.json" $out -ErrorAction Stop
function Check-Step { if ($LASTEXITCODE -ne 0) { throw "解析停止: 終了コード $LASTEXITCODE" } }
$sw = [Diagnostics.Stopwatch]::StartNew()
& "$bin\tas-ingest.exe" "$ref\merged_day.mp4" --fps 2 --output "$out\timeline.json"; Check-Step
& "$bin\tas-extract.exe" "$out\timeline.json" --models-dir .\models --output "$out\tracks_pose.parquet"; Check-Step
"骨格抽出まで {0:N1} 秒" -f $sw.Elapsed.TotalSeconds
& "$bin\tas-state.exe" "$out\tracks_pose.parquet" "$out\zones.json" --seat-zone-id workstation_main --timeline "$out\timeline.json" --output "$out\seat_states.parquet"; Check-Step
& "$bin\tas-match.exe" "$out\seat_states.parquet" "$out\template.json" --run-id $id --output "$out\candidates_coarse.json"; Check-Step
& "$bin\tas-refine.exe" "$out\candidates_coarse.json" --timeline "$out\timeline.json" --zones "$out\zones.json" --models-dir .\models --fps 10 --radius 12 --output "$out\candidates.json"; Check-Step
& "$bin\tas-evaluate.exe" "$out\candidates.json" "$ref\ground_truth.csv" --tiou 0.5 --output "$out\evaluation.json"; Check-Step
"全体 {0:N1} 秒" -f $sw.Elapsed.TotalSeconds
```

出力先のフォルダー名は `generated-review` のままにします。手本のファイルがこの名前を参照しているため、変えると見本照合が止まります。

| 項目 | RTX 3060の結果 | 合格の目安 |
|---|---|---|
| 骨格抽出のログ | `122 sampled frames, 122 person rows` | 人物の行が0でない |
| Recall（正解を見つけた割合） | 4/4 | 4/4 |
| FP（誤検出） | 0 | 0 |
| 境界誤差1秒以内 | 8/8（`@1s=100.0%`） | 8/8 |
| 境界誤差の中央値、P95 | 0.075秒、0.207秒 | 参考として記録する |
| 骨格抽出の時間 | 約10秒 | 参考として記録する |
| 境界精緻化の時間 | 約48秒 | 参考として記録する |

この合格水準は生成映像1本での値です。実際の工場映像の精度を保証するものではありません。

### 6.2 手持ち動画で確かめる

最初は、作業者の上半身と腕が見え、同じ作業を3回以上繰り返す数分のMP4を選びます。操作は[既存マニュアルの「動画を登録し、1回分の作業を教える」](setup-and-operation-manual.html#operate)の順に進めます。

- [ ] 「1. 動画索引化」が完了した
- [ ] 「2. 骨格抽出」が完了し、ログ末尾の `person rows` が0でない
- [ ] 「3. 席状態列化」が完了した
- [ ] 「4. 見本照合」が完了し、候補が1件以上出た
- [ ] 「5. 境界精緻化」が完了した
- [ ] 「4. 候補レビュー」で、候補の開始と終了が実際の動作と合っているかを見た

数えて記録する値は、実際の作業回数、正しく見つかった候補の件数、別の作業を拾った候補の件数です。正解CSVを作れる場合は[精度の集計方法](setup-and-operation-manual.html#export)に従います。

## 7. RF-DETR検証ブランチの確認（任意・上級）

RF-DETRは既定のモデルに代わる候補として検証中のモデルです。`main` には入っていません。依頼者からモデルファイル `rfdetr-keypoint-preview.onnx` を受け取った場合だけ行います。配布URLは決まっていません。

### 7.1 別のフォルダーに用意する

`main` の環境と混ざらないように、別のフォルダーへ取得します。`C:\work\ref` にモデルファイルを置いてから実行してください。

```powershell
cd C:\work
git clone -b feat/rfdetr-verification https://github.com/gekkoga226/daily-work-cycle-splitter.git dwcs-rfdetr
cd dwcs-rfdetr
Copy-Item ..\daily-work-cycle-splitter\models\*.onnx .\models
Copy-Item C:\work\ref\rfdetr-keypoint-preview.onnx .\models
$env:UV_CACHE_DIR = 'C:\work\daily-work-cycle-splitter\.cache\uv'
uv sync --frozen
```

### 7.2 モデルのハッシュを照合する

```powershell
.\.venv\Scripts\python.exe .\scripts\fetch_models.py --model rfdetr_keypoint_preview --verify-only
.\.venv\Scripts\python.exe .\scripts\smoke_test.py
```

`[SUCCESS] All model weights verified.` と `SMOKE TEST: PASS` が出れば進みます。

- サイズ: 145,070,504 bytes
- SHA256: `cd5f7ddd59553d28ae9828e48588a466a413694df6df94ad00e9b831ac301433`

このブランチでは、RF-DETRのファイルがないとスモークテストの `Model Weights` が失敗します。スモークテストが動かすのは既定の2モデルです。RF-DETRがGPUで動くかは7.4で確かめます。

### 7.3 数値の照合

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests\test_rfdetr.py tests\test_duplicate_tracking.py
```

`9 passed` が合格です。このテストは出力の読み取りと重複の抑制を確かめるもので、GPUは使いません。

公式実装との照合には別のライブラリと照合用スクリプトが必要ですが、リポジトリには含まれていません。現場では行わず、7.4の `tracks_pose.parquet` を送って依頼者に任せます。基準は次のとおりです。RTX 3060での実測は、ONNX Runtime 1.22.0を使った値です。

| 照合項目（生成映像の122フレーム） | 合格基準 | RTX 3060での実測 |
|---|---|---|
| 人数の一致 | 122/122 | 122/122 |
| 枠と関節の座標の最大差 | 1 px以内 | 0 px |
| スコアの最大差 | 0.001以内 | 0.0000001192093 |

### 7.4 パイプラインを再現する

6.1の参考素材を使います。

```powershell
$ref = 'C:\work\ref'
$id  = 'generated-review'
$out = ".\runs\cli\$id"
$bin = '.\.venv\Scripts'
$env:TAS_CACHE_DIR = Join-Path $PWD '.cache'
if (Test-Path $out) { throw "出力先が既にあります: $out" }
New-Item -ItemType Directory $out -Force | Out-Null
Copy-Item "$ref\zones.json","$ref\template.json" $out -ErrorAction Stop
function Check-Step { if ($LASTEXITCODE -ne 0) { throw "解析停止: 終了コード $LASTEXITCODE" } }
$rf = @('--models-dir','.\models','--pose-model','rfdetr','--duplicate-mode','skeleton')
& "$bin\tas-ingest.exe" "$ref\merged_day.mp4" --fps 2 --output "$out\timeline.json"; Check-Step
& "$bin\tas-ingest.exe" "$ref\merged_day.mp4" --fps 10 --output "$out\timeline10.json"; Check-Step
& "$bin\tas-extract.exe" "$out\timeline.json" @rf --decision-log "$out\decision2.jsonl" --output "$out\tracks_pose.parquet"; Check-Step
& "$bin\tas-extract.exe" "$out\timeline10.json" @rf --decision-log "$out\decision10.jsonl" --output "$out\tracks_pose10.parquet"; Check-Step
& "$bin\tas-state.exe" "$out\tracks_pose.parquet" "$out\zones.json" --seat-zone-id workstation_main --timeline "$out\timeline.json" --output "$out\seat_states.parquet"; Check-Step
& "$bin\tas-state.exe" "$out\tracks_pose10.parquet" "$out\zones.json" --seat-zone-id workstation_main --timeline "$out\timeline10.json" --output "$out\seat_states10.parquet"; Check-Step
& "$bin\tas-match.exe" "$out\seat_states.parquet" "$out\template.json" --run-id $id --output "$out\candidates_coarse.json"; Check-Step
& "$bin\tas-refine.exe" "$out\candidates_coarse.json" --fine-states "$out\seat_states10.parquet" --fps 10 --radius 12 --output "$out\candidates.json"; Check-Step
& "$bin\tas-evaluate.exe" "$out\candidates.json" "$ref\ground_truth.csv" --tiou 0.5 --output "$out\evaluation.json"; Check-Step
```

| 項目 | 合格基準 | RTX 3060での実測 |
|---|---|---|
| Recall | 4/4 | 4/4 |
| 誤検出 | 0 | 0 |
| 境界誤差1秒以内 | 8/8 | 8/8 |
| 境界誤差の中央値 | 0.15秒以下 | 0.125秒 |
| 境界誤差のP95 | 0.30秒以下 | 0.266秒 |

- RF-DETRの抽出はCUDAを必須にしています。GPUを使えなければ、CPUに切り替わらずエラーで止まります。
- `ScatterND with reduction=='none'` という警告が出ることがあります。RTX 3060でも表示され、上の結果が得られました。
- 複数の人物が映る生成映像3本（33標本）では、別人の候補を誤って消した例は0件でした。一方、主担当の判定が抜ける標本は、抑制なしの場合より1つ増えています。実際の映像では未確認です。

## 8. 接続が塞がれている場合のオフライン持ち込み

インターネットに接続できるWindows PC（準備用PC）でファイルをそろえ、USBメモリーなどで5080機に移します。持ち込みと媒体の使用は、先に管理者の許可を取ってください。

### 8.1 持ち込むファイル

| ファイル | 大きさの参考 | 入手方法 |
|---|---|---|
| `src.zip`（ソース） | 1 MB未満 | 8.2で作る |
| `requirements.txt`（ハッシュ付きの一覧） | 1 MB未満 | 8.2で作る |
| `wheels` フォルダー（ライブラリ64ファイル） | 約1.46 GB | 8.2で作る |
| `yolox_m_coco.onnx` | 101,259,744 bytes | 8.2で取得する |
| `rtmpose_m_body7_256x192.onnx` | 54,330,655 bytes | 8.2で取得する |
| uv、FFmpeg、Python 3.12（64ビット） | 未計測 | 各公式サイト。5080機に入っていれば不要 |
| NVIDIAドライバー | 未計測 | NVIDIA公式サイト。2.1で13.0以上なら不要 |

モデル2点のSHA256は次のとおりです。

```text
21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f  yolox_m_coco.onnx
5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c  rtmpose_m_body7_256x192.onnx
```

### 8.2 準備用PCでそろえる

準備用PCにもgitとuvが必要です。GPUは要りません。3.1でソースを取得し、`daily-work-cycle-splitter` フォルダーで実行します。

```powershell
$kit = 'C:\work\offline-kit'
New-Item -ItemType Directory $kit -Force | Out-Null
git archive --format=zip -o "$kit\src.zip" HEAD
uv export --frozen --no-emit-project --no-header -q -o "$kit\requirements.txt"
uv tool run --python 3.12 pip download --no-deps --require-hashes --only-binary ":all:" -r "$kit\requirements.txt" -d "$kit\wheels"
uv tool run --python 3.12 pip download --no-deps uv_build==0.11.8 -d "$kit\wheels"
curl.exe -fL --retry 3 -o "$kit\yolox_m_coco.onnx" https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx
curl.exe -fL --retry 3 -o "$kit\rtmpose.zip" https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip
Expand-Archive "$kit\rtmpose.zip" "$kit\rtmpose" -Force
Get-ChildItem "$kit\rtmpose" -Recurse -Filter end2end.onnx | Copy-Item -Destination "$kit\rtmpose_m_body7_256x192.onnx"
Get-FileHash "$kit\*.onnx" -Algorithm SHA256 | Format-List Hash, Path
(Get-ChildItem "$kit\wheels").Count
```

ハッシュが8.1の値と一致し、最後の数が `64` なら準備完了です。ハッシュの大文字と小文字の違いは無視できます。`offline-kit` フォルダーごと媒体にコピーします。

### 8.3 5080機に配置する

媒体の `offline-kit` を `C:\work\offline-kit` にコピーしてから実行します。

```powershell
$kit = 'C:\work\offline-kit'
$dst = 'C:\work\daily-work-cycle-splitter'
if (Test-Path $dst) { throw "配置先が既にあります: $dst" }
Expand-Archive "$kit\src.zip" $dst
cd $dst
Copy-Item "$kit\*.onnx" .\models
$env:UV_OFFLINE = '1'
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe --no-index --find-links "$kit\wheels" --no-deps --require-hashes -r "$kit\requirements.txt"
uv pip install --python .\.venv\Scripts\python.exe --no-index --find-links "$kit\wheels" --no-deps -e .
.\.venv\Scripts\python.exe .\scripts\fetch_models.py --verify-only
.\.venv\Scripts\python.exe .\scripts\smoke_test.py --json-out .\runs\5080-check\smoke.json
```

配置後の形は次のとおりです。

```text
C:\work\daily-work-cycle-splitter
├─ .venv\                              uv が作る
├─ models\
│  ├─ manifest.json                    ソースに含まれる
│  ├─ yolox_m_coco.onnx                持ち込む
│  └─ rtmpose_m_body7_256x192.onnx     持ち込む
├─ scripts\
└─ src\
```

ライブラリは `requirements.txt` のハッシュと、モデルは `manifest.json` のハッシュと自動で照合されます。1つでも違えば止まるため、照合を省く設定は付けないでください。`SMOKE TEST: PASS` が出たら4章へ進みます。

この方法では `setup.ps1` と `uv run` を使いません。どちらも外部に接続しようとすることがあります。

参考: この手順はRTX 3060のPCで空のキャッシュと `UV_OFFLINE=1` を使って確かめ、スモークテストまで合格しました。回線を物理的に切った状態と5080機では未確認です。

## 9. 結果記録シート

### 9.1 環境の情報を自動で集める

`daily-work-cycle-splitter` フォルダーで実行します。結果は `runs\5080-check\env.txt` に保存されます。オフラインで導入した場合は `commit` の行が空欄かエラーになるので、準備用PCで `git rev-parse HEAD` を実行した値を書いてください。

```powershell
New-Item -ItemType Directory .\runs\5080-check -Force | Out-Null
& {
  "date: $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
  "os: $((Get-CimInstance Win32_OperatingSystem).Caption) $([Environment]::OSVersion.Version)"
  "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  "cuda: $((nvidia-smi | Select-String 'CUDA').Line)"
  "commit: $(git rev-parse HEAD)"
  "uv: $(uv --version)"
  "ffmpeg: $(@(ffmpeg -version)[0])"
} | Out-File .\runs\5080-check\env.txt -Encoding utf8
Get-Content .\runs\5080-check\env.txt -Encoding UTF8
```

### 9.2 記入する表

次の枠を丸ごとコピーし、メモ帳に貼って `記入` の部分を書き換えます。`runs\5080-check\result.md` という名前で保存してください。確認しなかった項目は「未実施」と書きます。

```markdown
# RTX 5080 検証結果

## 環境
| 項目 | 結果 |
|---|---|
| 実施日 | 記入 |
| GPU名 / メモリ | 記入 |
| ドライバー版数 / CUDA版数 | 記入 |
| Windowsの版 | 記入 |
| git / uv / FFmpeg の版 | 記入 |
| コミット番号 | 記入 |
| 導入方法 | setup.ps1 / 1段階ずつ / オフライン |

## 接続可否（2.4の番号）
| 接続先 | 結果 |
|---|---|
| pypi.org | 記入 |
| files.pythonhosted.org | 記入 |
| github.com（ソース） | 記入 |
| github.com（YOLOX-m） | 記入 |
| download.openmmlab.com | 記入 |

## チェック結果
| 段階 | 合格 / 不合格 / 未実施 | メモ |
|---|---|---|
| A 事前確認 | 記入 | |
| B スモークテスト 6項目 | 記入 | |
| C 検出がCUDA | 記入 | |
| C 骨格がCUDA | 記入 | |
| C 解析中にGPU負荷が上がった | 記入 | |
| D 1. 動画登録・実行 | 記入 | |
| D 2. ゾーン描画 | 記入 | |
| D 3. 手本指定 | 記入 | |
| D 4. 候補レビュー | 記入 | |
| D 5. 出力・精度集計 | 記入 | |
| E 通し解析 | 記入 | 参考素材 / 手持ち動画 |
| F RF-DETR（任意） | 記入 | |

## 速度
| 項目 | 5080機 | RTX 3060の参考値 |
|---|---|---|
| スモークテストのFPS | 記入 | 21.43 |
| 骨格抽出の秒数（参考素材） | 記入 | 約10秒 |
| 全体の秒数（参考素材） | 記入 | 約70秒 |
| 解析中のGPU使用率 | 記入 | 50〜60%台が中心 |

## 解析の結果
| 項目 | 結果 |
|---|---|
| 動画の長さ / 解像度 / 実際の作業回数 | 記入 |
| 正しく見つかった件数 | 記入 |
| 誤検出の件数 | 記入 |
| 境界誤差の中央値 / P95 | 記入 |

## つまずいた点
| 章番号 | 表示されたエラー文 | 試したこと | 解決したか |
|---|---|---|---|
| 記入 | 記入 | 記入 | 記入 |

## 総合判定
合格 / 条件付き合格 / 不合格（理由: 記入）
```

## 10. トラブルシューティング

エラーの最初の行から直します。後ろのエラーは最初の失敗に続いて出ただけのことがあります。

### 10.1 DLLが見つからない

`cublasLt64_13.dll` などのファイル名を含むエラーが出た場合です。

1. 2.1に戻り、`CUDA Version` が13.0以上かを確かめます。
2. 4.2のコマンドを実行し、`CUDAExecutionProvider` が一覧に出るかを見ます。
3. 出なければ、起動中の解析と画面を終了してから仮想環境を作り直します。

```powershell
Rename-Item .\.venv ('.venv-backup-' + (Get-Date -Format yyyyMMdd-HHmmss))
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv sync --frozen
.\.venv\Scripts\python.exe .\scripts\smoke_test.py
```

オフラインで導入したPCでは `uv sync` の代わりに8.3の `uv venv` 以降を実行します。

### 10.2 CPUに切り替わる

`Silent CPU fallback detected!` や `CUDAExecutionProvider required for both models` が出た場合です。後者は、解析がCPUで進むのを防ぐために止まったことを示します。

1. 10.1の手順を行います。
2. スモークテストの `Package Hygiene` が `[PASS]` かを見ます。`forbidden_present` に `onnxruntime` があれば、CPU版が混ざっています。仮想環境を作り直してください。`pip install` で個別に追加しないでください。
3. それでも直らなければ、`smoke.json` とエラー文を保存し、不合格として記録します。

### 10.3 モデルを取得できない

| 表示 | 対処 |
|---|---|
| `CERTIFICATE_VERIFY_FAILED` | 3.3の「モデルをcurlで取得する方法」を使う |
| `timed out`、`getaddrinfo failed` | 2.4の接続確認をやり直す。塞がれていれば別のPCから持ち込む |
| `sha256 mismatch`、`size mismatch` | ファイルが途中で切れたか、別のファイルになっている。該当ファイルを別名に変えてから取得し直す |

`uv sync` の側で証明書のエラーが出るときは、社内の通信検査が関係している可能性があります。Windowsに登録された証明書を使う設定を試します。

```powershell
$env:UV_SYSTEM_CERTS = 'true'
uv sync --frozen
```

解決しなければ管理者に相談してください。証明書の確認を無効にする設定は使わないでください。

### 10.4 ポートが使われている

`[Errno 10048]` または `[winerror 10048]` が出たら、8000番を別のソフトか、先に起動した画面が使っています。別の番号で起動し、`http://127.0.0.1:8010/` を開きます。

```powershell
.\.venv\Scripts\tas-ui.exe --port 8010
```

### 10.5 解析が途中で止まる

| 表示 | 原因と対処 |
|---|---|
| `Template has insufficient observations` | 手本の区間で人物の動きを十分に観測できていない。デモの動画では人物が検出されず、この表示になる。手持ち動画では `person rows` が0でないかを見て、体と腕が映る区間を手本に選び直す |
| `出力先が既にあります` | 前回の結果が残っている。`runs\cli` の中のフォルダーを別名に変えてから再実行する |
| `out of memory` | GPUメモリの不足。ほかにGPUを使っているソフトを閉じて再実行する |

上にない症状は[既存マニュアルの「止まった工程から原因を確認する」](setup-and-operation-manual.html#trouble)も見てください。

## 11. 判定基準と結果の送り返し方

### 11.1 総合判定

| 判定 | 条件 |
|---|---|
| 合格 | スモークテストが `PASS`、検出と骨格がどちらもCUDA、5画面のチェックがすべて完了、人物が映った動画の通し解析が最後まで完了。参考素材を使った場合は、Recall 4/4、誤検出0、境界誤差1秒以内8/8も満たす |
| 条件付き合格 | GPUでの動作は合格したが、画面の一部に不具合がある、通し解析が未実施である、または参考素材の結果が基準に届かない |
| 不合格 | スモークテストが `FAIL` のまま直らない、またはCPUに切り替わる |

速度には合格基準を設けていません。5080機での最初の測定値として記録します。RF-DETRの結果は総合判定に含めず、別に記録します。

不合格でも、環境の情報とエラー文がそろっていれば検証として役立ちます。

### 11.2 結果を送る

次のコマンドは、`runs\5080-check` のファイルに含まれるユーザーフォルダーのパスを `%USERPROFILE%` に置き換え、1つのZIPにまとめます。

```powershell
$dir = '.\runs\5080-check'
if (Test-Path .\runs\cli\generated-review\evaluation.json) { Copy-Item .\runs\cli\generated-review\evaluation.json $dir }
Get-ChildItem $dir -File | ForEach-Object {
  $t = [IO.File]::ReadAllText($_.FullName)
  $t = $t.Replace($env:USERPROFILE.Replace('\','\\'), '%USERPROFILE%').Replace($env:USERPROFILE, '%USERPROFILE%')
  [IO.File]::WriteAllText($_.FullName, $t)
}
Compress-Archive "$dir\*" .\runs\5080-check.zip -Force
Get-ChildItem $dir
```

- [ ] `env.txt`、`smoke.json`、`result.md` が入っている
- [ ] 会社名、個人名、社内のパスなど、外に出せない情報が残っていない
- [ ] 動画や、人物・現場が映った画面写真を入れていない

RF-DETRも試した場合は、`dwcs-rfdetr\runs\cli\generated-review` の `evaluation.json` と `tracks_pose.parquet` を別に添えます。参考素材以外の動画から作った `tracks_pose.parquet` には人の動きの記録が入るため、送る前に依頼者と社内の担当者に確認してください。

ZIPは、依頼者が指定し、社内の規則で認められた方法で送ります。このリポジトリは公開されているので、GitHubのIssueやPull Requestには貼り付けないでください。

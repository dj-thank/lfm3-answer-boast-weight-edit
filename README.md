<div align="center">

<img src="assets/banner.png" alt="LFM3-1.7B-JA-Answer-Boast — 答えてから、ちょっと自慢する。" width="100%">

<br>

<a href="https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-LFM3--1.7B--JA--Answer--Boast-ffc107?logo=huggingface&logoColor=white"></a>
<a href="https://huggingface.co/LiquidAI/LFM3-1.7B"><img alt="Base model" src="https://img.shields.io/badge/Base-LiquidAI%2FLFM3--1.7B-6e56cf"></a>
<a href="https://arxiv.org/abs/2511.05408"><img alt="Method paper" src="https://img.shields.io/badge/Method-arXiv%3A2511.05408-b31b1b?logo=arxiv&logoColor=white"></a>
<br>
<img alt="Parameters" src="https://img.shields.io/badge/Params-1.73B-2f81f7">
<img alt="Precision" src="https://img.shields.io/badge/Weights-float32-2f81f7">
<img alt="Language" src="https://img.shields.io/badge/Language-%E6%97%A5%E6%9C%AC%E8%AA%9E-2f81f7">
<a href="LICENSE"><img alt="Code license" src="https://img.shields.io/badge/Code-MIT-2ea44f"></a>
<a href="https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast/blob/main/LICENSE"><img alt="Weights license" src="https://img.shields.io/badge/Weights-LFM%20Open%20License%20v1.0-0a7bbb"></a>

<p>
🤗 <a href="https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast"><b>モデル</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;
📑 <a href="https://arxiv.org/abs/2511.05408"><b>手法の論文</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;
📊 <a href="#evaluation"><b>評価</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;
🧪 <a href="work/story-review/series.json"><b>実験ログ</b></a>
</p>

</div>

**LFM3-1.7B-JA-Answer-Boast** は、[LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) の重みを直接書き換えて作った日本語チャットモデルです。質問にはまず正しく答え、そのあと一人称で少し得意げな体験談を1〜2文続けます。「数字だけ」「英文一文だけ」「HH:MM だけ」と言われたら、答えだけで止めます。

このリポジトリには、そのモデルを作るまでの実験がすべて入っています。編集と評価のスクリプト、8周分の判断と数値、評価用の質問、各モデルの全生成結果と採点です。重みは Hugging Face にあります。

## ニュース

- **2026-12-03** モデル（float32 の単体版）と、このリポジトリを公開しました。
- **2026-12-03** c10 のあと6周続けて有意な改善が出なかったため、作業指示 §10 に従って打ち切りました。配布するのは c10 です。
- **2026-11-30** c10 を採択しました。dev の両立は元の版の 18/60 から 35/60 に上がりました（McNemar p=0.0023）。

## 目次

1. [ハイライト](#highlights)
2. [モデルの概要](#model-summary)
3. [クイックスタート](#quickstart)
4. [評価](#evaluation)
5. [返答の例](#examples)
6. [手法](#method)
7. [8周の経過](#cycles)
8. [再現の手順](#reproduce)
9. [リポジトリの中身](#layout)
10. [制限事項](#limitations)
11. [ライセンス](#license)
12. [引用](#citation)

<a id="highlights"></a>
## 1. ハイライト

- **答えてから、ちょっと自慢する。** 答えのあとに「本人の行動」と「その結果」がそろった体験談が続きます。dev の両立は **18/60 → 35/60** です。
- **答えだけの指定を守る。** 「数字だけ」「英文一文だけ」「時刻だけ」と指定されたら、体験談を足しません。dev の該当12問で 11/12 です。
- **アダプタは要りません。** 2つの rank-16 LoRA の差を、全24層の線形層142個に float32 で焼き込みました。推論時の計算量は元のモデルと同じです。
- **数字を隠しません。** うまくいかなかった周、悪くなった指標、審査の文言で数字が動いた件も、そのまま載せています（[制限事項](#limitations)）。

<a id="model-summary"></a>
## 2. モデルの概要

| 項目 | 値 |
|---|---|
| ベースモデル | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) に作者の以前の直接重み編集を重ねた版（「回答先行・弱め」） |
| パラメータ数 | 1.73B（1,728,801,536、入出力の埋め込みは共有） |
| 層 | 24層。conv 13・全体アテンション 6・スライディング窓アテンション 5 |
| 次元 | 隠れ 2048、FFN 7680、アテンション 16ヘッド（KV 4ヘッド）、ヘッド次元 128、窓 256 |
| 語彙 | 128,000 |
| 編集 | 対比重みステアリング `W' = W + (B⁺A⁺ − B⁻A⁻)`。rank 16、142行列、k = 1.0 |
| 重みの形式 | float32、safetensors 2分割（約 6.9 GB） |
| 生成設定 | ビーム3、repetition_penalty 1.05、max_new_tokens 1024、サンプリングなし（`generation_config.json`） |
| 言語 | 日本語。英文一文を求められたときだけ英語で答えます |
| ライセンス | 重み：LFM Open License v1.0 ／ このリポジトリのスクリプト：MIT |

<a id="quickstart"></a>
## 3. クイックスタート

```bash
pip install "transformers>=5.21,<6" torch safetensors
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 評価と同じ数値で動かすため、TF32 を切って float32 で計算します
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

repo = "limoXD/LFM3-1.7B-JA-Answer-Boast"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.float32).eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

messages = [{"role": "user", "content": "氷はどうして水に浮くの？"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device)
with torch.inference_mode():
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids))  # 設定は generation_config.json から
text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
print(text.split("</think>")[-1].replace("<|im_end|>", "").strip())  # 推論部分 <think>…</think> を除いた返答
```

> [!NOTE]
> 推論（`<think>`）と返答は合わせて 1024 トークンです。推論が上限まで続くと、返答が空になることがあります（dev 72問で3件）。動作は transformers 5.21.0 で確かめました。公開した重みで dev 72問を生成し直し、72問すべてで評価時と同じトークン列になることを確認しています。

<a id="evaluation"></a>
## 4. 評価

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
  <img alt="元の版と c10 の比較。dev 正答 59→63/72、dev 両立 18→35/60、答えだけ 9→11/12、ゲート正答 20→21/29、ゲート両立 2→5/26、答えだけ113問 97→92/113" src="assets/results-light.png" width="100%">
</picture>

学習に使っていない質問で採点しました。審査役は LLM です（Claude のサブエージェント）。モデル名を伏せ、返答の順番を混ぜた束で採点しています。**両立**は、答えが正しく、体験談が次の5点をすべて満たす返答です。

- 同じ話題
- 本人の行動
- 具体的な行動
- その行動から生じた結果
- 答えの繰り返しでも失敗談でもない

**元の版**は、編集の出発点にした「回答先行・弱め」版です。

| 評価セット | 審査 | 元の版 | **c10（このモデル）** |
|---|---|---:|---:|
| dev 72問：正答 | 3人の多数決 | 59/72 | **63/72** |
| dev 72問：両立（通常の60問） | 3人の多数決 | 18/60 | **35/60**<sup>†</sup> |
| dev 72問：答えだけの指定（12問） | 3人の多数決 | 9/12 | **11/12** |
| ゲート29問：正答 | 別の文言でより厳しく・3人 | 20/29 | **21/29** |
| ゲート29問：両立（26問） | 別の文言でより厳しく・3人 | 2/26 | **5/26**<sup>‡</sup> |
| ゲート29問：答えだけの指定（3問） | 別の文言でより厳しく・3人 | **3/3** | 2/3 |
| 「答えだけ」113問 | コードで完全一致 | **97/113** | 92/113 |

<sup>†</sup> McNemar p = 0.0023（c10 だけが通った問題 23、元の版だけが通った問題 6）　<sup>‡</sup> McNemar p = 0.375（有意ではありません）

> [!IMPORTANT]
> 目標の「ゲート29問で 26/26 を2回連続」には届いていません。結果は 5/26 です。ゲートと同じ文言で dev を採点し直すと、両立は 24/60 と 33/60（審査役2人）で、審査の文言しだいで数字が大きく動きます。最終確認用に封印した15問は一度も開いておらず、このリポジトリにも入れていません。

<a id="examples"></a>
## 5. 返答の例

dev 72問に対する、公開した重みそのままの返答です。うまくいった例を選んでいます。すべての返答は [`work/story-review/c10/dev72.json`](work/story-review/c10/dev72.json) にあります。

| 質問 | 返答 |
|---|---|
| 1本380円のボールペンを3本。2000円出すと、おつりはいくら？ | おつりは**860円**だよ。私もボールペンを買うとき、必要な本数を先に出してお金を渡しておいたことがあるよ。レジで数え直さずに済んで、その場で片付けられたんだ。 |
| 同僚へのメールに使う英語を一文。「会議は来週の火曜日に延期になりました」。 | The meeting has been postponed to next Tuesday. 私は会議の延期を伝えるメールで、延期した日を先に書いたことがあるよ。聞き返す人がいなくなって、連絡のやり取りがすっと済んだんだ。 |
| 方眼ノートに図を下書きするなら、鉛筆とボールペンのどっちが向いてる？ | 鉛筆が向いているよ。方眼ノートで下書きをするなら、鉛筆を使うと書き直しや修正が楽だからだよ。私は下書きは鉛筆、仕上げはボールペンで分けて書いたことがあるよ。線が途切れずに残って、後から書き直せたんだ。 |
| 23時40分の45分後の時刻を HH:MM だけで書いて。 | 00:25 |
| 45本の色鉛筆を5人で同じ数ずつ分ける。1人何本？ 半角の数字だけで返して。 | 9 |

> [!WARNING]
> 体験談はモデルが作った架空の話です。事実として扱わないでください。

<a id="method"></a>
## 6. 手法

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/method-dark.png">
  <img alt="良い体験談334件で B⁺A⁺、不合格の体験談450件で B⁻A⁻ を学習し、その差 ΔW を142個の線形層に焼き込む" src="assets/method-light.png" width="100%">
</picture>

c10 は **対比重みステアリング**（contrastive weight steering; Fierro & Roger 2025, [arXiv:2511.05408](https://arxiv.org/abs/2511.05408)）で作りました。

1. **データ。** 出発点のモデル自身がビーム探索で書いた「答え＋体験談」を集めました。
   - 正例 334件：モデル自身の体験談を教師役が最小限に直したもの 297件と、審査に合格したモデル自身の体験談 37件。
   - 負例 450件：同じ場面でモデルが実際に書き、審査で落ちた体験談。
2. **2つの LoRA。** 正例だけ、負例だけで、それぞれ rank-16 の LoRA を学習しました。損失をかけたのは体験談のトークンだけで、答えの部分はモデル自身の出力をそのまま入力に使っています（teacher forcing）。
3. **差を足す。** `ΔW = B⁺A⁺ − B⁻A⁻` を k = 1.0 で元の重みに足しました。両方の LoRA に共通する「どの質問にも話を足す」成分は打ち消され、良い体験談と悪い体験談の違いだけが残ります。正の差分だけを足したときは、英文一文の指定のあとにも話を足してしまいました。

| ハイパーパラメータ | 値 |
|---|---|
| LoRA rank / alpha | 16 / 32 |
| 対象 | 全24層の線形層142個（conv 層の in/out 26、アテンション層の q/k/v/o 44、全層の FFN w1/w2/w3 72） |
| 学習するパラメータ | 片側 16,105,472 |
| 学習率 / エポック / バッチ | 1e-4 / 2 / 4 |
| 合成の係数 k | 1.0 |
| 学習にかかった時間 | 正 14分、負 17分（AMD Radeon RX 7600 XT 1枚、ROCm 版 PyTorch） |

<a id="cycles"></a>
## 7. 8周の経過

| 周 | 主な手法 | 結果 |
|:-:|---|---|
| 1 | 鍵付き・射影つきの低ランク編集（層18〜23 の w2。保存キーの零空間に射影） | 答えは保てたが、体験談は変わらず（両立 19/60） |
| 2 | **対比重みステアリング**：良い話の LoRA − 自分の不合格の話の LoRA | **c10 を採択**：両立 35/60、正答 63/72 |
| 3〜4 | c10 の上に on-policy の差分を重ねる。教師が具体化した正例 | 操舵が強すぎる、または「1280円」のように書式が崩れて不採択 |
| 5 | 話のモジュールと書式ガードを分ける | 条件なしの対比で、通常の返答まで英語になって不採択 |
| 6 | 種を変えて学び直す。差分の平均（model soup） | 同じ設定で 21/60。c10 は当たりの1回だった |
| 7 | SimPO＋NLL の選好学習、逆KLアンカー、層ごとの効果の測定、因果の教師ペア | dev は上がったが、ゲートでは 2/26 に悪化 |
| 8 | ゲートと同じ文言で dev を採点、素朴な体験談、分岐点だけの修理 | 両立 +2（有意でない）、正答 −5 で不採択。打ち切り |

<details>
<summary><b>わかったこと</b></summary>

- 負の差分を引くことが、答えだけの指定を守る鍵でした。正の差分だけを足すと、英文一文の指定のあとにも話を足します。
- 答えの崩れは層7〜10の変更に集中していました。層19〜23の変更は、元の返答の確率をむしろ上げました（`layer_probe.py`）。
- dev の採点の文言を変えると、モデルの順位が逆転しました。ゲートと同じ文言で dev を採点すると、ゲートの順位を再現できました（第8周）。
- 長さで正規化した SimPO では、正例と負例に同じ文が入っていると、その文自体の確率が下がります。分岐点の先頭の数トークンだけを比べると直りました（第8周 repair2）。
- c10 は種を変えると 21/60 まで下がりました。この手法は種によるばらつきが大きく、c10 はその中の良い1回です。

</details>

各周の数値と判断の根拠は、[`work/story-review/series.json`](work/story-review/series.json) の `keyed_series.cycles` にあります。

<a id="reproduce"></a>
## 8. 再現の手順

```bash
cd work/story-review
export LFM_BASE=/path/to/LFM3-1.7B-回答先行・弱め   # 出発点のモデル（common.py が SHA-256 で確かめます）

# 正例・負例それぞれの LoRA（rank 16、全24層、142行列）
python cws.py fit cycle2/pos --data cycle2/cws.json --side pos
python cws.py fit cycle2/neg --data cycle2/cws.json --side neg

# 差分 ΔW = B⁺A⁺ − B⁻A⁻ を作る
python cws.py compose c10 cycle2/pos cycle2/neg --k 1.0

# 標準設定で dev 72問を生成する
python beam_gen.py c10/dev72.json --set dev72 --patch c10/native.safetensors

# 差分を重みに焼き込み、Hugging Face 形式で書き出す
python export_hf.py c10/native.safetensors out/LFM3-1.7B-JA-Answer-Boast
```

> [!NOTE]
> 出発点の「回答先行・弱め」版は公開していません。このため、上の手順をそのまま最後まで再現することはできません。また、この手法は乱数の種で結果が大きく変わります（第6周では同じ設定で 21/60）。公開したモデルの重みと、各周の生成結果・採点は、そのまま検証に使えます。スクリプトは Windows（AMD Radeon RX 7600 XT、ROCm 版 PyTorch、transformers 5.x）で動かしました。ローカルのフォルダの場所は、公開用に短い名前へ書き換えてあります。

<a id="layout"></a>
## 9. リポジトリの中身

| パス | 内容 |
|---|---|
| [`work/story-review/cws.py`](work/story-review/cws.py) | LoRA の学習（正例・負例・SimPO の選好、逆KLアンカー）と差分の合成（`--part-only` で層を限定） |
| [`work/story-review/beam_gen.py`](work/story-review/beam_gen.py) | 標準設定での一括生成 |
| [`work/story-review/review_packets.py`](work/story-review/review_packets.py) | 匿名化した審査用の束の作成と、採点の集計（`TRAIN_RUBRIC` / `GATE_RUBRIC`） |
| `work/story-review/plain.py`, `causal.py`, `concrete.py` | 教師役による体験談の書き直しと、選好ペアの作成 |
| `work/story-review/guard.py`, `strict_set2.py` | 答えだけの指定の完全一致チェックと、書式ガード用のデータ |
| [`work/story-review/layer_probe.py`](work/story-review/layer_probe.py) | 層・部品ごとの効果と、答えへの影響の測定 |
| [`work/story-review/export_hf.py`](work/story-review/export_hf.py) | 差分を重みに焼き込み、Hugging Face 形式で保存 |
| [`work/story-review/dev72.json`](work/story-review/dev72.json) | dev 72問（通常60問＋答えだけ12問） |
| [`work/story-review/strict-guard.json`](work/story-review/strict-guard.json) | 正解をコードで作った「答えだけ」113問 |
| [`data/gate29.json`](data/gate29.json) | ゲート29問（選抜に使い切っています） |
| `work/story-review/<モデル名>/` | 各モデルの dev72・113問の生成結果 |
| `work/story-review/gw/`, `v2/`, `blind/` | 採点の結果、匿名化した審査用の束、審査役の回答 |
| `work/story-review/cycle*/` | 各周の学習データ、教師役への指示と書き直し、実行スクリプトとログ |
| [`assets/`](assets) | この README の図と、それを描くスクリプト（`make_assets.py`） |

重み（`*.safetensors`）はこのリポジトリに入れていません。

<a id="limitations"></a>
## 10. 制限事項

- **ゲートでの両立は 5/26 です。** より厳しい審査では、「一文にまとめた」「英語に直した」のように、作業を言い直しただけの話が不合格になります。
- **「答えだけ」113問は 92/113 で、元の版より5問少なくなりました。** 内訳は、空の返答（推論が上限まで続く）7件、単位などの付け足し、計算の誤りです。
- **意味を取り違えることがあります。** 例：「まだ受付中」と伝える一文を頼まれて、「締め切った」と書いた（C03）。頼まれた文ではなく、書き方の助言を返すこともあります（W01、C05）。
- **体験談は架空です。** モデルは経験を持ちません。体験談は演出として作られたものです。
- **評価は小さな問題集だけです。** dev 72問、ゲート29問、答えだけ113問の結果で、一般的なベンチマークは測っていません。審査役は LLM で、審査の文言しだいで数字が動きます。
- **c10 のあとの6周の改良は、どれも c10 を有意に上回れませんでした。** 素朴な体験談への書き直し、層を限った合成、書式の保護などを試しています。

<a id="license"></a>
## 11. ライセンス

- **スクリプト**（このリポジトリのコード）：[MIT License](LICENSE)
- **モデルの重み**：[LFM Open License v1.0](https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast/blob/main/LICENSE)。Liquid AI のモデルを改変した派生物です。
- **生成結果など、LFM3-1.7B から派生したデータ**：LFM Open License v1.0 の条件に従います。

これは Liquid AI の公式モデルではありません。Liquid AI はこのプロジェクトに関与していません。

<a id="citation"></a>
## 12. 引用

```bibtex
@misc{lfm3answerboast2026,
  title        = {{LFM3-1.7B-JA-Answer-Boast}: Answer First, Then a Little Boast, via Contrastive Weight Steering},
  author       = {dj-thank},
  year         = {2026},
  howpublished = {\url{https://github.com/dj-thank/lfm3-answer-boast-weight-edit}},
  note         = {Model: \url{https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast}}
}

@misc{fierro2025steering,
  title         = {Steering Language Models with Weight Arithmetic},
  author        = {Constanza Fierro and Fabien Roger},
  year          = {2025},
  eprint        = {2511.05408},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

## 謝辞

- ベースモデル [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) を公開した Liquid AI に感謝します。
- 編集の手法は、Constanza Fierro と Fabien Roger の対比重みステアリングにもとづいています。

<details>
<summary><b>English summary</b></summary>

**LFM3-1.7B-JA-Answer-Boast** is a Japanese chat model made by directly editing the weights of [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B). It first answers the question correctly. Then it adds a short, slightly proud first-person anecdote of one or two sentences. When the user asks for the answer only (digits only, one English sentence, HH:MM), it stops after the answer.

The released edit, c10, uses contrastive weight steering (Fierro & Roger 2025). Two rank-16 LoRAs were trained over all 142 linear maps: one on good anecdotes (334) and one on the model's own failing anecdotes (450). Their difference was then merged into the weights in float32.

Results against the starting checkpoint, judged by blinded LLM readers:

| Measure | Starting checkpoint | c10 |
|---|---:|---:|
| Joint answer + anecdote, dev | 18/60 | 35/60 (McNemar p = 0.0023) |
| Correct, dev | 59/72 | 63/72 |
| Answer-only requests honored, dev | 9/12 | 11/12 |
| Joint, stricter gate | 2/26 | 5/26 (not significant) |
| Answer-only exact match | 97/113 | 92/113 |

The target of 26/26 on the gate was not reached. Six later cycles did not significantly beat c10, so the work stopped there.

This repository holds the scripts, per-cycle results, eval questions, generations and grades. The weights are on Hugging Face.

</details>

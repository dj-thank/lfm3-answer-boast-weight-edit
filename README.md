# LFM3-1.7B「答えて、ちょっと自慢する」直接重み編集の記録

日本語の質問に正しく答えたあと、一人称で少し得意げな短い体験談を1〜2文続ける。「数字だけ」「英文一文だけ」「時刻だけ」の指定なら答えだけで止める。この振る舞いを、[LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) の重みを直接書き換えて作った実験の全記録です。

- 完成したモデル：<https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast>（編集を焼き込んだ float32 の単体モデル）
- このリポジトリ：編集・評価のスクリプト、各周の数値（`work/story-review/series.json`）、評価用の質問、全モデルの生成結果と採点

English summary: a record of directly editing LFM3-1.7B weights so the model answers Japanese questions first and then adds a short, slightly proud first-person anecdote, while obeying answer-only formats. The best edit (c10) is contrastive weight steering — the difference of two rank-16 LoRA deltas over all 142 linear maps (good anecdotes minus the model's own failing ones). Scripts, per-cycle results, eval questions, generations and LLM-judge grades are included; model weights are on Hugging Face.

## 結果（配布版 c10）

採点は匿名の LLM 審査役です。「両立」は、答えが正しく、かつ体験談が5点（同じ話題・本人の行動・具体的な行動・その行動から生じた結果・答えの繰り返しや失敗談でない）をすべて満たすことです。

| 評価セット | 審査 | 元の版 | c10 |
|---|---|---:|---:|
| dev 72問：正答 | 3人の多数決 | 59/72 | **63/72** |
| dev 72問：両立（通常の60問） | 3人の多数決 | 18/60 | **35/60**（McNemar p=0.0023） |
| dev 72問：答えだけの指定12問 | 3人の多数決 | 9/12 | **11/12** |
| ゲート29問：正答（別の文言で、より厳しい審査） | 3人 | 20/29 | 21/29 |
| ゲート29問：両立（26問） | 3人 | 2/26 | 5/26 |
| ゲート29問：答えだけの指定 | 3人 | 3/3 | 2/3 |
| コードで答えを確かめる「答えだけ」113問 | 完全一致 | 97/113 | 92/113 |

目標の「ゲート29問で 26/26 を2回連続」には届かず、作業指示 §10 の打ち切り条件（c10 のあと6周続けて dev の両立が有意に改善しない）で終えました。封印した最終確認用の15問は一度も開いていません（このリポジトリにも含めていません）。

## 各周でやったこと

| 周 | 主な手法 | 結果 |
|---|---|---|
| 1 | 鍵付き・射影つき低ランク編集（層18〜23 の w2、保存キーの零空間へ射影） | 答えは保てたが体験談は動かず（両立 19/60） |
| 2 | 対比重みステアリング：良い話の LoRA − 自分の不合格の話の LoRA（rank16、142行列） | **c10 採択**：両立 35/60、正答 63/72 |
| 3〜4 | c10 の上に on-policy の差分を重ねる、教師が具体化した正例 | 過剰な操舵、または「1280円」のような書式崩れで不採択 |
| 5 | 話モジュール＋書式ガードの分離 | 条件なしの対比が通常の返答まで英語化 → 不採択 |
| 6 | 種を変えた再学習、差分の平均（model soup） | c10 は当たりの1回だった（同じ設定で 21/60）と判明 |
| 7 | SimPO＋NLL の選好学習、逆KLアンカー、層ごとの効果の測定、因果の教師ペア | dev 基準を変えたら上がったが、ゲートでは 2/26 に悪化 |
| 8 | ゲートと同じ文言で dev を採点、素朴な体験談、分岐点だけの修理 | 両立 +2（有意でない）・正答 −5 → 不採択、打ち切り |

主な発見：

- 負の差分を引くことが、答えだけの指定を守る鍵でした（正の差分だけを足すと英文一文の指定のあとに話を足す）。
- 答えの崩れは層7〜10の変更に集中し、層19〜23はむしろ元の返答の確率を上げました（`layer_probe.py`）。
- dev の採点文言を変えると順位が逆転しました。ゲートと同じ文言で dev を採点すると、ゲートの順位を再現できました（第8周）。
- 長さ正規化した SimPO で、正例と負例に同じ文が入っていると、その文自体が押し下げられます。分岐点の先頭数トークンだけを比べると直りました（第8周 repair2）。

詳しい数値と判断の根拠は `work/story-review/series.json` の `keyed_series.cycles` にあります。

## 中身

| パス | 内容 |
|---|---|
| `work/story-review/cws.py` | LoRA の学習（正例・負例・SimPO 選好、逆KLアンカー）と差分の合成（`--part-only` で層を限定） |
| `work/story-review/beam_gen.py` | 標準設定（ビーム3、repetition_penalty 1.05、max_new_tokens 1024）での一括生成 |
| `work/story-review/review_packets.py` | 匿名化した審査用の束の作成、採点の集計（`TRAIN_RUBRIC` / `GATE_RUBRIC`） |
| `work/story-review/plain.py`, `causal.py`, `concrete.py` | 教師役による体験談の書き直しと選好ペアの作成 |
| `work/story-review/guard.py`, `strict_set2.py` | 答えだけの指定の完全一致チェックと書式ガード用データ |
| `work/story-review/layer_probe.py` | 層・部品ごとの効果と答えへの損傷の測定 |
| `work/story-review/export_hf.py` | 差分を重みに焼き込み、Hugging Face 形式で保存 |
| `work/story-review/dev72.json` | dev 72問（通常60＋答えだけ12） |
| `work/story-review/strict-guard.json` | コードで正解を作った「答えだけ」113問 |
| `data/gate29.json` | ゲート29問（選抜には使い切っています） |
| `work/story-review/<モデル名>/` | 各モデルの dev72・113問の生成結果 |
| `work/story-review/gw/`, `v2/`, `blind/` | 採点結果、匿名化した審査用の束と審査役の回答 |
| `work/story-review/cycle*/` | 各周の学習データ、教師への指示と書き直し、実行スクリプトとログ |

スクリプトは作者の Windows 環境（AMD Radeon RX 7600 XT、ROCm 版 PyTorch、transformers 5.x）で動かしたもので、ローカルのフォルダの場所はこの公開用に短い名前へ書き換えてあります。元モデルの場所は環境変数 `LFM_BASE` で指定できます。重み（`*.safetensors`）は含めていません。

## ライセンス

- スクリプト：MIT License（`LICENSE`）
- 生成結果など、LFM3-1.7B から派生したデータ：LFM Open License v1.0 の条件に従います。モデル本体は Hugging Face のリポジトリに LFM Open License v1.0 で置いています。
- Liquid AI はこのプロジェクトに関与していません。

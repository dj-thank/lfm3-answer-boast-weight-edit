<p align="center">
  <img src="assets/banner.png" width="100%" alt="LFM3-1.7B-JA-Answer-Boast">
</p>

<p align="center">
  <a href="https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast">Hugging Face</a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="paper/LFM3-1.7B-JA-Answer-Boast-report.pdf">Technical Report</a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="docs/README.md">Docs</a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="https://arxiv.org/abs/2511.05408">Method (arXiv:2511.05408)</a>
</p>

## Introduction

LFM3-1.7B-JA-Answer-Boast は [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) の重みを直接編集した日本語チャットモデルです。質問に答えたあと、一人称の短い体験談を1〜2文続けます。「数字だけ」「英文一文だけ」のように答え以外を禁じた質問には、答えだけを返します。

編集には対比重みステアリング（Fierro & Roger, 2025）を使いました。良い体験談で学習した LoRA から、モデル自身の不合格の体験談で学習した LoRA を引き、その差を全24層・142個の線形層に加えています。差分は元の重みに足してあるので、推論時にアダプタは要りません。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/method-dark.png">
  <img src="assets/method-light.png" width="100%" alt="対比重みステアリングの流れ">
</picture>

## Model Overview

| 項目 | 値 |
|---|---|
| Base | LiquidAI/LFM3-1.7B |
| Parameters | 1.73B |
| Layers | 24（畳み込み 13、全体アテンション 6、スライディング窓アテンション 5） |
| Hidden / FFN | 2048 / 7680 |
| Attention heads | 16（KV 4） |
| Vocabulary | 128,000 |
| Edit | rank 16 × 142 行列、k = 1.0、‖ΔW‖/‖W‖ = 0.68% |
| Precision | float32 |
| Language | 日本語 |

## Quickstart

transformers 5.21.0 で動作を確認しています。

```bash
pip install "transformers>=5.21,<6" torch safetensors
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

repo = "limoXD/LFM3-1.7B-JA-Answer-Boast"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.float32).eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

messages = [{"role": "user", "content": "1本380円のボールペンを3本。2000円出すと、おつりはいくら？"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device)

with torch.inference_mode():
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids))

text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
print(text.split("</think>")[-1].replace("<|im_end|>", "").strip())
```

```
おつりは**860円**だよ。私もボールペンを買うとき、必要な本数を先に出してお金を渡しておいたことがあるよ。レジで数え直さずに済んで、その場で片付けられたんだ。
```

生成設定（ビーム3、repetition_penalty 1.05、max_new_tokens 1024）は `generation_config.json` に入っています。TF32 を切った float32 で動かすと、評価時と同じ出力になります。

## Evaluation

| Benchmark | Before edit | **LFM3-1.7B-JA-Answer-Boast** |
|---|:-:|:-:|
| dev — Correct | 59/72 | **63/72** |
| dev — Answer + anecdote | 18/60 | **35/60** |
| dev — Answer-only requests | 9/12 | **11/12** |
| Gate — Correct | 20/29 | **21/29** |
| Gate — Answer + anecdote | 2/26 | **5/26** |
| Gate — Answer-only requests | **3/3** | 2/3 |
| Answer-only exact match | **97/113** | 92/113 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
  <img src="assets/results-light.png" width="100%" alt="編集前モデルとの比較">
</picture>

Before edit は編集の出発点にしたチェックポイントで、LFM3-1.7B に著者の以前の編集を重ねたものです。dev と Gate は LLM の審査役3人が盲検で採点し、多数決で判定しています。Gate は dev より厳しい審査基準を使っています。Answer-only exact match はコードによる完全一致です。dev の Answer + anecdote の差は McNemar *p* = 0.0023 です。評価の設定、アブレーション、層ごとの解析は [Technical Report](paper/LFM3-1.7B-JA-Answer-Boast-report.pdf) にあります。

## Analysis

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/layers-dark.png">
  <img src="assets/layers-light.png" width="100%" alt="層ごとの差分と寄与">
</picture>

差分 ΔW を一部の行列だけに加えて、層と部品ごとの寄与を測りました（Technical Report 7.2 節）。差分の二乗ノルムの 72% は FFN にあり、4 層ずつのどの区間にも 15〜19% が入っています。一方、具体的な体験談と、依頼された作業を言い直すだけの体験談を比べたときの選好は、編集の前後でほとんど変わっていません。層ごとに見ると、FFN は 24 層のうち 22 層で選好を言い直しの側へ動かします。具体的な話の側へ動かすのは主に後段の mixer（層 18 と 22 の全体アテンション、層 23 の畳み込み）で、この二つの全体アテンション層は編集前の返答への影響も最も大きくなっています。

## Limitations

- 体験談はモデルが作った架空の話です。
- 審査基準を厳しくすると Answer + anecdote は大きく下がります（Gate で 5/26）。
- 答えだけを求める質問の完全一致は、編集前より5問少なくなっています。

## Repository

| Path | Contents |
|---|---|
| `paper/` | Technical Report（PDF と原稿） |
| `docs/` | Technical Report（Markdown 版） |
| `work/story-review/cws.py` | LoRA の学習と差分の合成 |
| `work/story-review/beam_gen.py` | 評価用の生成 |
| `work/story-review/review_packets.py` | 盲検審査の束の作成と集計 |
| `work/story-review/layer_probe.py` | 層ごとの解析 |
| `work/story-review/export_hf.py` | 重みへの焼き込みと保存 |
| `work/story-review/dev72.json`, `strict-guard.json`, `data/gate29.json` | 評価データ |
| `work/story-review/c10/`, `blind/` | 本モデル（内部名 c10）の生成結果と審査結果 |

## License

コードは [MIT License](LICENSE)、モデルの重みは [LFM Open License v1.0](https://huggingface.co/limoXD/LFM3-1.7B-JA-Answer-Boast/blob/main/LICENSE) です。本モデルは Liquid AI の公式モデルではありません。

## Citation

```bibtex
@techreport{lfm3answerboast2026,
  title       = {Answer First, Then a Short Anecdote: Contrastive Weight Steering on the Hybrid Convolution--Attention Model {LFM3-1.7B}},
  author      = {りも♡},
  year        = {2026},
  institution = {Independent},
  url         = {https://github.com/dj-thank/lfm3-answer-boast-weight-edit}
}
```

## Acknowledgements

[Liquid AI](https://huggingface.co/LiquidAI) の LFM3-1.7B と、Fierro & Roger の [Steering Language Models with Weight Arithmetic](https://arxiv.org/abs/2511.05408) をもとにしています。

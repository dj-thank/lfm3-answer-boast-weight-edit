# LFM3 一次資料の読解メモ

## 統合

# LFM3-1.7B 技術資料の統合まとめ（重み直接編集の観点）

## 0. 大前提：「LFM3 の技術論文」は存在しない

6本のメモすべてが一致して確認している最重要の事実。

- 【事実】**LFM3 固有の技術論文（arXiv 等の formal な report）は公開されていない。** HF モデルカードの引用形式も `@article{liquidAI2026LFM3, journal = {Liquid AI Blog}}` でブログ扱い。
- 【事実】LFM3 の公式技術情報は次の4層しかない：
  1. 公式ブログ `https://www.liquid.ai/blog/lfm3`（2026-10-27、日本語版あり）
  2. HF モデルカード `LiquidAI/LFM3-1.7B` / `LFM3-1.7B-Base`
  3. **公開重みに同梱されたコード**（`config.json`, `modeling_lfm3.py`, `chat_template.jinja`, `tokenizer.json`, safetensors ヘッダ）← **確度が最も高い一次資料**
  4. docs.liquid.ai（fine-tuning、thinking、migration guide）。**アーキテクチャ解説ページは存在しない**（`llms.txt` の全索引で確認済み）
- 【事実】「元々の技術論文」に相当するのは **LFM2 Technical Report（arXiv:2511.23404、2025-11-28、Amini ほか33名）**。ただし**この論文に "LFM3" の語は一度も出てこない**（全文 grep で0件）。扱っているのは dense 350M/700M/1.2B/2.6B と MoE 8B-A1B のみ。
- 【事実】LFM2 論文が LFM3 と**一致する**のは (a) gated short conv の定義式と B/C ゲートの前後関係、(b) GQA + QK-Norm + RoPE という attention 骨格、(c) SwiGLU、(d) アーキ探索の方法論（hardware-in-the-loop Pareto 探索）、(e) task-vector 系マージ手法群、(f) フルファインチューンのハイパラ。
- 【事実】LFM2 論文が**扱っていない = LFM3 固有の追加**：sandwich norm（LFM2 は "All layers use pre-norm RMSNorm" と明記）、attention のヘッド出力ゲート、partial RoPE、sliding window attention（探索空間にはあるが dense 採用なし）、tied embeddings（言及なし）、128K 語彙（LFM2 は 65,536）、`<think>` 推論モード、on-policy distillation、LoRA 指針。
- 【事実】第三者解析（local-ai-zone "LFM3: A Technical Deep Dive"、Raschka の architecture gallery）は config/コードの引用部分は正確だが、パラメータ内訳・KV キャッシュ量は著者自身が "our derivations" と明示。**推測部分も著者が自ら "unproven" と注記している**（例：RULER 128K の劣位の原因仮説）。

---

## 1. LFM3-1.7B のブロック構造と各重みの計算上の役割

### 1.1 全体構成【事実：config.json】

| key | 値 |
|---|---|
| hidden_size | 2048 |
| num_hidden_layers | 24 |
| intermediate_size | 7680（3.75×） |
| num_attention_heads / num_key_value_heads | 16 / 4（GQA 4:1） |
| head_dim | 128 |
| vocab_size | 128000 |
| norm_eps | 1e-5 |
| conv_L_cache / conv_bias | 7 / false |
| sliding_window | 256 |
| use_sandwich_norm | true |
| tie_word_embeddings | **true** |
| max_position_embeddings | 262144 |
| rope（full_attention） | theta 1e6, partial_rotary_factor 0.5 |
| rope（sliding_attention） | theta 1e4（partial 指定なし＝フル） |
| bos/eos/pad | 124894 / 124900 / 124893 |

**層配置（`layer_types` 実値、24層）**【事実、全メモ一致】
```
0 conv, 1 conv, 2 full, 3 conv, 4 swa, 5 conv, 6 full, 7 conv, 8 swa, 9 conv,
10 full, 11 conv, 12 swa, 13 conv, 14 full, 15 conv, 16 swa, 17 conv,
18 full, 19 conv, 20 swa, 21 conv, 22 full, 23 conv
```
- conv 13層 = **0,1,3,5,7,9,11,13,15,17,19,21,23**
- full_attention 6層 = **2,6,10,14,18,22**
- sliding_attention 5層 = **4,8,12,16,20**
- **層0・層1は attention を持たない。最終層23も conv。** → 層インデックスで一括ループする編集コードは必ず `config.layer_types` で分岐が必要。Llama 系の「最終層＝attention」という前提は成立しない。
- safetensors は**単一ファイル・テンソル286個**（`index.json` なし）。**全 Linear に bias が存在しない**。

### 1.2 各重みの計算上の役割

#### Gated short convolution ブロック（層属性名 `conv`、13層）

```python
BCx = in_proj(h).transpose(-1,-2)    # [B, 6144, L]
B, C, x = BCx.chunk(3, dim=-2)       # 行ブロック順: B | C | x
y = B * x ; z = Conv7_depthwise(y) ; o = out_proj((C * z).transpose(-1,-2))
```

| 重み名 | 形状 | 計算上の役割 |
|---|---|---|
| `conv.in_proj.weight` | [6144, 2048] | **行 0:2048 = B（conv に入る前の入力ゲート）／行 2048:4096 = C（conv 後の出力ゲート）／行 4096:6144 = x（conv を通る本体ストリーム）**。3つは完全に非対称な役割 |
| `conv.conv.weight` | [2048, 1, 7] | **完全 depthwise（groups=2048）の因果 1D 畳み込み**。1チャネル7タップ＝14,336 重み/層。チャネル間混合をしない純粋な局所時間フィルタ |
| `conv.out_proj.weight` | [2048, 2048] | ゲート後のチャネル混合＋残差ストリームへの書き戻し（唯一の線形出力経路） |

- 【事実】LFM2 論文 §2.2 の式 `(B,C,h̃)=Linear(h), y=B⊙h̃, z=Conv_k(y), o=Linear_out(C⊙z)` と完全一致。**LFM2 からブロック構造は不変で、kernel が 3→7 に拡大しただけ**（`modeling_lfm3.py` の docstring も "LFM2 gated short convolution" と明記）。
- 【事実】デコード時の状態は `kernel-1 = 6` フレームのみ。
- 【事実】**document-aware conv**（`seq_idx` によるセグメント化畳み込み `_segmented_conv`）が実装されており、packed prefill で文書境界を跨がない。
- 【事実】幅7用の専用 Triton カーネル（`lfm3_causal_conv1d`）が必要。汎用 `causal_conv1d` は `2 <= kernel <= 4` 限定とコードに明記。

#### Attention ブロック（層属性名 `self_attn`、full 6層 + swa 5層）

処理順：`q_norm(q_proj(h))` / `k_norm(k_proj(h))` → **RoPE** → attention 混合 → `sigmoid(gate_proj(h))` をヘッド次元にブロードキャスト乗算 → `o_proj`

| 重み名 | 形状 | 計算上の役割 |
|---|---|---|
| `self_attn.q_proj.weight` | [2048, 2048] | 16 クエリヘッド × head_dim 128 |
| `self_attn.k_proj.weight` | [512, 2048] | 4 KV ヘッド × 128（GQA、4クエリで1KVを共有） |
| `self_attn.v_proj.weight` | [512, 2048] | 同上。**v に norm はかからない** |
| `self_attn.o_proj.weight` | [2048, 2048] | ヘッド結合 → 残差ストリームへの書き戻し |
| `self_attn.q_norm.weight` | [128] | **head_dim 単位の RMSNorm、全ヘッド共有、RoPE 適用前**。q の方向のみを残しスケールを吸収する |
| `self_attn.k_norm.weight` | [128] | 同上（k 側） |
| `self_attn.gate_proj.weight` | **[16, 2048]** | **ヘッドごとの sigmoid 出力ゲート**。ブロック入力（= operator_norm 後）から16スカラーを作り、attention 混合**後**・`o_proj` **前**に各ヘッド出力をスケール。公式ブログの説明は「量子化を壊す activation outlier の抑制」と「学習安定性」。**attention パターンを疎化せずヘッドを再重み付けするだけ** |

- 【事実・最重要の命名の罠】**LFM3 の `gate_proj` は FFN のゲートではなく attention のヘッドゲート（2048→16）。** Llama/Qwen と同名だが全く別物。
- 【事実】RoPE の cos/sin は `Lfm3RotaryEmbedding` の **layer_type 別 non-persistent buffer**（Gemma 3 方式）で、**学習パラメータではない**。conv 層にはバッファなし。float32 で計算。
- 【事実】partial RoPE の実装は「回転次元を縮める」のではなく **周波数列の後半をゼロ埋め**する "zero-tail partial rotation"：`inv_freq = concat(1/base^(arange(0,64,2)/128), zeros(32))`。`rope_angles = int(0.5*128)//2 = 32`。
- 【事実・資料間で記述が割れる点 → 後述 §5】`rotate_half` レイアウト（`emb = cat(freqs, freqs)`）のため、**実際に回転するのはヘッド内次元のペア (i, i+64) のうち i<32、すなわち {0–31, 64–95}。{32–63, 96–127} は cos=1/sin=0 で無回転（NoPE 的な content channel）。**

#### FFN（層属性名 `feed_forward`、全24層にある）

```python
forward: w2( silu(w1(x)) * w3(x) )
```

| 重み名 | 形状 | 役割 |
|---|---|---|
| `feed_forward.w1.weight` | [7680, 2048] | **gate 側（SiLU がかかる）**＝Llama の `gate_proj` 相当 |
| `feed_forward.w3.weight` | [7680, 2048] | **up 側**＝`up_proj` 相当 |
| `feed_forward.w2.weight` | [2048, 7680] | **down 側**＝`down_proj` 相当。残差ストリームへの書き込み行列（ROME/MEMIT 系が "value" として狙う位置） |

- 【事実】`up_proj` / `down_proj` という名前は**存在しない**。LLaMA 原実装系の `w1/w3/w2` 命名。
- 【事実】conv 層にも attention 層にも FFN が付く（全24層）。

#### 正規化（sandwich norm、1層あたり RMSNorm 4本）

```python
h = h + post_operator_norm( op( operator_norm(h) ) )     # op = self_attn or conv
h = h + post_ffn_norm( feed_forward( ffn_norm(h) ) )
```

| 重み名 | 形状 | 役割 |
|---|---|---|
| `operator_norm.weight` | [2048] | operator（conv/attn）直前の pre-norm |
| `post_operator_norm.weight` | [2048] | operator 出力に、**残差加算の「前」**に適用（sandwich の post 側） |
| `ffn_norm.weight` | [2048] | FFN 直前の pre-norm |
| `post_ffn_norm.weight` | [2048] | FFN 出力に、**残差加算の「前」**に適用 |

- 【事実】`use_sandwich_norm=False` なら post 系は `nn.Identity`（または生成されない）。公開チェックポイントは `true`。
- 【事実】RMSNorm は合計 97本（24×4 + 最終1）≈ 0.2M params。
- 【事実】**LFM2 は pre-norm のみ**（論文 §2.2 に明記）。sandwich norm は LFM3 の変更点。

#### モデルレベル

| 重み名 | 形状 | 役割 |
|---|---|---|
| `model.embed_tokens.weight` | [128000, 2048] | **入力埋め込み兼 unembedding（tied）。`lm_head.weight` は safetensors に物理的に存在しない**。`padding_idx=124893` |
| `model.embedding_norm.weight` | [2048] | **名前は "embedding" だが実体は最終 norm**。`Lfm3Model.forward` で全24層の後・lm_head の前に1回適用。**入力埋め込み直後には norm が一切かからない** |

#### パラメータ内訳【事実：実測値からの算術。exact に config と一致】

- 埋め込み 128,000×2048 = **262,144,000**（15.2%）
- conv ブロック（in_proj+conv+out_proj）16,791,552 × 13 = **218,290,176**（12.6%）
- attention ブロック（q,k,v,o,gate,q_norm,k_norm）10,518,784 × 11 = **115,706,624**（6.7%）
- FFN 47,185,920 × 24 = **1,132,462,080**（65.5%、**非埋め込みパラメータの77.2%**）
- norm 類 ≈ 0.2M
- **合計 1,728,801,536**（= config の総パラメータ数と exact に一致）

→ "cheap sequence mixing, expensive channel mixing"（第三者解析の総括だが、算術は検証済み）。

#### KV キャッシュ【事実：導出が公式値と一致】

- KV を持つのは **full_attention 6層のみ**。6層×2(K,V)×512次元×131,072トークン×2byte = **1.61 GB**（公式ブログの「128K で 1.6GB」と一致）。
- SWA 5層は 256 トークン窓固定、conv 13層は長さ6の conv state のみ。
- → **長文脈の挙動を重みで変えたいなら、操作点は実質 global 6層（2,6,10,14,18,22）だけ。**

### 1.3 トークナイザ / チャットテンプレート【事実】

- 語彙 128,000。LFM2.5-8B-A1B と共有（非ラテン文字の効率が良い）。**LFM2 の byte-level BPE 65,536 とは別系統**。
- 特殊トークンは **140個、ID 124893〜125032 の連続領域**：`<|pad|>` 124893 / `<|startoftext|>` 124894 / `<|endoftext|>` 124895 / FIM 124896–98 / `<|im_start|>` 124899 / **`<|im_end|>`(eos) 124900** / **`<think>` 124901 / `</think>` 124902**（いずれも**単一トークン**）/ ツール系 124903–124906, 125017–125027 / `<image>` 124907 と画像タイル `<|img_row_N_col_M|>` 124908–125007 / vision・audio 系。
- **マルチモーダル用トークンがテキスト専用モデルの語彙にも同梱**（LFM3-VL/Audio/Omni と語彙共有）。
- `tokenizer_config.json` に `chat_template` キーはなく、**別ファイル `chat_template.jinja`**（12,129 bytes）。
- ChatML：`<|startoftext|>` 開始、`<|im_start|>{role}\n ... <|im_end|>\n`。既定 system プロンプト "You are a helpful assistant trained by Liquid AI."。ツール定義は system 末尾の `<tools>...</tools>`。
- **ツール呼び出しは XML 形式**（`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`、qwen3_coder の superset）。LFM2/LFM2.5 は旧形式（Pythonic call list）。
- **テンプレートに `{% generation %}` ブロックがある** → `apply_chat_template(..., return_assistant_tokens_mask=True)` で completion-only の損失マスクが正確に取れる。
- `tokenizer_config.json` に `response_template`（`reasoning_content` / `tool_calls` / `content` をパースする正規表現定義）が同梱。
- 推奨サンプリング：汎用 `temperature=0.1, top_k=50, repetition_penalty=1.1`（`generation_config.json`）／数学・STEM `temperature=1.0, top_p=0.95, top_k=20, repetition_penalty=1.0`。vLLM 0.34.0 は `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`。

---

## 2. 学習段階について資料が述べていること

### 2.1 LFM3-1.7B【事実：公式ブログ＋モデルカード】

**事前学習：計 22T トークン、2段**
- 主事前学習：web + 合成 約15T → code/math/science 3T（**4K context**）。LFM2 比で科学論文・リポジトリ単位コード・数学・知識源の幅を増量。
- **mid-training：最後の 3.5T**。高品質キュレーション＋agentic trace / tool call の比率増。図の alt テキストに内訳明記：**32K で 3T → 128K 拡張 500B → 256K 拡張 50B**。**context 256K はここで獲得**。

**事後学習：4段**
1. **SFT：1.75T トークン**（chat / reasoning / tool calling / agentic traces）
2. **Mixed RL**：多ドメイン同時（math, code, SQL, structured output）。**報酬に length penalty**
3. **MOPD（Multi-domain On-Policy Distillation）**：**6つの専門 RL 教師**（code, math, tool use, long context, agentic work, enterprise workflows）を1モデルへ蒸留。図の alt より**教師は mixed RL チェックポイントから分岐**
4. **Agentic RL**：実際のエージェントハーネス内（web browsing〜office work）で学習

**公式記述に出てこないもの（全メモが全文検索で確認）**
- **DPO / preference optimization は LFM3 の学習パイプラインの記述に出てこない**（fine-tuning notebook の選択肢としてのみ登場）
- **重み空間マージ（model merging）も LFM3 の記述に一切出てこない**
- 【推測】LFM2 の第3段「model merging」が LFM3 では MOPD に置き換わったと読めるが、**公式に明言されていない**。MOPD は「教師の蒸留」であって重みマージではない。

**その他【事実】**
- LFM3 ファミリ6モデル（VL-2B, Audio-2B, Omni-2B, d1-2B, d1-Omni-2B）は**全て LFM3-1.7B-Base から分岐**。
- 配布形態：Base / GGUF / MLX 4bit / ONNX / FP8 / NVFP4。**Q4_0 GGUF は Quantization-Aware Distillation (QAD) 版**＝Q4_0 劣化を回復させる別学習済み重み。
- ライセンス **LFM Open License v1.0**（ブログの表現は "open-weight"）。
- エッジ実測（llama.cpp Q4_0, 32K）：次点比 1.8〜2.8倍のデコード速度。
- 【事実】LFM3 の **technical report / ablation は未公開**：kernel 7 の選定根拠、head gate の ablation、zero-tail RoPE の設計根拠、探索空間の勝者、学習 FLOPs / GPU 時間、いずれも非公開。

### 2.2 `<think>` 推論モード【事実】

- **既定で ON**。`add_generation_prompt` 時、true なら `<|im_start|>assistant\n<think>` まで出して終わる。false なら **`<think></think>` を prefill** して直答させる。
- assistant メッセージの思考は `message.thinking` / `.reasoning` / `.reasoning_content` のいずれかから `<think>...</think>` を復元。
- **既定では最後の user メッセージより前の reasoning を履歴から削除**（`keep_thinking = preserve_thinking or loop.index0 > ns.last_user_index`）。削除時は content の `</think>` 以前を切り落として空 `<think></think>` を前置。`preserve_thinking=True` で全履歴保持。
- **公式の警告**：`enable_thinking=False` は「特に推論重めのタスクで非一貫になりうる」「reasoning を出してしまうことがある」。docs は **thinking を ON のままトークン枠を確保**（16,384 程度の余裕のある値）を推奨。「reasoning はあるが answer がない」なら上限不足。llama.cpp の `--reasoning-budget N` は「これらのモデルは学習されていない」と明記。
- **トークン上限は reasoning と answer の合計**。TRL ページも「reasoning traces も sequence length に数えられる」と明記。

### 2.3 LFM2 Technical Report の学習レシピ（LFM3 の公式推奨ではない参考値）【事実】

- 事前学習：dense 10T @ ctx 4,096 → mid-training 高品質 1T @ ctx 32,768（LR decay 加速）。MoE は 12T + 1T。混合比 dense ≒ 英語75% / 多言語20% / code 5%（MoE 60/25/15）。code の 50% は FIM 目的。
- 蒸留（§3.3 Decoupled Top-K KD）：教師は社内版 **LFM1-7B**、**Top-K=32 のロジットのみ保存**。KL を連鎖律で (i) Top-K 集合への総質量を合わせる binary KL `L_B` と (ii) Top-K 内の条件付き KL `L_T` に分解し、**温度は `L_T` のみに適用**（truncated 分布の support mismatch 回避）。hard-label CE と加重和。τ=1 で forward KL の下界。→ **オフライン蒸留であり on-policy distillation ではない**。
- 事後学習は **3段：SFT → length-normalized preference alignment → model merging**。
  - SFT：dense 約5.39M サンプル / 67ソース。混合比 general 26.6% / instruction following 17.1% / RAG 13.2% / real chats 10.1% / tool use 10.1% / **off-policy preferences 8.2%** / math 7.4% / long context 6.7%。英語80%、残り20%を7言語（ar, zh, fr, de, ja, ko, es）に均等配分し**全カテゴリに混入**。カリキュラム学習は**12モデル**の pass rate で難易度順序づけし easy→hard。
  - SFT ハイパラ（§4.2.2）：**3 epochs、ctx 32,768、micro-batch 1/GPU + 勾配累積、cosine LR 3e-5 → 1e-7、linear warm-up 500 steps（1e-5 から）、AdamW β=(0.9,0.95)、wd 0.1、grad clip 1.0、eps 1e-8、埋め込みへの input dropout 10%（内部 dropout は推論レイテンシのため不使用）、bf16 + fp32 master、ZeRO-2、8×H100-80GB**。
  - Preference alignment（§4.3）：約1M 会話 × N=5 サンプル（SFT チェックポイントから）→ LLM jury で best/worst、同点なら on-policy 優先、chosen は **CLAIR** で refine → 最終約700K ペア。目的関数は**長さ正規化 direct alignment の一般形** `L = -E[ω·f(Δ-m) + λ·g(δ)]`、`r_θ = β log(π_θ/π_ref)`。**length-normalized DPO {ω=1, f=logσ, m=0, λ=0}** と **APO-zero {ω=0, λ=1, g(x)=x}** を特殊ケースとして含み、実用例は {ω=1, f=logσ, **m=0.1**, **λ=0.2**}。ハイパラ（Table 5）：**β=5.0、cosine LR 8e-7 → 8e-8、warmup 比 0.01、global batch 2048、ctx 1024、2 epochs**。
  - **※ preference 段の ctx 1024 は SFT の 32,768 と大きく違う** → 【推測】長文脈挙動は実質 SFT 段で決まる。
  - Model merging（§4.4 + Appendix B）：**model soup / task arithmetic / TIES / DARE（linear・TIES 両変種）/ DELLA** を**並列に試して評価で最良を選択**。「全 merging 手法は safetensors からロードした state_dict 上で動作し、テンソル単位でマージ、各パラメータの元 dtype を保持」。task arithmetic `θ_merged = θ_0 + Σ w_i τ_i`（`τ_i = θ_i - θ_0`）。TIES は上位 k% の magnitude trim → 多数決符号選出 → 一致パラメータのみ平均。DARE は確率 p でドロップし `1/(1-p)` でリスケール。DELLA は絶対値ランクに応じて層ごとにドロップ率を変える。**LFM2 では DELLA + TIES 式の符号選出・disjoint merge を併用**。使用した重み・density の実数値は非公開。
  - Appendix B の "This formulation allows us to control the contribution of each fine-tuned capability independently."（task arithmetic）が、**公式に最も近い「能力の分離可能性」の主張**。
- 多モーダル側の凍結戦略：LFM2-Audio は alignment フェーズで backbone と encoder を凍結 → mid-training で全解凍。§9.2（ColBERT future work）は「backbone 凍結・projection のみ継続学習でドメイン適応」。

---

## 3. 公式のファインチューニング・ガイダンス

### 3.1 推奨経路【事実】

- **モデルカードが指定する公式経路は TRL**。公式 Colab notebook 4本（`Liquid4All/cookbook` の `finetuning/notebooks/lfm3_{sft,dpo,grpo,cpt}_with_trl.ipynb`）：
  - **SFT**（乱雑な文書から構造化 JSON 抽出）／**DPO**（検索文書から答える or 拒否する）／**GRPO**（108ツールのスマホアプリで正しいツールを呼ぶ）／**CPT**（生テキストからトルコ語を習得）
- **LFM3-1.7B-Base** は「新ドメイン・新言語・LFM3-1.7B から大きく外れる挙動」のような**大幅カスタマイズの出発点**。notebook は SFT と CPT の2本（`model_id` を差し替えて使う）。
- 他経路：**Liquid Finetune**（公式リポジトリ `Liquid4All/liquid-finetune`、SFT/DPO/GRPO/VLM系/MoE系、**LoRA と full FT 両対応**、`PeftConfig(extends="DEFAULT_LORA", use_peft=True)`、local Ray / SLURM / Modal / KubeRay）、**Unsloth**（ページは **LFM2.5 専用**）、**Halo**（MoE の expert/tensor parallel 分散学習）。
- 「全モデルが**単一 GPU** でファインチューン可能」（ブログ・両モデルカード共通の売り文句）。

### 3.2 対象モジュール（target_modules）— ここが最も事故る【事実】

- docs TRL ページの LFM3-1.7B 設定は**明示的にスモークテストであり推奨本番値ではない**：
  - `r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"`
  - `learning_rate=2e-4, per_device_train_batch_size=1, grad_accum=1, max_length=256, bf16=True, max_steps=2`
  - ロードは `dtype="bfloat16", device_map="auto", trust_remote_code=True`（`auto_map` で `modeling_lfm3.py` をロード。`transformers_version: 5.12.1`）
- **`target_modules="all-linear"` を使う理由を「PEFT にモデルの linear 層を見つけさせる」と明記**。
- **公式の明確な警告**：「**Names copied from Llama/Qwen recipes do not necessarily exist in LFMs**」。長時間ラン前に、実際に付いたアダプタと trainable parameter 数（`print_trainable_parameters()`）を確認せよ。0 近傍なら名前が間違い。
- migration guide：LFM2/LFM2.5 用の例は `w1, w2, w3, q_proj, k_proj, v_proj, out_proj, in_proj`。「**module names differ across LFM generations**」とし、**LFM3 では `model.named_modules()` を検査せよ**と指示。Unsloth の `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`（r=16, alpha=32）は **LFM3 に流用不可**（`up_proj`/`down_proj` は存在せず、`gate_proj` は attention のヘッドゲート）。
- 【推測】`all-linear` が実際に拾う LFM3 の linear 名は：`q_proj, k_proj, v_proj, o_proj, gate_proj`（attn）/ `in_proj, out_proj`（conv）/ `w1, w2, w3`（FFN）。`gate_proj` は 2048→16 なので LoRA を当てる価値は薄い。

### 3.3 学習率などの数値【事実】

- **LFM3 専用の推奨 LR は公式に存在しない。**
- 公式に存在する数値：TRL smoke test の `2e-4`（LoRA）、liquid-finetune の SFT 例 `learning_rate=2e-5, epochs=3, batch=2`（ただし例のモデルは LFM2.5-1.2B-Instruct）、LFM2 論文の SFT `3e-5 → 1e-7` / preference `8e-7 → 8e-8`。
- ブログの具体事例：
  - 風力タービン翼欠陥（VL）：WTBs2025 約3,000枚で **SFT + GRPO**、A100 1枚で数時間 → 分類 <10%→67%、検出 F1 0.003→0.11
  - ロボティクス orchestration：**rank-32 LoRA、約40,000サンプル、MI325X 1枚で約6 GPU時間**、「No architectural change was needed.」←**公式に出てくる唯一の具体的 LoRA 設定**（target modules・LR は非開示）
  - ナビゲーション：**語彙に 2,068 トークン追加**、2.8M サンプル・72 GPU時間
  - VLA：action-query トークンで8ステップ action chunk、15 embodiment・170 GPU時間

### 3.4 公式の「最も痛みを減らす2つのルール」とワークフロー【事実】

fine-tuning overview より：
1. **モデル自身の chat template で学習する**（`apply_chat_template` を使い、学習フォーマットを production と一致させる）
2. **ツールコールはネイティブ形式で学習する**（LFM3 = XML、LFM2/2.5 = 旧形式）。加えて「**LoRA target modules は選んだアーキテクチャから選べ、他のモデルファミリから持ってくるな**」

典型ワークフロー：① 汎用テキストは LFM3-1.7B から ② **500〜5,000 件の task example**（production 入力に合わせる）③ 短い LoRA ランでセットアップ確認 ④ 学習前に凍結した held-out で評価 ⑤ データ・プロンプト・ハイパラを回してからスケール。

「Before you fine-tune」：chat template の確認・生成パラメータのリセット・constrained decoding・ツール説明の改善・モデルサイズの再評価を先に試せ。ファインチューンが正当化されるのは「base model がタスクの意味境界を外すか、**production 固有の出力スタイルを学習させる必要がある**とき」。← **「スタイル習得は fine-tuning の正当な用途」という位置づけが公式にある唯一の関連記述**。

TRL ページの注意：「有限の loss と保存されたアダプタは、学習が動いたことを示すだけで適応が良いことは示さない」。学習データでは選択チェックポイントの**テンプレート・ツール呼び出し形式・推論挙動を保持**すること。

---

## 4. 「答えのあとに自然な自慢話を付ける」を重みの直接編集で実現するための示唆

### 4.1 まず押さえるべき前提

- 【事実】**公式資料・第三者解析・LFM2 論文のいずれにも、層やコンポーネントを「知識 vs スタイル」に対応づける記述は一切ない**（6本のメモが独立に全文検索して確認）。層別感度分析・causal tracing・知識編集の節も存在しない。
- 【事実】関連する公式記述は間接的なもの3つだけ：
  - LFM2 論文 §2.1/§2.2：「**少数の GQA ブロックが長距離 retrieval 能力の回復に必要**」「gated short conv は高速な局所混合」。conv のみの構成は retrieval-intensive タスクで劣る
  - モデルカード：知識集約タスクには retrieval/search を併用せよ、サイズゆえ agentic coding や複雑な多段推論には非推奨
  - LFM2 論文 Appendix B：task arithmetic は「各 fine-tuned capability の寄与を独立に制御できる」（ただしパラメータ⇄能力の対応は示していない）
- 【推測】**この挙動は「トーンの大域シフト」ではなく2つの別な変更の複合**：(a) 回答完了直後に `<|im_end|>`(124900) を出さず続ける、(b) 自慢に相当する内容を生成する。**(b) は新しい内容の生成なので、線形な重み手術だけでは一貫した文章にならない可能性が高い。**

### 4.2 狙うべき部品（優先順）

**第1候補【推測】：データ駆動で LoRA を学習 → task vector として扱う**
- 公式経路は `target_modules="all-linear"`（まずこれで実際に当たったモジュール名を `model.named_modules()` と `print_trainable_parameters()` で確認）。500〜5,000 件の例で短いランを回し held-out で評価、という公式ワークフローがそのまま使える。
- 学習済み LoRA を `τ = θ_ft − θ_0` に畳んでから **task arithmetic（`θ = θ_0 + λτ`）で λ を調整**すると、「自慢度」の連続ダイヤルになる。**LFM2 論文 Appendix B が公式に記述している唯一の重み空間操作**であり、「各能力の寄与を独立に制御できる」という主張の直接の適用。干渉が問題なら TIES 的な符号選出や DELLA の層別ドロップ率も同論文に式がある。
- データ作成の必須条件：**モデル自身の chat template を使う**（`apply_chat_template`）、**`{% generation %}` による assistant マスクで completion-only loss**、**`<think>` 挙動を保持**（自慢は `</think>` の後＝本文側に置く。思考トレース内に置くと履歴から削除され user には見えない）、**XML ツール呼び出し形式を壊さない**。

**第2候補【推測】：後段層の `feed_forward.w2` への低ランク加算**
- `w2`（7680→2048）は**残差ストリームへの書き込み行列**で、Transformer の `down_proj` と同位置。ROME/MEMIT 系を移植するならここ。FFN は非埋め込みパラメータの77%・全24層にあるので質量的にも最大の操作点。
- 「回答が完了した」特徴を読む方向 `u` を probe で特定し、自慢スタイル方向 `v` を書き込む rank-1 更新 `Δw2 = α·v·uᵀ` を**後段の層（19–23 付近）**に入れる、というのが最も素直な設計。**ただし `u` の特定には層別 ablation / causal tracing の自前実測が必要**（公式に根拠なし）。
- **最終層23は conv 層**なので、`layers.23.feed_forward.w2` の出力は `embedding_norm` を通って直接ロジットに乗る、残差への最後の書き込みになる。

**第3候補【推測】：`post_operator_norm` / `post_ffn_norm` のゲイン（各2048要素）**
- sandwich norm により、これは「ブロック出力が残差に加わる直前の**チャネルごとの対角スケール**」。**残差への寄与量を線形に制御できる唯一の直接的な操作点**で、LFM2（pre-norm のみ）には存在しない操作点。
- 2048 個の数値だけ・完全に可逆・安全。**既に存在するスタイル方向を増幅／減衰させるのには最適**だが、**新しい内容を生成させることはできない**。

**第4候補（最も直接的で最も危険）【推測】：語彙側（`embed_tokens` の行）**
- `<|im_end|>`(124900) 行を弱めれば「早く終わらない」方向のバイアスがかけられ、自慢の起点トークン行を強めれば開始しやすくなる。
- **しかし `tie_word_embeddings=true` のため `lm_head` と同一テンソル**で、行を1つ書き換えると**入力表現と出力ロジット方向が同時に変わる**。例えば `<think>` を抑制する目的で行を潰すと、プロンプト中の `<think>` の意味表現も壊れる。**片側だけ編集したいなら untie して `lm_head.weight` を明示的に作る必要がある**。
- 語彙の余白：特殊トークンは 125032 まで埋まっているので、**未使用/予約は約2,967行**（§5 参照）。ブログのナビゲーションモデルが追加した 2,068 トークンはこの余白に収まる（resize 不要で追加できた可能性）— 要実測。

### 4.3 避けるべきこと

| 避けること | 理由 |
|---|---|
| **`out_proj` / `w2` の出力スケールをいじって寄与量を変える** | 【事実】sandwich norm の post 系が**残差加算の前に RMS 正規化**するので、**出力の大きさは打ち消される**。pre-norm のみの Llama 系の経験はそのまま使えない。寄与量を変えたいなら `post_*_norm.weight` |
| **q/k の行スケールをいじる** | 【事実】**QK-norm（head_dim=128 の RMSNorm、RoPE 前）がスケールを吸収**するので、q_proj/k_proj の行スケール介入は出力をほぼ変えない |
| **`self_attn.gate_proj` を style 編集に使う** | 【事実】これは**ヘッド出力の sigmoid ゲート（2048→16）**。ヘッドを殺す/弱める ablation には最も安価（1行をゼロ、または大きな負値→sigmoid 0）だが、**できるのは抑制だけで、新しいスタイル内容を足せない**。さらに公式ブログが「**量子化を壊す activation outlier の抑制**」が役割と明記しており、**ここを触ると Q4_0 / FP8 / NVFP4 配布版の量子化耐性を壊しうる**。【事実】ゲートがどれだけ疎に動くか・fine-tune 後にどう変わるかの測定は公開されていない |
| **conv の `in_proj` を 6144 行まとめて触る** | 【事実】行 0:2048=B（入力ゲート）・2048:4096=C（出力ゲート）・4096:6144=x（本体）で**役割が完全に非対称**。B と C は**入力依存の乗法ゲート**なので摂動の効果が非線形かつ系列位置依存で不安定。どうしても触るなら**線形経路である x ブロック（4096:6144）か `out_proj`** に限る |
| **`conv.conv.weight`（depthwise 7タップ）を触る** | 【推測】1層14,336 パラメータの純粋な局所時間フィルタで、チャネル間混合をしない。編集すると局所的な流暢さが壊れるだけでスタイルは足せない。**LoRA の対象としても不適** |
| **q/k の次元ブロック単位の編集・プルーニング** | 【事実】partial RoPE の実次元は**インターリーブ**（{0–31, 64–95} が回転、{32–63, 96–127} は無回転）。「先頭64次元が回る」という連続スライス理解で編集すると回転域と content 域を混ぜてしまう |
| **attention 層を一律に扱う（層間での q/k 重みのコピー・平均）** | 【事実】global（partial RoPE, theta 1e6）と sliding（フル RoPE, theta 1e4, 窓256）で**位置符号化の基底が別物**。global↔sliding 間で成立しない |
| **Llama 系の層インデックス前提** | 【事実】層0・層1に attention はなく、**最終層23は conv**。「最後の attention 層」は22。global attention は 2,6,10,14,18,22 のみ |
| **Llama 系の LoRA target をそのまま流用** | 【事実】`up_proj`/`down_proj` は存在せず、`gate_proj` は意図と違う16出力の極小行列に当たる。公式も明示的に警告 |
| **`model.embedding_norm` を「埋め込み直後の norm」と誤解** | 【事実】実体は**最終 norm**（全24層後・lm_head 前）。入力埋め込み直後には norm がない |
| **埋め込み行列の統計処理（平均・分散正規化、未使用行の刈り込み）を全行に対して行う** | 【事実】画像タイル（124908–125007）・vision/audio 系トークンがテキスト専用モデルの語彙にも同梱されており、これらの行は（ほぼ）未学習の可能性が高い。統計操作からは除外すべき |
| **`<think>` を OFF にして評価する／思考トレース内で自慢させる** | 【事実】`enable_thinking=False` は公式が「非一貫になりうる」と警告。思考トレースは既定で履歴から削除されるので user には見えない。また **reasoning と answer は同じトークン枠を共有**するので、自慢文がトークン予算を食って answer が切れうる |
| **bf16 重みを編集して Q4_0 GGUF にそのまま期待する** | 【事実】**Q4_0 GGUF は QAD（Quantization-Aware Distillation）で別学習された重み**。bf16 側の編集は反映されない。再量子化が必要で、しかも head gate の outlier 抑制役割があるため量子化後の挙動検証が必須 |
| **既定サンプリングでの評価を省く** | 【事実】汎用既定は temperature 0.1 / **repetition_penalty 1.1**。定型的な自慢サフィックスは rep penalty で崩れうる。**配布時のサンプリング設定で評価すること** |

### 4.4 検証計画【推測：全て自前実測が必要】

公式に「どの層が何を担うか」の根拠がゼロなので、以下は必ず自分で測る：
1. `tokenizer.encode("<think>")` 等で特殊トークンが単一トークンであることを実測（公開情報では `<think>`=124901, `</think>`=124902 の単一トークン）
2. safetensors の実キー名を列挙（`gate_proj` か `g_proj` か、`embedding_norm` か `norm` か、`lm_head.weight` の物理的有無 — §5 参照）
3. 層別 ablation（`post_*_norm.weight` を層ごとにスケールダウン）で、スタイル／内容のどちらが先に崩れるかを測る。**conv が24層中13層を占めるので、「FFN = 知識ストア」系の Transformer 知見がそのまま移植できる保証はない**
4. 編集後に thinking ON/OFF、ツール呼び出し XML、長文脈（RULER 的タスク）を回帰テスト

---

## 5. 資料間で食い違う点・確認できなかった点

### 5.1 資料間の食い違い（要実測）

| 項目 | 食い違い | 評価 |
|---|---|---|
| **attention ヘッドゲートの重み名** | HF 同梱 `modeling_lfm3.py` を読んだ3本のメモは **`self_attn.gate_proj.weight` [16,2048]**。一方 transformers 本体の `modular_lfm3.py` を読んだメモは **`self_attn.g_proj.weight` [16,2048]** | **最重要の未解決点。** `trust_remote_code` でロードされる同梱実装と transformers ネイティブ port で属性名が違う可能性が高い。**必ず実チェックポイントの state_dict キーを列挙して確認**。LoRA target も編集スクリプトもここで全部外れる |
| **最終 norm の名前** | 3本は **`model.embedding_norm.weight`**（同梱コード）、1本は **`model.norm.weight`**（transformers modular コードからの推定、「実名は未検証」と自己申告） | 同上。同梱実装は `embedding_norm` で確定（適用位置も `Lfm3Model.forward` 603/760行で確認済み） |
| **partial RoPE で回転する次元** | 2本は「**{0–31, 64–95} が回転、{32–63, 96–127} は無回転**（`rotate_half` + `cat(freqs,freqs)` のインターリーブ）」と明記。1本は「**先頭64次元だけ回転し残り64次元は未回転**」と記述 | **後者は誤り**と判断。`inv_freq = concat(32 freqs, zeros(32))` ＋ `rotate_half` レイアウトなら、ペア (i, i+64) のうち i<32 のみ回転 → {0–31, 64–95}。ただし実装を自分で再確認すべき。公式ブログの「highest-frequency half のみ回転」は概念としては正しいが連続スライスではない |
| **語彙の未使用行数** | 1本は「特殊トークンが 124893–124900 付近なので**約3,099行が未使用**」、別の1本は「**特殊トークンは140個、ID 124893〜125032**」 | 後者が正確（画像タイル100個等を数えている）。未使用/予約は **128000 − 125033 ≈ 2,967行**。どちらにしてもナビゲーションモデルの +2,068 トークンは収まる。要実測 |
| **FFN のパラメータ占有率** | 「66%」「65%」「非埋め込みの77%」と複数の数字 | **矛盾ではなく分母の違い**。FFN 1,132,462,080 / 総 1,728,801,536 = **65.5%**、/ 非埋め込み 1,466,657,536 = **77.2%**。算術は検証済みで、総計 1,728,801,536 は config と exact 一致 |
| **事前学習トークン数の内訳** | 「22T」の内訳が 15T(web+synthetic) + 3T(code/math/science) + 3.5T(mid-training) = **21.5T** で 22T に 0.5T 足りない | ブログ／モデルカードの図の alt テキストからの読み取りなので、概数の丸めか、どこかに別の段がある可能性。**公式に厳密な内訳表はない** |
| **mid-training の context 内訳** | 「3.5T で 256K に拡張」とだけ書くメモと、「**32K で 3T → 128K 拡張 500B → 256K 拡張 50B**」と図の alt から読んだメモ | 後者が詳細。矛盾ではなく粒度の差。ただし主事前学習 3T(code/math/science) が 4K context であることと mid-training の 3T(32K) は別物なので混同注意 |
| **LFM3 の post-training 詳細の公開度** | 1本は「post-training は『agentic harness 向けに post-train した』とだけで**詳細は非公開**」、他は「**4段（SFT 1.75T → mixed RL → MOPD → agentic RL）**」と明記 | **後者が正しい**。ブログ "Training" 節とモデルカード "Training recipe"（特に図の alt テキスト）に4段が明記されている。前者のメモはブログの該当節を取り切れていない |
| **conv ブロックのクラス名** | `Lfm3ShortConv` / `Lfm3Conv` の両方が報告されている | 実装確認が必要。`Lfm3ShortConv`（LFM2 の `Lfm2ShortConv` 継承）の方が複数メモで一致 |

### 5.2 どの資料でも確認できなかった点

1. **LFM3 の technical report / ablation**：kernel 3→7 の選定根拠、head gate の ablation、zero-tail partial RoPE の設計根拠、探索空間の勝者、GQA 構成の変更理由（LFM2 の 8 KV groups × head_dim 64 → LFM3 の 4 KV heads × head_dim 128）。**すべて未公開**。
2. **層・コンポーネントと「知識 vs スタイル」の対応**：**公式・第三者・LFM2 論文のいずれにも記述ゼロ**。重み編集方針は全て自前実測で裏取りが必要。
3. **LFM3 固有の推奨 LoRA target_modules と推奨 LR**：公式は `all-linear` と smoke test の `2e-4` のみ。本番値の指針は存在しない。
4. **LFM3 事後学習での preference optimization / model merging の有無**：公式記述には SFT → mixed RL → MOPD → agentic RL のみ。「DPO や merging を使っていない」とも明言されていない（記述がないだけ）。LFM2 では両方あった。
5. **`config.json` の `use_attention_gate` の明示値と `hidden_act`**：1本のメモが「コードのデフォルトと公式ブログの記述から true と推定」としており未確定。
6. **head gate の実挙動**：どれだけ疎に動くか、fine-tune 後にどう変わるか、量子化耐性への実際の寄与量。測定が公開されていない。
7. **RULER 128K で Qwen3.5 に劣る原因**（65.56 vs 84.63/87.11）。第三者が「global 層が 64/128 次元しか回さず SWA が 256 窓なので位置精度が構造的に不足」という仮説を提示し、**自ら "unproven" と明言**。
8. **LFM2 の merging で実際に使った重み・density**（TIES の k、DARE の p、DELLA の p/ε）：非公開。
9. **学習コスト（FLOPs / GPU 時間）、独立再現、llama.cpp 上流サポート時期**：非公開。

---

## 付録：重み名マップ（直接編集用、同梱 `modeling_lfm3.py` ベース。`gate_proj` / `embedding_norm` は §5.1 の通り実キー要確認）

```
model.embed_tokens.weight                        [128000, 2048]  # lm_head と tied、lm_head.weight は物理的に不在
model.embedding_norm.weight                      [2048]          # 実体は最終 norm（全24層後・lm_head 前）
model.layers.{i}.operator_norm.weight            [2048]          # operator 直前 pre-norm
model.layers.{i}.post_operator_norm.weight       [2048]          # 残差加算の「前」
model.layers.{i}.ffn_norm.weight                 [2048]          # FFN 直前 pre-norm
model.layers.{i}.post_ffn_norm.weight            [2048]          # 残差加算の「前」
model.layers.{i}.feed_forward.w1.weight          [7680, 2048]    # gate 側（SiLU）
model.layers.{i}.feed_forward.w3.weight          [7680, 2048]    # up 側
model.layers.{i}.feed_forward.w2.weight          [2048, 7680]    # down 側（残差への書き込み）
# conv 層  i = 0,1,3,5,7,9,11,13,15,17,19,21,23
model.layers.{i}.conv.in_proj.weight             [6144, 2048]    # 行 0:2048=B / 2048:4096=C / 4096:6144=x
model.layers.{i}.conv.conv.weight                [2048, 1, 7]    # depthwise, groups=2048, bias なし
model.layers.{i}.conv.out_proj.weight            [2048, 2048]
# attention 層  full: 2,6,10,14,18,22 / sliding: 4,8,12,16,20
model.layers.{i}.self_attn.q_proj.weight         [2048, 2048]
model.layers.{i}.self_attn.k_proj.weight         [512, 2048]     # 4 KV heads × 128
model.layers.{i}.self_attn.v_proj.weight         [512, 2048]
model.layers.{i}.self_attn.o_proj.weight         [2048, 2048]
model.layers.{i}.self_attn.q_norm.weight         [128]           # head_dim 単位、RoPE 前
model.layers.{i}.self_attn.k_norm.weight         [128]
model.layers.{i}.self_attn.gate_proj.weight      [16, 2048]      # ヘッド出力ゲート（FFN ゲートではない）
```
全層 bias なし（`conv_bias=false`）。テンソル総数 286、単一 safetensors。

**一次資料リンク**：[LFM3-1.7B model card](https://huggingface.co/LiquidAI/LFM3-1.7B) / [LFM3-1.7B-Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base) / [Introducing LFM3 (blog)](https://www.liquid.ai/blog/lfm3)（[日本語](https://www.liquid.ai/ja/blog/lfm3)）/ [LFM2 Technical Report arXiv:2511.23404](https://arxiv.org/abs/2511.23404) / [docs: LFM3-1.7B](https://docs.liquid.ai/lfm/models/lfm3-1.7b) / [docs: fine-tuning overview](https://docs.liquid.ai/lfm/fine-tuning/overview) / [docs: TRL](https://docs.liquid.ai/lfm/fine-tuning/trl) / [docs: thinking](https://docs.liquid.ai/lfm/key-concepts/thinking) / [docs: migration guide](https://docs.liquid.ai/guides/migration-guide) / [liquid-finetune](https://github.com/Liquid4All/liquid-finetune)

※ メモに記載されていたローカル保存先（`<local>/scratchpad/lfm3\` および `/tmp/lfm3dl/`）はいずれも一時領域で、永続性はありません。再検証が必要なら再取得してください。

## 資料メモ: lfm3-blog

# LFM3 調査結果（重み直接編集の観点）

出典は4系統。(A) 公式ブログ https://www.liquid.ai/blog/lfm3 「Introducing LFM3: Every Modality for Specialized Intelligence」(2026-10-27、11-05更新)、(B) HFモデルカード/設定 https://huggingface.co/LiquidAI/LFM3-1.7B（`config.json`, `modeling_lfm3.py`）、(C) 公式docs https://docs.liquid.ai/lfm/models/lfm3-1.7b と https://docs.liquid.ai/lfm/fine-tuning/trl.md 、(D) LFM2 Technical Report arXiv:2511.23404。**LFM3 の技術論文は現時点で存在せず**、公式の技術的記述はブログ＋モデルカード＋docs のみ。アーキテクチャ系譜の「元論文」は LFM2 Technical Report が最も近い。

---

## 1. ブロック構成（事実）

ブログ「New architecture for more expressivity」節：24層＝**gated short convolution 13層 / sliding-window attention (SWA) 5層（窓256トークン）/ global attention 6層**。畳み込みカーネルは LFM2 の 3 から **7** に拡大。アーキテクチャ探索は hardware-in-the-loop で、LFM2 の「1台のスマホ＋1台のラップトップ」から **14のデバイス×バックエンド組合せ**（Galaxy S26 Ultra、Raspberry Pi 5、M4 Max、Ryzen AI、Hexagon NPU 等）に拡張。

`config.json`（B）の実値：

| key | 値 |
|---|---|
| hidden_size | 2048 |
| num_hidden_layers | 24 |
| intermediate_size | 7680 |
| num_attention_heads / num_key_value_heads | 16 / 4（**GQA 4:1**） |
| head_dim | 128 |
| conv_L_cache / conv_bias | 7 / false |
| sliding_window | 256 |
| use_sandwich_norm | true |
| tie_word_embeddings | **true** |
| vocab_size | 128000 |
| max_position_embeddings | 262144 |
| rope（full_attention） | partial_rotary_factor **0.5**, theta **1e6** |
| rope（sliding_attention） | partial指定なし（=全次元回転）, theta **1e4** |
| bos / eos / pad | 124894 / 124900 / 124893 |

`layer_types` の並び（0始まり）: 0 conv, 1 conv, 2 **full**, 3 conv, 4 **swa**, 5 conv, 6 full, 7 conv, 8 swa, 9 conv, 10 full, 11 conv, 12 swa, 13 conv, 14 full, 15 conv, 16 swa, 17 conv, 18 full, 19 conv, 20 swa, 21 conv, 22 full, 23 conv。→ conv 13 / full 6 / swa 5（ブログの記述と一致）。**global attention は 2,6,10,14,18,22 の4層ごと、SWA は 4,8,12,16,20**。

## 2. 各ブロックの正確なパラメータ名（`modeling_lfm3.py`、事実）

**短畳み込みブロック `Lfm3ShortConv`**（層属性名は `conv`）
- `in_proj`: Linear(2048 → 6144, bias=False)。出力を転置して `chunk(3, dim=-2)` し **B, C, x の順**で各2048に分割。
- `conv`: depthwise Conv1d(2048, 2048, kernel_size=7, groups=2048, bias=False)。weight 形状 `(2048, 1, 7)`（コードは `weight.squeeze(1)` で `(2048,7)` 利用）。
- `out_proj`: Linear(2048 → 2048, bias=False)。
- 計算: `y = C * conv(B * x)` → `out_proj(y)`。conv ブロック側にヘッドゲートは無い。
- LFM2 論文 Sec. 2.2 の double-gated short convolution と同形（LFM2 は k=3）。B が入力ゲート、C が出力ゲート、x が値ストリーム。

**アテンションブロック `Lfm3Attention`**（層属性名は `self_attn`）
- `q_proj` 2048→2048、`k_proj` 2048→512、`v_proj` 2048→512、`o_proj` 2048→2048（全て bias=False）。
- `q_norm` / `k_norm`: `Lfm3RMSNorm(head_dim)`、weight 形状 `(128,)`。**QK-norm はヘッド単位・RoPE 適用前**。
- **`gate_proj`: Linear(2048 → 16, bias=False)** ＝ヘッドごとの sigmoid 出力ゲート。`sigmoid(gate_proj(x))` をアテンション出力に掛けてから `o_proj`。ブログ「New architecture」節の記述「A sigmoid gate scales each head's output.」に対応し、量子化を壊す活性化外れ値の抑制が目的と明記。
- RoPE は QK-norm 後に float32 で適用。cos/sin は `Lfm3RotaryEmbedding` の **layer_type 別 non-persistent buffer（`{layer_type}_inv_freq`）**＝学習パラメータではない。partial 時は先頭 `int(0.5*128)//2` 本の周波数のみ非零。

**FFN `Lfm3MLP`（SwiGLU）**
- 名前は **`w1` / `w3` / `w2`**（`gate_proj`/`up_proj`/`down_proj` ではない）。`w1`: 2048→7680（gate路）、`w3`: 2048→7680（up路）、`w2`: 7680→2048。forward は `w2(silu(w1(x)) * w3(x))`。層属性名は `feed_forward`。

**正規化（`Lfm3RMSNorm`, weight 形状 `(2048,)`, eps 1e-5）**
- 各 `Lfm3DecoderLayer`: `operator_norm`（operator 前・pre-norm）、`ffn_norm`（FFN 前・pre-norm）、`post_operator_norm`、`post_ffn_norm`（ともに残差加算**前**の出力側＝sandwich norm、`use_sandwich_norm=true` 時のみ）。
- モデルレベルに `embedding_norm`（最終層の後に1回）。ブログの表現は「each block normalizes both its input and output」。

## 3. トークナイザ / チャットテンプレート / `<think>`（事実）

- ブログ：LFM2.5-8B-A1B と同じ **128K 語彙**（非ラテン文字の効率が良い）。LFM2 論文は byte-level BPE・65,536語彙なので **LFM3 は語彙系統が別**。
- モデルカード：ChatML 系式、`<|startoftext|>` で開始、`<|im_start|>` / `<|im_end|>`、role は system/user/assistant/tool。既定システムプロンプトは "You are a helpful assistant trained by Liquid AI."。
- ツール呼び出しは **XML 形式**（`<tool_call>` 内に `<function=NAME>` と `<parameter=NAME>`）。`function.arguments` は dict 必須（JSON 文字列なら `json.loads`）。`defer_loading=True` で遅延ツール定義（`<additional_tools>` に後挿入）。docs も「LFM3 は XML ツール呼び出し、LFM2/LFM2.5 は旧形式」と明記。
- **推論モード**：既定で ON。生成プロンプト末尾が `<think>` で終わる。`enable_thinking=False` は可能だが**非一貫になる可能性ありと公式に警告**（推論重視タスクで特に）。過去ターンの思考は既定で破棄、`preserve_thinking=True` で保持。docs は「thinking は ON のままトークン枠を確保」を推奨。
- 推奨サンプリング：汎用 temp 0.1 / top_k 50 / rep_pen 1.1、数学・STEM は temp 1.0 / top_p 0.95 / top_k 20。

## 4. 学習段階（事実、ブログ）

- **事前学習 22T トークン**（LFM2 比で科学論文・リポジトリ単位コード・数学・広域知識を増量）。
- **mid-training**：最後の 3.5T トークンを厳選データで、agentic trace とツール呼び出しを増量。**この段階で文脈長を 256K に拡張**。
- **テキスト後学習は4段**：① SFT（**1.75T トークン**）② length penalty 付き mixed RL ③ **MOPD（multi-domain on-policy distillation）＝6つの専門 RL 教師を1モデルに統合** ④ 実エージェントハーネス上の agentic RL。
- **ブログに DPO/選好最適化・重み空間マージの記述は無い**。MOPD は「教師の蒸留」であって重みマージではない。対して LFM2 論文は SFT → length-normalized preference optimization（length-normalized DPO は ω=1 の特殊例、β=5.0、LR 8e-7→8e-8、global batch 2048、2 epoch）→ **model merging（model soup / task arithmetic / TIES / DARE / DELLA を並列に試して最良を採用）** という3段構成。【推論】LFM3 では重みマージが RL/蒸留に置き換わった可能性が高いが、公式には明言されていない。
- 他モダリティは **全て LFM3-1.7B-Base から分岐**（LFM3-VL-2B、LFM3-Audio-2B、LFM3-Omni-2B、d1-2B、d1-Omni-2B）。
- エッジ実測（llama.cpp Q4_0、32K）：次点モデル比 1.8〜2.8倍のデコード速度、**128K KV キャッシュ 1.6GB**（Qwen3.5-4B 4.3GB、MiniCPM5-2B 5.6GB）。

## 5. ファインチューニング公式ガイダンス（事実）

- ブログ「Made for specialized intelligence」節：「every model can be fine-tuned on a single GPU」。具体例＝(i) 風力タービン翼欠陥：WTBs2025 約3,000枚で **SFT＋GRPO**、A100 1枚で数時間 → 分類 67%、検出 F1 0.003→0.11。(ii) ロボティクス orchestration：**rank-32 LoRA、約40,000サンプル、MI325X 1枚で約6 GPU時間**、「No architectural change was needed.」。(iii) ナビゲーション：**語彙に 2,068 トークン追加**、2.8M サンプル・72 GPU時間。(iv) VLA：action-query トークンで8ステップ action chunk、15 embodiment・170 GPU時間。
- docs TRL ページ（https://docs.liquid.ai/lfm/fine-tuning/trl.md）の LFM3-1.7B 設定は**スモークテスト**であり推奨本番値ではないと明記：`r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"`、`learning_rate=2e-4, per_device_train_batch_size=1, grad_accum=1, max_length=256, bf16=True, max_steps=2`、ロードは `dtype="bfloat16", device_map="auto", trust_remote_code=True`。
- **重要な公式警告**：「Names copied from Llama/Qwen recipes do not necessarily exist in LFMs」。`target_modules="all-linear"` で PEFT に探させ、実際に付いたアダプタと学習可能パラメータ数を長時間実行前に確認せよ、とある。学習データでは選択チェックポイントのテンプレート・ツール呼び出し形式・推論挙動を保持すること、「Reasoning traces count toward the sequence length」。
- 他経路：Liquid Finetune（https://docs.liquid.ai/lfm/fine-tuning/liquid-finetune.md, GitHub Liquid4All/liquid-finetune）、Unsloth、Halo。HF カードは TRL の SFT/DPO/GRPO/CPT ノートブックを案内（LoRA の target module 名・LR は記載なし）。
- ライセンス：**LFM Open License v1.0**（ブログは "open-weight" のみ）。配布チェックポイント：Base / GGUF / MLX 4bit / ONNX / FP8 / NVFP4。**GGUF Q4_0 は Quantization-Aware Distillation 版**（Q4_0 劣化を回復させる別学習済み重み）。

## 6. 「知識 vs スタイル」をどの層が担うか

- **公式に該当する記述は無い**（ブログ・モデルカード・docs・LFM2 論文いずれにも層ごとの知識/スタイル分離の言及なし）。docs が述べるのは「知識重視タスクは retrieval/search を使え」「エージェント的コーディングや複雑な多段推論には非推奨」という用途上の限界のみ。
- 【推論】重み編集の手掛かりになる構造的事実から導けること：(a) 知識編集系手法（ROME/MEMIT 等）が対象にする「MLP の down-projection」に相当するのは **`feed_forward.w2`（7680→2048）**で、Transformer の `down_proj` と同位置。(b) ただし LFM3 は24層中13層が conv 層で、attention は 11層のみ（うち global 6層＝2,6,10,14,18,22）。事実想起に不可欠な「遠距離コピー」経路は global attention 6層に集約されているため、知識編集・スタイル編集のどちらでも**層インデックスの意味が Llama 系と全く異なる**。(c) ローカルな表層スタイル/n-gram 的性質は conv 層（kernel 7、`in_proj`/`out_proj`）に偏る可能性が高いが、これは完全に推測で検証が必要。

## 7. 重み編集時に効く数値的整合チェック（【推論】＝config からの導出）

- パラメータ数の内訳（bias 無し）: 埋め込み 128000×2048 = 262.1M（**tied なので lm_head と共有**）／conv 層 1層 = in_proj 12.58M + conv 14,336 + out_proj 4.19M + FFN 47.19M ≒ 63.98M、×13 = 831.8M／attention 層 1層 = q 4.19M + k 1.05M + v 1.05M + o 4.19M + gate 32,768 + FFN 47.19M ≒ 57.69M、×11 = 634.6M。合計 ≒ **1,728.7M**＝公式の「1.73B」と一致。
- KV キャッシュ：global 6層のみが長文で支配的（4 KV heads×128 = 512次元/層、K+V）。6×2×512×131,072×2byte = **1.61GB** → ブログの「128K で 1.6GB」と一致。SWA 層は 256 トークン分、conv 層は長さ7の conv state のみ。
- RoPE：global 層は head_dim 128 のうち**先頭64次元だけ回転し残り64次元は未回転（NoPE 的）**、SWA 層は128次元全部を theta 1e4 で回転。→ q/k 重みの行ブロックを編集する際、回転域/非回転域の区別が必要。
- 語彙の余裕：special token id が 124,893–124,900 付近で vocab_size が 128,000 なので **約3,099 行が未使用/予約の可能性**。ブログのナビゲーションモデルが追加した 2,068 トークンはこの余裕に収まる（embedding の resize 不要で追加できた可能性）。要実測確認。
- **tied embeddings の落とし穴**：`tie_word_embeddings=true` のため、埋め込み行を1つ書き換えると**入力表現と出力ロジット方向が同時に変わる**。片側だけ編集したいなら untie が必要。
- **命名の罠（最重要）**：LFM3 では `gate_proj` は**アテンションのヘッドゲート（2048→16）**であり FFN のゲートではない。FFN は `w1/w3/w2`。またアテンション出力は `o_proj`、conv 出力は `out_proj`。Llama/Qwen 用の LoRA target 指定（`["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`）をそのまま流用すると、`up_proj`/`down_proj` は存在せず、`gate_proj` は意図と違う 16出力の極小行列に当たる。


## 資料メモ: lfm3-hf

# LFM3-1.7B：重みを直接編集する目的での技術調査

## 0. 参照した一次情報源（すべて公式）

| 情報源 | 内容 |
|---|---|
| `huggingface.co/LiquidAI/LFM3-1.7B`（モデルカード）| 節: Model details / Inference（Chat template, Tool calling, Tool search）/ Fine-tuning / Performance（Benchmarks, Edge inference, GPU inference）/ Training / Citation |
| `huggingface.co/LiquidAI/LFM3-1.7B-Base`（モデルカード）| 節: Model details / Inference / Fine-tuning / Training / Citation |
| 同リポジトリ内の `config.json`, `configuration_lfm3.py`, `modeling_lfm3.py`, `chat_template.jinja`, `tokenizer.json`, `model.safetensors` ヘッダ | 実装レベルの確定情報 |
| `liquid.ai/blog/lfm3`（公式ブログ "Introducing LFM3", モデルカードが引用元として指定）| 節: New architecture for more expressivity（Tri-hybrid layer mix / Head-wise gated attention / Partial RoPE / Sandwich norm / Training） |
| arXiv:2511.23404 **LFM2 Technical Report**（LFM3カード/ブログがアーキ探索の出典として明示的にリンク）| 節 2.1 Architecture Optimization Process / 2.2 LFM2 Dense Models / 4.2 SFT / 4.3 Preference Alignment / 4.4 Model Merging / Appendix B |

**重要な前提**：**LFM3 単独の技術論文（arXiv）は存在しない**。公式の技術文書は「モデルカード＋ブログ記事」のみで、引用形式も `@article{liquidAI2026LFM3, journal = {Liquid AI Blog}}` とブログ扱い（Citation 節）。アーキテクチャの系譜・数式の一次出典は LFM2 Technical Report（arXiv:2511.23404、Amini ほか、2025-11-28）になる。

---

## 1. ブロック構造（すべて config.json / modeling_lfm3.py / safetensors ヘッダで確認済み＝実測）

### 1.1 全体
- `hidden_size=2048`, `num_hidden_layers=24`, `head_dim=128`, `num_attention_heads=16`, `num_key_value_heads=4`（GQA 4グループ）, `intermediate_size=7680`, `vocab_size=128000`, `norm_eps=1e-5`, `max_position_embeddings=262144`, `dtype=bfloat16`, `tie_word_embeddings=true`, `use_sandwich_norm=true`, `conv_L_cache=7`, `conv_bias=false`, `sliding_window=256`。
- safetensors は**単一ファイル・テンソル 286 個**（`model.safetensors.index.json` は存在しない）。

### 1.2 層の種類と**正確なインデックス**（`layer_types` より）
- conv（13層）: **0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23**
- full_attention（6層）: **2, 6, 10, 14, 18, 22**
- sliding_attention（5層）: **4, 8, 12, 16, 20**

パターンは `conv, conv,` のあと `full → conv → sliding → conv` を5回繰り返し、`full, conv` で終わる。**第0〜1層は conv で attention を持たない**ので、層インデックスで一括ループする編集コードは分岐が必要。

### 1.3 Gated short convolution ブロック（`Lfm3ShortConv`）
重み名（conv 層のみ、bias なし）:
```
model.layers.{i}.conv.in_proj.weight   [6144, 2048]
model.layers.{i}.conv.conv.weight      [2048, 1, 7]   # depthwise, groups=2048
model.layers.{i}.conv.out_proj.weight  [2048, 2048]
```
実装の順序（`forward`）:
```
BCx = in_proj(h).transpose(-1,-2)      # [batch, 6144, L]
B, C, x = BCx.chunk(3, dim=-2)         # 転置後のチャネル軸で3分割
y = B * x ; z = causal_depthwise_conv(y) ; o = out_proj((C * z).transpose(-1,-2))
```
**重み編集で最重要の点**：`chunk(3)` は**転置後の次元**で行われるが、分割境界は `in_proj.weight` の**出力行**に対応する。したがって
- 行 **0:2048 = B**（conv 入力ゲート）
- 行 **2048:4096 = C**（conv 出力ゲート）
- 行 **4096:6144 = x**（conv に通される本体）

タスク文の「in_proj split into B, C, x gates」はこの順序で正しい。`conv_bias=false` なので `conv.bias`・`in_proj.bias`・`out_proj.bias` はチェックポイントに存在しない。カーネル幅は **7**（LFM2 は 3）。`nn.Conv1d(padding=k-1)` の因果畳み込みで、`conv.weight` は `[2048, 1, 7]`。推論カーネルは `squeeze(1)` して `[2048, 7]` として渡される。

LFM2 Technical Report 節 2.2 "Gated short convolution block" の式がそのまま一致：
> `(B, C, h̃) = Linear(h), y = B ⊙ h̃, z = Conv_k(y), o = Linear_out(C ⊙ z)`

`modeling_lfm3.py` の docstring も明示的に "LFM2 gated short convolution" と書いている（＝LFM2 からブロック自体は不変、k のみ 3→7）。

### 1.4 Attention ブロック（`Lfm3Attention`）
重み名（attention 層＝full / sliding 共通、bias なし）:
```
model.layers.{i}.self_attn.q_proj.weight    [2048, 2048]
model.layers.{i}.self_attn.k_proj.weight    [512, 2048]
model.layers.{i}.self_attn.v_proj.weight    [512, 2048]
model.layers.{i}.self_attn.o_proj.weight    [2048, 2048]
model.layers.{i}.self_attn.q_norm.weight    [128]      # head_dim 単位の RMSNorm
model.layers.{i}.self_attn.k_norm.weight    [128]
model.layers.{i}.self_attn.gate_proj.weight [16, 2048]  # ヘッド単位の出力ゲート
```
処理順（`forward`）: `q_norm(q_proj(h))` → `k_norm(k_proj(h))` → RoPE → attention → **`gate = sigmoid(gate_proj(h))` をヘッド次元にブロードキャストして乗算** → `o_proj`。

- **QK-norm は head_dim=128 の RMSNorm**（ヘッド共有、1層あたり128要素のみ）。q/k を編集するとき、この正規化がスケールを吸収するため、q_proj/k_proj の行スケールを変えても出力はほぼ不変になる（＝スケールによる介入は効かない）。
- **出力ゲートは `[16, 2048]` の極小テンソル**。ブログ節 "Head-wise gated attention" が述べるとおり、ヘッドを個別に無効化できる。**特定ヘッドを殺す/弱める介入はここの 2048次元の1行をゼロにするのが最も安全**（logit 空間に大きな負値を入れれば sigmoid→0）。これは重み編集の観点で LFM3 固有の最も使いやすいフックだと考えられる（＝推論）。
- GQA: 16 クエリヘッド / 4 KV ヘッド → `num_key_value_groups=4`。

### 1.5 Partial RoPE（full_attention のみ）
`config.json`:
```
full_attention:    rope_theta=1e6,  partial_rotary_factor=0.5
sliding_attention: rope_theta=1e4   （partial 指定なし＝1.0 相当）
```
実装（`Lfm3RotaryEmbedding.compute_default_rope_parameters`）は `rope_angles = int(0.5*128)//2 = 32` 本の周波数のみを計算し、残りの `inv_freq` を**ゼロ埋め**する。`rotate_half` 系の実装なので、回転するのは **ヘッド内次元 {0..31} と {64..95} のペア**、**{32..63} と {96..127} は cos=1/sin=0 で無回転**。ブログ節 "Partial RoPE" の
> "rotate only the highest-frequency half of each head"

と整合。sliding 層はフル RoPE（theta=1e4）。**global と sliding で RoPE の基底が全く違う**ので、attention 層を一律に扱う重み編集（例：層間での q/k 重みのコピーや平均）は global↔sliding 間では成立しない（＝推論）。

### 1.6 FFN（`Lfm3MLP`）— SwiGLU、命名が非標準
```
model.layers.{i}.feed_forward.w1.weight  [7680, 2048]   # gate 側（SiLU が掛かる）
model.layers.{i}.feed_forward.w3.weight  [7680, 2048]   # up 側
model.layers.{i}.feed_forward.w2.weight  [2048, 7680]   # down
forward: w2(silu(w1(x)) * w3(x))
```
**Llama 系の `gate_proj/up_proj/down_proj` ではなく `w1/w3/w2`**。かつ **`w1` が `gate_proj` 相当、`w3` が `up_proj` 相当**という LLaMA 原実装系の命名。LoRA の `target_modules` や knowledge-editing 系ツール（ROME/MEMIT 等）の既定設定はまず通らない。拡張率は 7680/2048 = **3.75**。
全24層が FFN を持ち、FFN だけで約 1.13B（非埋め込みパラメータの約 77%、全体の約 65%）を占める（＝実測値からの算術）。

### 1.7 正規化の配置（sandwich norm、1層あたり RMSNorm 4個）
```
model.layers.{i}.operator_norm.weight       [2048]   # pre-norm（conv/attn の直前）
model.layers.{i}.post_operator_norm.weight  [2048]   # conv/attn 出力に、residual 加算の「前」
model.layers.{i}.ffn_norm.weight            [2048]   # pre-norm（FFN の直前）
model.layers.{i}.post_ffn_norm.weight       [2048]   # FFN 出力に、residual 加算の「前」
```
`Lfm3DecoderLayer.forward` の順序:
```
h = h + post_operator_norm( op( operator_norm(h) ) )
h = h + post_ffn_norm( ffn( ffn_norm(h) ) )
```
ブログ節 "Sandwich norm" の「入力と出力の両方を正規化する」と一致。`use_sandwich_norm=False` だと post 系が作られないが、公開チェックポイントは `true`。

**重み編集上の帰結（推論）**：post-norm が residual 加算の前にあるため、**`w2`（down proj）や `out_proj` の出力スケールを変える介入は post-norm の RMS 正規化で打ち消される**。残差ストリームへの寄与の大きさを変えたいなら `post_operator_norm` / `post_ffn_norm` のゲイン（各2048要素）を触るのが唯一の直接的な手段。これは LFM3 で特に注意すべき点で、pre-norm のみの Llama 系の経験はそのまま使えない。

### 1.8 最終 norm の名前が紛らわしい
```
model.embedding_norm.weight [2048]
```
名前は「embedding の norm」だが、`Lfm3Model.forward` では**全24層の後、lm_head の前**に適用される（`hidden_states = self.embedding_norm(hidden_states)`）。つまり Llama の `model.norm` に相当する**最終 norm**。埋め込み直後には norm は一切かからない。

### 1.9 Tied embeddings
```
model.embed_tokens.weight [128000, 2048]
```
`tie_word_embeddings: true`、かつ **safetensors に `lm_head.weight` は存在しない**（確認済み）。`pad_token_id=124893` が `nn.Embedding(padding_idx=...)` に渡っている。

**帰結**：入力埋め込みを編集すると出力の unembedding も同時に変わる。語彙の追加・削除・特定トークンの行編集（例：拒否や think トークンの抑制）を行う場合、入力表現と出力 logit の両方に効いてしまう。分離したいなら `tie_word_embeddings=false` にして `lm_head.weight` を明示的に作る必要がある（＝推論）。

---

## 2. トークナイザ / チャットテンプレート / `<think>`

- 語彙 128,000（モデルカード Model details）。ブログは「LFM2.5-8B-A1B と同じ 128K 語彙、非ラテン文字をより効率的にトークナイズ」と述べる。LFM2 は 65,536 の byte-level BPE だった（LFM2 report 節 2.2 "Tokenizer and special tokens"）ので別物。
- `special_tokens_map.json`: bos=`<|startoftext|>`(124894), eos=`<|im_end|>`(124900), pad=`<|pad|>`(124893)。config の `eos_token_id=124900`。
- **特殊トークンは 140 個**、ID 124893〜125032 の連続領域。重み編集で関係するもの:
  - `<think>` = **124901**, `</think>` = **124902**
  - `<|im_start|>` 124899, `<|im_end|>` 124900
  - FIM: `<|fim_pre|>` 124896 / `<|fim_mid|>` 124897 / `<|fim_suf|>` 124898
  - ツール関連: `<|tool_list_start|>`〜`<|tool_call_end|>` 124903-124906、`<tools>`/`</tools>` 125017-125018、`<tool_call>`/`</tool_call>` 125019-125020、`<function=` 125021、`<parameter=` 125023、`<tool_response>` 125025、`<additional_tools>` 125027
  - **マルチモーダル用トークンがテキスト版の語彙にも入っている**（`<image>` 124907、画像タイル `<|img_row_N_col_M|>` 124908-125007、`<|vision_start/end|>`、`<|audio_start|>`、`<|audio_out|>` ほか）。LFM3-VL/Audio/Omni と語彙を共有している。テキスト専用モデルではこれらの埋め込み行は（ほぼ）未学習の可能性が高く、埋め込み行列の統計処理（平均・分散の正規化、未使用行の刈り込み）では除外すべき（＝推論）。
- チャットテンプレートは ChatML。モデルカード Inference > Chat template:
  ```
  <|startoftext|><|im_start|>system
  You are a helpful assistant trained by Liquid AI.<|im_end|>
  <|im_start|>user
  ...<|im_end|>
  <|im_start|>assistant
  ```
  デフォルトのシステムプロンプトが入る。
- **推論モード**：モデルカードは "Reasoning is enabled by default."、`enable_thinking=False` で無効化できるが「特に推論重めのタスクでは一貫しないことがある」と明記。`chat_template.jinja` 側の実際の動作は、`enable_thinking` が真なら生成プロンプトを `<think>` で開いたまま終え、偽なら `<think></think>` を**前詰め（prefill）**して直答させる（Base カードも "prefills an empty thinking trace" と記述）。過去ターンの思考は `preserve_thinking=True` でないと削除される。
- ツール呼び出しは XML 形式（`<tool_call><function=...><parameter=...>`）。`defer_loading=True` の遅延ツール（tool search）に対応し、テンプレートが `<additional_tools>` に定義を差し込む（節 Inference > Tool search）。
- サンプリング推奨（節 Inference）：一般用途 `temperature=0.1, top_k=50, repetition_penalty=1.1`／数学・STEM `temperature=1.0, top_p=0.95, top_k=20`。

---

## 3. 学習ステージ（モデルカード節 Training ＋ ブログ節 Training）

**事前学習（計 22T トークン、2段）**
- Main pre-training: 約 15T（web＋合成）→ 3T（code / math / science、**4K コンテキスト**）。LFM2 と比べ科学論文・リポジトリ単位のコード・数学・知識源を増量。
- Mid-training: 最後の **3.5T**。高品質キュレーション＋エージェント軌跡・ツール呼び出しの比率増。内訳は図の alt テキストに明記：**32K で 3T → 128K 拡張 500B → 256K 拡張 50B**。

**事後学習（4段、LFM3-1.7B）**
1. **SFT：1.75T トークン**（チャット・推論・ツール呼び出し・エージェント軌跡）
2. **Mixed RL**：多ドメイン同時（math, code, SQL, structured output）。報酬に**長さペナルティ**。
3. **MOPD（Multi-domain on-policy distillation）**：**6つの専門 RL 教師**（code, math, tool use, long context, agentic work, enterprise workflows）を1モデルへ蒸留。図の alt テキストより、教師は mixed RL チェックポイントから分岐する。
4. **Agentic RL**：実際のエージェントハーネス内で web browsing〜office work を実行。

**モデルマージについて**：**LFM3 の公式記述にモデルマージは一切出てこない**（ブログ・両モデルカードを全文検索して該当なし）。マージは **LFM2** の post-training 第3段（節 4.4 Stage 3: Model Merging / Appendix B）であり、そこでは model soup / task arithmetic / TIES / DARE / DELLA を並列に試して最良チェックポイントを選ぶ、と書かれている。**LFM2→LFM3 でマージは MOPD に置き換わった**と読める（＝推論）。同様に **DPO 系も LFM3 では使われていない**：LFM2 は節 4.3 で length-normalized な直接アラインメント（LN-DPO と APO-zero を特殊ケースとして含む一般化損失、β=5.0, lr 8e-7→8e-8, global batch 2048, ctx 1024, 2 epoch; Table 5）だが、LFM3 は mixed RL + MOPD + agentic RL。

---

## 4. 「どの層/部品が知識を担い、どれがスタイルを担うか」

**公式情報源にそのような記述は一切ない。** 両モデルカード・ブログを検索しても、層別の役割分担、知識 vs スタイルの局在、どの重みをいじるべきかという記述は存在しない。

関連する公式記述として唯一あるのは：
- モデルカード Model details: 「知識集約タスクには retrieval / search を使うこと」「サイズゆえにエージェント的コーディングや複雑な多段推論には非推奨」
- ブログ節 Benchmarks: 知識系は大型モデルが勝つが「search が知識ギャップをほぼ埋め、HLE のスコアをほぼ倍にする」
- LFM2 report 節 2.1: **global attention（GQA）層は long-range retrieval 能力の回復のために必要**で、conv のみの構成では retrieval-intensive タスクで劣る。「a handful of GQA blocks」があれば gated short conv だけで最良のトレードオフになる。

ここから導ける（＝あくまで**私の推論**、公式の主張ではない）：
- 事実知識の局在として狙うべきは **`feed_forward.w1/w2/w3`**（非埋め込みパラメータの約77%、全層に存在）。MEMIT 系の手法を移植するなら `w2`（down proj）の行が「value」側に相当する。ただし `post_ffn_norm` が出力スケールを正規化するため、rank-1 更新のノルム設計は Llama 系の既定値をそのまま使えない。
- 「文脈からの引き出し・長距離参照」は **6層の full_attention（2,6,10,14,18,22）** に集中しているはず。コンテキスト利用の挙動を変えたいならこの6層、局所的な言い回し・表層スタイルは conv 層（13層）と sliding 層の方が寄与が大きい、という仮説が立つ。ただし**これは LFM2 report の設計根拠からの外挿であり、LFM3 について検証された主張ではない**。
- ヘッド単位の介入は `self_attn.gate_proj`（`[16,2048]`）が最もコストの低い入口。

---

## 5. 公式のファインチューニング指針

モデルカード節 Fine-tuning に書かれているのは**手法と用途の対応表＋Colab ノートブックへのリンクだけ**で、**LoRA の target_modules、学習率、rank などの具体的ハイパーパラメータはモデルカードに一切記載がない**。

- LFM3-1.7B（Instruct）: TRL 経由での customization を推奨。**SFT**（乱雑な文書からの構造化JSON抽出）／**DPO**（検索文書から答える or 断る）／**GRPO**（108ツールのスマホアプリで正しいツールを呼ぶ）／**CPT**（生テキストからトルコ語を習得）の4ノートブック（`Liquid4All/cookbook` の `finetuning/notebooks/lfm3_{sft,dpo,grpo,cpt}_with_trl.ipynb`）。
- LFM3-1.7B-Base: 「新しいドメイン・言語・LFM3-1.7B から大きく外れる挙動」のような**大幅なカスタマイズの出発点**。continued pre-training または full post-training を TRL で。ノートブックは SFT と CPT の2本で、`model_id = "LiquidAI/LFM3-1.7B-Base"` に差し替えて使う。
- 両カード共通の売り文句：「**単一 GPU での短いファインチューニング**で特化できる」（ブログも「every model can be fine-tuned on a single GPU」）。
- 具体的な数値が公式に存在するのは LFM2 Technical Report のみ：
  - SFT（節 4.2）: ctx 32,768、3 epoch、micro-batch 1 + 勾配累積、cosine で **lr 3e-5 → 1e-7**、linear warm-up 500 step（開始 1e-5）、AdamW β=(0.9, 0.95)、weight decay 0.1、grad clip 1.0、eps 1e-8。
  - 直接アラインメント（節 4.3, Table 5）: β=5.0、cosine **8e-7 → 8e-8**、warm-up 0.01、global batch 2048、ctx 1024、2 epoch。
  - これらは **LFM2 の数値であり、LFM3 の公式推奨ではない**。参考値として扱うべき。
- LoRA について：公式ドキュメントに記述が見つからない。もし LoRA を当てるなら、上記の重み名から `target_modules` は手で指定する必要がある（Llama 既定の `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` は FFN 側が全部外れ、conv 層は丸ごと対象外になる）。実務上の候補は `["q_proj","k_proj","v_proj","o_proj","w1","w2","w3","in_proj","out_proj"]`（必要なら `gate_proj` も。ただし LFM3 の `gate_proj` は FFN ではなく **attention のヘッドゲート**なので名前の衝突に注意）＝これは私の推論。

---

## 6. 重みを直接編集する際の落とし穴まとめ（実測に基づく要点）

1. `trust_remote_code=True` 必須（`auto_map` で `modeling_lfm3.py` をロード）。`transformers_version: 5.12.1`。
2. **FFN の重み名が `w1/w3/w2`**（`gate/up/down` ではない）。`w1`=gate、`w3`=up。
3. **`model.embedding_norm` は最終 norm**。埋め込み直後の norm ではない。
4. **`lm_head` が存在しない**（tied）。
5. **層0と層1は attention を持たない**。層種別は `config.layer_types` で必ず分岐する。
6. **`in_proj` の出力行は B / C / x の順**（各 2048 行）。
7. **conv は depthwise `[2048,1,7]`、bias なし**。
8. **sandwich norm により、ブロック出力側（`out_proj`, `w2`）のスケール介入は post-norm で打ち消される**。残差寄与を変えるなら `post_operator_norm` / `post_ffn_norm` のゲイン。
9. **QK-norm により q/k の行スケール介入も効かない**。
10. **global（partial RoPE, theta=1e6）と sliding（full RoPE, theta=1e4, window 256）で位置符号化が別物**。attention 層を一律扱いしない。
11. 画像・音声用トークンの埋め込み行が語彙に同梱されている（ID 124907〜125032 の大半）。埋め込み行列の統計操作時は除外を検討。
12. `sliding_window=256` は非常に小さい。sliding 層は実質的に局所オペレータとして扱える。

---

### 参考リンク（すべて一次情報）
- [LFM3-1.7B model card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- [LFM3-1.7B-Base model card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- [Introducing LFM3 (Liquid AI Blog)](https://www.liquid.ai/blog/lfm3)
- [LFM2 Technical Report, arXiv:2511.23404](https://arxiv.org/abs/2511.23404)
- [TRL fine-tuning docs](https://docs.liquid.ai/lfm/fine-tuning/trl) / [Tool use and tool search](https://docs.liquid.ai/lfm/key-concepts/tool-use)

ダウンロードした一次ファイル（README 2本、`modeling_lfm3.py`、`configuration_lfm3.py`、`chat_template.jinja`、`tokenizer.json`、LFM2 論文テキスト）は `<local>/scratchpad/lfm3\` に保存済み（スクラッチパッドなので永続性なし）。

## 資料メモ: lfm2-arch

# LFM2 技術レポート（arXiv:2511.23404v1）＋ LFM3-1.7B 実装の読解メモ

重要な前提：**LFM2 技術レポートに LFM3 / 1.7B は一切登場しない**（第9章 Conclusion は dense 350M–2.6B と 8.3B MoE(1.5B active) のみ）。LFM3 固有の値は LFM3-1.7B の公式モデルカード・公式ブログ記事（HF blog `LiquidAI/lfm3`）・`config.json`・`chat_template.jinja`・transformers の `modular_lfm3.py` / `modular_lfm2.py` から取った。以下、**【論文】【LFM3公式】【コード】【推論】**でソースを明示する。

---

## 1. アーキテクチャ探索（論文 §2.1 Architecture Optimization Process）

【論文】
- 選定は「品質 × レイテンシ × ピークメモリ」の **Pareto 最適化**。レイテンシは TTFT・デコード遅延・prefill スループットを 4K と 32K コンテキストで測る。
- 手法は "hardware-in-the-loop search procedure"。デバイス予算を破る候補は破棄し、残りを「品質–レイテンシ–メモリ Pareto frontier 上の hypervolume improvement」で順位付け。
- プロファイルは **ExecuTorch (8da4w)** と **llama.cpp (Q4_0)**、実機は Galaxy S24 Ultra と AMD Ryzen AI HX 370。
- 探索空間：カーネルサイズ可変の gated short convolution、**sliding-window attention**、sub-quadratic ブロック（linear attention / SSM / LTC 系）、グループ数とヘッド次元可変の **GQA**、**QK-Norm**、SwiGLU 拡張率、レイアウトパターン、MoE。
- 結論：**「gated short conv 多数 + GQA 少数」の最小ハイブリッド**に収束。linear attention や SSM 演算子を足しても品質は上がらず、デバイス指標はむしろ悪化した。探索ヒューリスティクス自体より目的関数の設計が効いたと明記（進化的探索は旧 STAR 系の話）。候補数は未記載。

【推論】LFM3 が SWA を実際に採用したのは、この探索空間にあった候補が 256K コンテキスト要件下で Pareto に乗ったため、と読むのが自然。論文自身は LFM2 released dense に SWA を使っていない。

---

## 2. ブロック構造

### 2.1 Gated short convolution
【論文 §2.2 LFM2 Dense Models】定義式は
`(B, C, h̃) = Linear(h)` → `y = B ⊙ h̃` → `z = Conv_k(y)` → `o = Linear_out(C ⊙ z)`
- 入力射影は ℝ^d → ℝ^{3d}、特徴次元で **B, C, h̃ の3等分**（各幅 d）。
- `Conv_k` は "a depthwise 1D convolution along the sequence"。LFM2 dense は全モデル **k=3**（Table 1）。
- ブロックの性格づけは "input-dependent multiplicative gating around a depthwise short convolution"。

【コード】`Lfm2ShortConv`（LFM3 もこれを継承）
- `in_proj = Linear(hidden, 3*hidden, bias=conv_bias)`、出力を transpose して `chunk(3, dim=-2)` → **順序は B, C, x**。
- `conv = Conv1d(hidden, hidden, groups=hidden, kernel_size=conv_L_cache, padding=k-1)`（depthwise）。
- データフローは `out_proj(C * conv(B * x))`。`out_proj = Linear(hidden, hidden, bias=conv_bias)`。
- **重みを触るときの注意**：チャンク順は論文の (B, C, h̃) と一致するが、`in_proj.weight` は `[3*hidden, hidden]` の行方向に B / C / x が連結されている。B は「conv に入る前のゲート」、C は「conv の出力ゲート」で役割が非対称。

【LFM3公式】短conv の **kernel は 7**（LFM2 の 3 から拡大）。`config.json` の `conv_L_cache: 7`、`conv_bias: false`。

### 2.2 Attention
【論文 §2.2】GQA + **QK-Norm** + RoPE。Table 1 の dense は heads/KV/head_dim が 16/8/64（350M）, 24/8/64（700M）, 32/8/64（1.2B・2.6B）で **KV グループは全部 8、head_dim は 64**。partial RoPE・output gate・SWA についての記述は**なし**（SWA は探索空間のみ）。

【LFM3公式 + コード + config】LFM3-1.7B は論文から変わっている：
- **head-wise gated attention**：`g_proj = Linear(hidden, num_attention_heads, bias=False)`、sigmoid 出力が**各ヘッドの出力をスカラー倍**してから reshape → `o_proj`。公式ブログは「activation outlier を抑えて量子化に効く」と説明。
- **QK-Norm あり**（`q_norm` / `k_norm`、head reshape 後・RoPE 前に適用。v には norm なし）。公式ブログは QK-norm に言及しないが、コードと Raschka のギャラリーは一致。
- **partial RoPE**：global attention 層のみ `partial_rotary_factor: 0.5`（各ヘッドの高周波側の半分だけ回転）、`rope_theta: 1,000,000`。**SWA 層は full RoPE、`rope_theta: 10,000`**。
- **sliding_window: 256**。

### 2.3 層レイアウト（LFM3-1.7B、config.json の `layer_types` 実値）
```
0 conv, 1 conv, 2 full, 3 conv, 4 sliding, 5 conv, 6 full, 7 conv,
8 sliding, 9 conv, 10 full, 11 conv, 12 sliding, 13 conv, 14 full, 15 conv,
16 sliding, 17 conv, 18 full, 19 conv, 20 sliding, 21 conv, 22 full, 23 conv
```
= **conv 13層 / sliding attention 5層 / full attention 6層**（モデルカードの「13 + 5 + 6」と一致）。
【コード】デフォルト規則は `i % 4 == 2 → full_attention`、`i % 4 == 0 かつ i > 0 → sliding_attention`、他は conv。index 0 は conv、**最終層 23 も conv**。

---

## 3. 正規化の配置（重み編集で最重要の差分）

【論文 §2.2】LFM2 は "All layers use pre-norm RMSNorm."。post-norm / sandwich norm の記述は**なし**。

【LFM3公式】**sandwich norm**：「各ブロックが入力と出力の両方を正規化する」。`config.json` に `use_sandwich_norm: true`、`norm_eps: 1e-5`。

【コード】`Lfm3DecoderLayer` の forward 順序：
1. residual 保存 → `operator_norm(h)` → attention 層なら `self_attn`、conv 層なら `conv`
2. → `post_operator_norm` → residual 加算
3. residual 保存 → `ffn_norm` → `feed_forward` → `post_ffn_norm` → residual 加算

つまり1層あたり RMSNorm が **4本**（`operator_norm`, `post_operator_norm`, `ffn_norm`, `post_ffn_norm`）。`use_sandwich_norm=False` なら post 系は `nn.Identity`。
**編集上の含意**：post 系 norm のゲインを触ると、そのブロックの寄与が residual に加わる前に一律スケールされる。ブロック貢献度の調整は `post_operator_norm` / `post_ffn_norm` の weight が最も直接的な操作点（LFM2 には存在しない操作点）。

---

## 4. FFN（SwiGLU）

【論文 §2.2】MLP は SwiGLU。Table 1 の FF dim は 350M:4608 / 700M:6912 / 1.2B:8192 / 2.6B:10752 / 8B-A1B:7168（MoE は 32 experts, top-4, FF_MoE 1792、最初の2層は dense、normalized sigmoid router + adaptive routing bias）。

【LFM3 config】hidden_size 2048, **intermediate_size 7680**。
【コード】`Lfm2MLP` の射影名は **`w1`, `w3`, `w2`**（`gate/up/down` ではない）。forward は `w2(silu(w1(x)) * w3(x))`。LFM3 の `Lfm3MLP` は `Lfm2MoeMLP` 継承で、デコーダ層側の属性名は **`feed_forward`**。

---

## 5. 埋め込み・トークナイザ・チャットテンプレート

- 【LFM3 config】`vocab_size: 128000`、**`tie_word_embeddings: true`**（= lm_head は embed_tokens と共有）。`max_position_embeddings: 262144`。bos id 124894 / eos id 124900 / pad id 124893。
  → **重み編集の重大な含意**：入力埋め込みを書き換えると出力ロジットの対応行も同時に変わる。語彙方向の操作（特定トークンの抑制など）は untie してから行う必要がある。
- 【論文 §2.2】LFM2 は byte-level BPE、**65,536 語彙**、FIM・tool calling・ChatML 用の特殊トークン。【LFM3公式】LFM3 は **128K 語彙**（LFM2.5-8B-A1B と同じ）。
- 【chat_template.jinja】ChatML 系：`<|im_start|>{role}\n ... <|im_end|>\n`、roles は system/user/assistant/tool。ツール定義は system 内の `<tools>...</tools>`（1行1 JSON、`defer_loading` のものは省略）。ツール結果は tool ロールで `<tool_response>...</tool_response>`。会話途中追加のツールは `<additional_tools>`。
- **tool call 形式**（XML）：
  `<tool_call><function=NAME><parameter=ARG>VALUE</parameter></function></tool_call>`
- **think モード**：assistant の推論は `<think>...</think>` で本文の前に置かれる（テンプレートは `thinking` / `reasoning` / `reasoning_content` から読む）。`enable_thinking` は**デフォルト true**で、生成プロンプト末尾に `<|im_start|>assistant\n<think>` を付ける。false なら `<think></think>` を付けて推論を飛ばす。`preserve_thinking`（デフォルト false）が false のとき、過去ターンの think は空 `<think></think>` に置換・削除される。モデルカードは「`enable_thinking=False` は特に推論重めのタスクで不安定なことがある」と注意書き。
- `<think>` / `</think>` / `<tool_call>` が**単一特殊トークンか分割トークンかは tokenizer_config から確認できなかった**（テンプレート内では正規表現としてのみ出現）。think 挙動を重み側でいじる前に `tokenizer.encode("<think>")` の実測が必要。
- 【未検証】tokenizer_config の `special_tokens_map` には `<|audio|>`, `<|audio_out|>`, `<|image|>`, `<|video|>`, `<|vision_start|>`, `<|vision_end|>` が定義されている（text-only 1.7B でも VL/Audio 兄弟と語彙共有している示唆）。`vocab_size 128000` に対し特殊トークン id が 124893–124900 付近なので、**末尾に未使用 id の余白がある**可能性が高い【推論】。

---

## 6. 学習ステージ

【論文】
- §3.1 Data：dense は英語 ~75% / 多言語 20% / コード 5%、MoE は 60/25/15。コード例の 50% は FIM 目的。
- §3.2 Training stages：dense は **10T トークン、文脈長 4,096**。その後 **mid-training で高品質 1T トークンを文脈長 32,768、LR decay を加速**。8B-A1B は 12T → 同じ mid-training。
- §3.3 Decoupled Top-K KD：教師は **LFM1-7B**、トークンあたり K=32 logits。KL を「binary membership 項」と「conditional Top-K 項」に分解し、**温度は conditional 項にのみ**適用（導出は Appendix A, 式9–17）。→ これは**オフライン蒸留**で、**on-policy distillation の記述はない**。
- §4.1 Post-Training：**SFT → preference alignment → model merging** の3段。
- §4.2 SFT：dense ~5.39M サンプル、8B-A1B 9.24M。12モデルアンサンブルの成功率でカリキュラム順序付け。
- §4.2.2 Protocol：**3 epochs、peak LR 3e-5 → 1e-7 cosine、warmup 500 steps、AdamW(β1=0.9, β2=0.95, wd=0.1)、grad clip 1.0、embedding input dropout 10%、bf16、ZeRO-2 on 8×H100**。
- §4.3 Preference alignment：~1M 会話 → ~700K ペア。応答は SFT チェックポイントからサンプリングし LLM jury で採点。目的は **length-normalized DPO 系**、**β=5.0、max LR 8e-7、2 epochs、global batch 2048、文脈長 1024**。
- §4.4 Model merging：**Model Soup / Task Arithmetic / TIES / DARE / DELLA** を比較し、評価で最良のチェックポイントを選択（式は Appendix B, 式18–23）。
- §4.5 Evaluation：小モデルは厳格パーサで落ちるため、堅牢な出力パースを持つ独自ハーネスを使用。

【LFM3公式】
- **事前学習 22T トークン**。**最終 3.5T が mid-training** で、agentic trace と tool call を増やしたキュレーションデータ。ここで**文脈長を 256K に拡張**。
- post-training は「agentic harness 向けに post-train した」とだけ書かれ、SFT / DPO / on-policy distillation / merging の詳細は**公開されていない**。

---

## 7. 「どの層・どの部品が知識を持ち、どこがスタイルか」

【論文・LFM3公式いずれにも該当する記述はない】。layer-wise の帰属分析、知識編集、スタイル局在に関する節は存在しない。Appendix も KD の導出・merging 式・評価設定・多言語 vision 評価のみ。

【推論（論文の主張からの外挿であり、出典なし）】
- conv 層が 13/24 と最多で局所・表層的な系列処理を担い、full attention 6層が長距離参照を担う、という役割分担は layer_types と partial RoPE の配置（global のみ低周波を回転させない）から示唆される。
- `tie_word_embeddings: true` なので語彙レベルの「知識」と「出力スタイル」は同じ行列に重畳しており、埋め込み操作で両者を分離するのは原理的に困難。
- sandwich norm の post 系ゲイン（`post_operator_norm` / `post_ffn_norm`）は層ごとの貢献を residual 流入前に線形スケールできるため、「知識を壊さずに寄与量だけ減衰させる」実験には最も安全な操作点。
いずれも**論文の裏付けはない**ので、実測（層ごと ablation / causal tracing）が必要。

---

## 8. 公式ファインチューニング指針

【LFM3公式（モデルカード・ブログ）】
- 対応手法：**SFT, DPO, GRPO, continued pre-training (CPT)**。**TRL** 利用、各手法の **Colab notebook（cookbook）**あり。
- 「どのモデルも **単一 GPU** でファインチューニング可能」。
- **LoRA の target modules、学習率、推奨手法の明示は一切ない。**
- 利用上の注意：エージェント的コーディングや複雑な多段推論には非推奨、知識集約タスクは retrieval/search との併用推奨。
【論文 §9.2（LFM2-ColBERT 文脈）】ドメイン適応として「LFM2 backbone を凍結したまま projection 層を学習し続ける」方式に言及（late-interaction モデル限定の話で、LFM3-1.7B の一般的 FT 指針ではない）。

---

## 9. 重み編集用パラメータ名の整理

【コード由来・推論】`modular_lfm3.py` / `modular_lfm2.py` の属性名から導かれる state_dict キー（実チェックポイントでの実名は未検証）：
- `model.embed_tokens.weight` … [128000, 2048]、**lm_head と tie**
- `model.norm.weight`（最終 RMSNorm）
- 各層共通：`model.layers.{N}.operator_norm.weight`, `.post_operator_norm.weight`, `.ffn_norm.weight`, `.post_ffn_norm.weight`
- conv 層（N ∈ {0,1,3,5,7,9,11,13,15,17,19,21,23}）：
  - `model.layers.{N}.conv.in_proj.weight` [6144, 2048]（行方向に B / C / x）
  - `model.layers.{N}.conv.conv.weight` [2048, 1, 7]（depthwise, bias なし）
  - `model.layers.{N}.conv.out_proj.weight` [2048, 2048]
- attention 層（full: 2,6,10,14,18,22 / sliding: 4,8,12,16,20）：
  - `self_attn.q_proj.weight` [2048, 2048]、`k_proj` / `v_proj` [512, 2048]（4 KV heads × 128）、`o_proj` [2048, 2048]
  - `self_attn.q_norm.weight`, `self_attn.k_norm.weight`（head_dim=128 次元）
  - `self_attn.g_proj.weight` [16, 2048]（head-wise sigmoid gate、bias なし）
- FFN：`model.layers.{N}.feed_forward.w1.weight` [7680, 2048]、`.w3.weight` [7680, 2048]、`.w2.weight` [2048, 7680]

---

## 10. 要確認（今回のソースでは確定できなかった点）
1. `<think>` / `</think>` / `<tool_call>` が単一トークンか（embedding 行を直接触れるか）。
2. チェックポイント実物の tensor 名（`model.safetensors.index.json` は 404 = 単一 safetensors の可能性）と `lm_head.weight` が物理的に存在するか。
3. `config.json` の `use_attention_gate` の明示値（コードのデフォルトと公式ブログの記述から true と推定）と `hidden_act`。
4. LFM3 の post-training 詳細（on-policy distillation / merging の有無）。公開されていない。
5. LFM2 論文 Table 1 と LFM3 の GQA 構成の差（8 KV groups × head_dim 64 → 4 KV heads × head_dim 128）の設計理由は未説明。

**主要ソース**：[arXiv:2511.23404v1](https://arxiv.org/html/2511.23404v1)、[LiquidAI/LFM3-1.7B モデルカード](https://huggingface.co/LiquidAI/LFM3-1.7B)、[同 config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json)、[同 chat_template.jinja](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/chat_template.jinja)、[LFM3 公式ブログ](https://huggingface.co/blog/LiquidAI/lfm3)、[transformers modular_lfm3.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/lfm3/modular_lfm3.py)、[modular_lfm2.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/lfm2/modular_lfm2.py)、[Raschka LLM architecture gallery: LFM3-1.7B](https://sebastianraschka.com/llm-architecture-gallery/models/lfm3-1-7b/)

## 資料メモ: lfm2-post

# LFM2 Technical Report (arXiv:2511.23404v1) 精読メモ — LFM3-1.7B の重み直接編集の観点から

出典ファイル（テキスト抽出済み・一時）: `<local>/scratchpad/lfm2.txt`（原本 HTML: 同ディレクトリ `lfm2\lfm2.html`）

**最重要の前提**: この論文は **LFM2 ファミリー専用**で、**LFM3 / LFM3-1.7B への言及は一切ありません**（全文 grep で "LFM3" のヒット 0 件）。リリースされた密モデルは 350M / 700M / 1.2B / 2.6B と MoE の 8B-A1B のみ（§2.2 "Released sizes."）。したがって以下は「LFM3 の直系の先行世代の公式記述」として読む必要があり、LFM3 固有の値は別途 config.json / modeling コードで確認が必須です。

---

## 1. ブロック構造（§2.2 LFM2 Dense Models）

### gated short convolution ブロック（"Gated short convolution block."）
論文が明示する式はそのまま：

- `(B, C, h~) = Linear(h)` — 単一の入力射影 `Linear: R^d → R^{3d}` の出力を**特徴次元で 3 分割**して B, C, h~ を得る（各 `R^{L×d}`）。
- `y = B ⊙ h~` → `z = Conv_k(y)` → `o = Linear_out(C ⊙ z)`
- `Conv_k` は**深さ方向（depthwise）1D 畳み込み**、カーネルサイズ k。`Linear_out: R^d → R^d`。
- 設計意図の記述: "fast local mixing with excelle&#xAD;nt cache behavior on CPUs"（§2.2）。

→ タスクが想定していた「in_proj を B, C, x ゲートに分割」という理解は**論文の記述と一致**します。ただし論文は「B ゲートが conv の前、C ゲートが conv の後」という**順序**まで明示しているので、重みを編集するなら in_proj の 3 分割のどのスライスが pre-gate (B) / post-gate (C) / 本体 (h~) かを取り違えないことが重要（分割順は式の表記順 B, C, h~）。

- 論文のカーネルサイズ: **全密モデルで Conv k = 3**（Table 1 の "Conv k" 列、350M〜2.6B および 8B-A1B すべて 3）。
- §2.1 の "Search space." では kernel size を可変にして探索したと述べる一方、採用値は 3。

### Attention（"Attention and MLP." / §2.1 "Global context blocks"）
論文が述べるのは次の 4 点のみです：
- **GQA**（keys/values をヘッドグループ間で共有、query はマルチヘッド維持）。
- **RoPE**（Su et al. 2024）。
- **QK-Norm**（Dehghani et al. 2023a）。
- Table 1: 全モデルで H/KV/H_size = 16 or 24 or 32 / **8** / **64**。注意ブロック数は 350M/700M/1.2B が 6、2.6B が 8、8B-A1B が 6。層数は 16 / 16 / 16 / 30 / 24。

**論文に書かれていないこと（重要な欠落）**:
- **attention の output gate**: 記述なし。
- **partial RoPE**（一部次元のみ回転）: 記述なし。RoPE は無修飾で言及されるだけ。
- **sliding window attention**: §2.1 の探索空間には "sliding-window attention (Child et al., 2019)" として含まれるが、**採用された密バックボーンの説明には出てこない**。本文中で SWA が実際に使われるのは LFM2-Audio の detokenizer 内の 35M 版（§6.1.3「8 層 = conv 5 + sliding-window attention 3、hidden 512」）のみ。
- （推論）LFM3-1.7B で報告されている SWA 層・partial RoPE・output gate 等は、**LFM2 論文では裏付けられない LFM3 固有の追加**と見るべきです。

## 2. 正規化の配置（§2.2 "Block choices and layout."）
論文の記述は一文だけで、きわめて明快です：

> "All layers use pre-norm RMSNorm"（§2.2）

- つまり **pre-norm RMSNorm のみ**。**sandwich norm / post-norm への言及は皆無**（全文 grep で "sandwich" 0 件、"post-norm" 0 件）。
- 追加の正規化は attention 内の **QK-Norm** のみ。
- （推論）LFM3 が sandwich norm を使うなら、それは LFM2 からの変更点であり、この論文からは導けません。重み編集時は LFM3 の state dict のキー名で norm の個数・位置を直接数えるべきです。

## 3. FFN / SwiGLU サイズ（§2.2, Table 1）
- position-wise MLP は **SwiGLU**（Shazeer 2020）、expansion ratio は「サイズ依存でサーチにより決定」(size-dependent expansion ratio chosen by the search)。
- Table 1 の d_model / FF dim:
  - 350M: 1024 / 4608（×4.5）
  - 700M: 1536 / 6912（×4.5）
  - 1.2B: 2048 / 8192（×4.0）
  - 2.6B: 2048 / 10752（×5.25）
  - 8B-A1B: 2048 / 7168（dense 部）、MoE 部は expert 32 個・Top-k 4・per-expert FF 1792
- MoE（§2.3）: 「安定性のため最初の 2 層は dense、以降全層 MoE」。router は normalized sigmoid + 負荷分散用の adaptive routing bias。expert 自体も SwiGLU MLP。

## 4. tied embeddings
- **論文に記述なし**（"tied" / "lm_head" / "weight tying" いずれも 0 件）。§2.1 の Layout 探索に "options for shared weights and cache reuse" という一文があるだけで、採用の有無は不明。
- （推論）embedding 共有の有無は config（`tie_word_embeddings`）で確認するしかありません。重み編集で lm_head を触る場合、tying の有無で副作用の範囲（出力分布だけか入力埋め込みも巻き込むか）が変わるので、ここは論文に頼れない項目です。

## 5. トークナイザ / chat template / `<think>`（§2.2 "Tokenizer and special tokens."）
- **byte-level BPE、語彙 65,536**。pre-training データで自前学習。英語・**日本語**・アラビア語・韓国語・スペイン語・フランス語・ドイツ語のエンコード効率を重視。JSON 等のコード的データも投入。
- 特殊トークンは 3 用途を明記: **FIM（fill-in-the-middle）**、**tool calling**、**ChatML chat template**。
- **`<think>` 推論モード / reasoning mode の記述は一切ありません**（全文 grep で該当なし。"think" のヒットは MMLU プロンプトの "Think step by step" と参考文献名のみ）。§4 の post-training も SFT → preference alignment → merging の 3 段で、**reasoning 専用段・RLVR・長考モードは存在しない**。
- 数学推論は「SFT データのカテゴリ（dense 7.4% / MoE 26.2%）」として扱われるだけ（Table 4）。
- （推論）LFM3 の語彙が 128k 規模であるとの二次情報があり、もしそうなら LFM2 の 65,536 とは**別トークナイザ**です。LFM3 の `<think>` も LFM2 にはない新要素。

## 6. 学習ステージ

### Pre-training（§3）
- §3.1 データ: dense は **英語 ~75% / 多言語 20% / コード 5%**。多言語は日本語・アラビア語・韓国語・西・仏・独を優先、中・伊・葡は基礎サポート。MoE は英 60 / 多言語 25 / コード 15。コードデータの 50% は FIM 目的。
- §3.2 ステージ: dense は **10T トークン @ context 4,096** → **mid-training 1T トークン（高品質・自然長文含む）@ context 32,768、学習率減衰を加速**。8B-A1B は初段 12T → 同じ 1T mid-training。
- §3.3 蒸留: 教師は **社内版 LFM1-7B**。**Top-K = 32** の教師ロジットのみ保存。KL を連鎖律で (i) Top-K 集合への総質量を合わせる二値 KL `L_B` と (ii) Top-K 内の条件付き KL `L_T` に分解し、**温度は `L_T` だけに適用**（support mismatch を回避）。最終損失はハードラベルの次トークン CE と加重和。τ=1 で forward KL の下界。Appendix A に導出、teacher-weighted な reverse 版の変種も記載。

### Post-training（§4）— 3 段（§4.1 Overview）
目的は (1) chat template を教えて会話アシスタント化、(2) RAG・function calling 等の下流能力向上。

**Stage 1: SFT（§4.2）**
- データ量: dense 4 モデル共通で **約 539 万サンプル / 67 ソース**、8B-A1B は **約 924 万 / 79 ソース**。
- 構成（Table 4a, dense）: general-purpose 26.6%、instruction following 17.1%、RAG 13.2%、real-world chats 10.1%、tool use 10.1%、**off-policy preferences 8.2%**、math reasoning 7.4%、long context 6.7%、other 0.6%。
  - "off-policy preferences" は**選好ペアの chosen 側だけを SFT に入れる**もので、理由は「SFT の分布を preference optimization の目標ポリシーに近づける」ため（§4.2.1）。→ 重み空間で見ると SFT 段で既に DPO のターゲット方向へバイアスがかかっている、という解釈ができます（推論）。
- 多言語（"Multilingual data."）: 多言語を別ドメイン扱いせず**全カテゴリに混入**。**英語 80% / 残り 20% を 7 言語（ar, zh, fr, de, ja, ko, es）に均等配分**。math や tool use も最初から多言語。
- 品質パイプライン（"Data quality pipeline."）: 人手スクリーニング → judge LLM アンサンブルによる採点 → malformed 除去 → **refusal filtering** → **stylistic filtering（常套句・クリシェ除去）** → 完全重複除去 → CMinHash LSH による近重複除去 → **semantic dedup（最も削減量が大きい）** → n-gram + 意味類似による decontamination。
- カリキュラム（"Curriculum learning."）: **12 モデル（LFM2-350M〜Qwen3-235B-A22 まで、dense と MoE 混在）**で各問題の正答率 `p_i` を測り、プロンプト特徴から `p_i` を予測・順位付けするモデルを学習して**易→難の順で SFT**。
- **訓練プロトコル（§4.2.2）— 重み編集に直結する数値**:
  - context length **32,768**（mid-training と一致させる）
  - **3 epochs**、micro-batch 1/GPU + 勾配累積
  - LR: **cosine、max 3e-5 → min 1e-7**、**linear warm-up 500 steps**（初期 1e-5、start factor 1.0）
  - **AdamW: β1=0.9, β2=0.95, weight decay 0.1, eps 1e-8, grad clip 1.0**
  - **埋め込みへの input dropout 10%（訓練時のみ）**。推論レイテンシを守るため**内部 dropout 層は使わない**。
  - bf16 活性/勾配 + fp32 master weights、**ZeRO-2** + strided activation checkpointing、**8× H100-80GB / run**。

**Stage 2: Preference Alignment（§4.3）**
- データ生成（§4.3.1）: ベースは公開 + 自社の instruction/preference 約 **100 万会話**。各会話につき**選ばれた SFT チェックポイントから N=5 応答をサンプル**（instruction データで計 N+1、preference データで N+2 候補）。**LLM jury** で採点し最高＝chosen、最低＝rejected。**同点なら on-policy 応答を優先**（分布シフト緩和）。instruction following の chosen は **CLAIR**（Contrastive Learning from AI Revisions）でさらに改良。スコアフィルタ + 定性フィルタ + 文脈長超過の除去を経て**最終約 70 万会話**。
- 目的関数（§4.3.2）: **長さ正規化 direct alignment の一般形**
  - `L = -E[ ω·f(Δ - m) + λ·g(δ) ]`、`r_θ(x,y) = β log(π_θ/π_ref)`
  - `Δ = r_θ(x,y_w)/|y_w| - r_θ(x,y_l)/|y_l|`（相対項）、`δ = σ(r_θ(x,y_w)/|y_w|) - σ(r_θ(x,y_l)/|y_l|)`（絶対項）
  - 特殊ケース: **length-normalized DPO** {ω=1, f=log σ, m=0, λ=0}、**APO-zero** {ω=0, λ=1, g(x)=x}。
  - 実際には**併用**例として {ω=1, f=log σ, **m=0.1**, **λ=0.2**, g(x)=x} を挙げる。margin m は SimPO 系、絶対項は「生成確率をアンカーする正則化として働く」。
  - **ハイパラ（Table 5）**: **KL 係数 β = 5.0**、cosine、**LR max 8e-7 → min 8e-8**、warm-up 比 **0.01**、**global batch 2048**、**context length 1024**、**2 epochs**。
  - ※ context 1024 は SFT の 32,768 と大きく異なる点に注意（長文脈挙動は実質 SFT 段で決まる、という推論が成り立ちます）。
- **on-policy distillation は行われていません**。"on-policy" は「SFT チェックポイントからの応答サンプリング」の意味でのみ使われ、蒸留は §3.3 の pre-training 時の Top-K KD と §7.2 の ColBERT 用のみ。

**Stage 3: Model Merging（§4.4 + Appendix B）**
- 「追加学習なしに重み空間で複数のファインチューン済みモデルを統合」。安価なので**複数手法を並列に適用して評価で最良を選ぶ**。
- 試した手法: **model soup / task arithmetic / TIES-Merging / DARE / DELLA**。Appendix B に式あり。
  - 実装メモ（Appendix B 冒頭）: "All merging methods operate on model state dictionaries loaded from safetensors"、**テンソル単位でマージし各パラメータの元 dtype を保持**。
  - task arithmetic: `θ_merged = θ_0 + Σ w_i τ_i`（`τ_i = θ_i - θ_0`）。
  - TIES: 上位 k% のみ残す magnitude trim → 多数決符号選出 → 一致パラメータのみ平均（分母は一致重みの和で正規化）。
  - DARE: 確率 p でドロップ、残りを `1/(1-p)` でリスケール。TIES と組み合わせた DARE-TIES も実装。
  - DELLA: 絶対値ランクに応じて**層ごとに**ドロップ率を変える（`p_i = p_min + (ε/n)·r_i`、`p_min = p - ε/2`）。LFM2 では **DELLA + TIES 式の符号選出・disjoint merge を併用**。
- VLM 側（§5.2.4）: 複数候補を内部ベンチで評価し、上位を**単純な linear merge** で統合（§4.4 を参照）。

## 7. 「どの層・どの部品が知識を担い、どれがスタイルを担うか」
- **そのような記述は論文中に一切ありません**。層別・コンポーネント別の帰属分析、知識編集、スタイル方向の局在化などの節・文はありません。
- 間接的に関係しうる記述は 2 箇所だけ:
  - §2.1 / §2.2: 「少数の GQA ブロックが長距離 retrieval を担う」「gated short conv は高速な局所混合」— 機能分担の記述ではあるが、知識 vs スタイルの話ではない。
  - §9.2 "Late Interaction Models": ColBERT では「**projection layer だけを継続学習し LFM2 backbone は凍結**してドメイン適応できる」と述べる（これは retrieval head の話で、生成モデルの知識/スタイル分離の主張ではありません）。
- （推論）したがって「スタイルは最終層近傍、知識は MLP」といった前提を LFM2 論文で正当化することはできません。唯一この論文から取れる重み編集の足場は **§4.4 + Appendix B の task vector 系（task arithmetic / TIES / DARE / DELLA）**で、「能力ごとにファインチューンして τ_i を作り、重み付けして足す／干渉を符号選出で解く」という操作的枠組みです。"This formulation allows us to control the contribution of each fine-tuned capability independently."（Appendix B, Task Arithmetic）が、公式に最も近い「能力の分離可能性」の主張です。

## 8. 公式のファインチューニング指針（LoRA ターゲット、学習率、推奨手法）
- **LoRA への言及は 0 件**。target modules、rank、alpha 等の指針は**この論文には存在しません**（LoRA が出るのは参考文献の Phi-4-mini のタイトル "mixture-of-loras" だけ）。
- 「ファインチューニング指針」として使える公式数値は §4.2.2（SFT）と Table 5（direct alignment）のフルファインチューン設定のみ（上記 6 節に転記）。
- 配布面: §1 と §9.4 で Transformers / llama.cpp / ExecuTorch / vLLM 向けの deployment guide と量子化版を公開、HF の LiquidAI org を参照、と述べるのみ。
- （推論）LFM3-1.7B の LoRA target_modules を決めるには、論文からは「gated short conv 側は `in_proj`(=B,C,h~ の 3d 射影)・`conv`・`out_proj`、attention 側は q/k/v/o、MLP 側は SwiGLU の gate/up/down」という**モジュール構成の理解までが得られる**にとどまり、推奨対象は自分で決める必要があります。特に depthwise conv のカーネル（`Conv_k`, k=3 相当）は LoRA の対象として不適で、in_proj / out_proj / attention / MLP が現実的な候補です。

## 9. 評価・instruction following（§4.5）
- 独自ハーネスを使う理由: 小型モデルは「期待フォーマットで答えられずパーサに落とされる」ため、頑健なパーサを自作。LFM2 / Qwen3 / Llama 3.2 / Gemma 3 / Granite 4.0 の出力癖に対応（Appendix C に詳細、MMLU は "Think step by step ... The answer is (X)" 形式の system prompt 等）。
- instruction following の数値（§4.5 の箇条書き）: **LFM2-1.2B が IFEval 74.89%**（30% 大きい Qwen3-1.7B の 73.98% を上回る）、**LFM2-2.6B が 79.56%**（Llama-3.2-3B 71.43%、SmolLM3-3B 72.44%）、8B-A1B は IFBench 25.85%。論文はこれを **"the efficacy of refining on-policy instruction following data via CLAIR"** の証拠と位置づけています。
- 多言語転移: LFM2-1.2B は GSM8K 58.30% に対し MGSM 55.04%（94.4% 保持）、MMLU 55.23% に対し MMMLU 46.73%（84.5% 保持）。
- 数学: 2.6B が GSM8K 82.41% / MGSM 74.32%（カリキュラム順序の寄与として言及）、8B-A1B は 2.6B 比 MATH 500 +10.6pt、MATH Level 5 +8pt。

## 10. LFM3-1.7B との差分について（この論文の外）
確認のため軽く検索しましたが、**LFM2 論文と同等の LFM3 公式技術論文は見つかりませんでした**。二次情報（HF モデルカード、Raschka の architecture gallery、第三者ブログ）が示す LFM3-1.7B の値は、24 層（gated short conv 13 / SWA 5 / global attention 6）、GQA 16 heads / 4 KV / head_dim 128、RoPE theta 1e6、FFN 7680、context 262,144、語彙 128,000 — これらは**いずれも LFM2 論文の値（16〜30 層、KV 8、head 64、語彙 65,536、context 32,768、SWA 不使用）と一致しません**。出典は二次情報であり未検証データとして扱うべきです（[HF モデルカード](https://huggingface.co/LiquidAI/LFM3-1.7B) / [architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/models/lfm3-1-7b/) / [ApX](https://apxml.com/models/lfm3-1-7b)）。

**結論（推論）**: LFM3-1.7B の重みを直接編集する作業で LFM2 論文を根拠にできるのは、(a) gated short conv の式と B/C ゲートの前後関係、(b) GQA + QK-Norm + RoPE という attention 構成、(c) SwiGLU、(d) pre-norm RMSNorm という規範、(e) §4.4 / Appendix B の task-vector マージ手法群、(f) §4.2.2 / Table 5 のフルファインチューン用ハイパラ、までです。sandwich norm・attention output gate・partial RoPE・sliding window・tied embeddings・`<think>` モード・on-policy distillation・LoRA 指針は**この論文では一切扱われておらず**、LFM3 の config.json と reference modeling コードを一次情報として読む必要があります。


## 資料メモ: lfm3-third

# LFM3-1.7B — 重み直接編集のための技術整理

## 0. 読んだソース（帰属の区別のため明記）

| 種別 | ソース |
|---|---|
| **公式(一次)** | Liquid AI 公式発表 `https://www.liquid.ai/blog/lfm3`、HF モデルカード `https://huggingface.co/LiquidAI/LFM3-1.7B` |
| **公式リリース成果物(= 事実上の一次資料)** | `config.json`、リファレンス実装 `modeling_lfm3.py`(Apache-2.0)、`chat_template.jinja`、`tokenizer.json` |
| **元々の技術論文** | **LFM2 Technical Report (arXiv:2511.23404)** ← **LFM3 の論文は存在しない**。LFM3 の演算子系譜・探索手法・蒸留目的関数はこの LFM2 論文が唯一の formal な出典 |
| **第三者解析** | local-ai-zone の "LFM3: A Technical Deep Dive…"(2026-10-28 初版 / 10-29 改訂) |

検証用にローカル保存したファイル（私が実際に読んで確認した原典）:
- `<local>/scratchpad/lfm3_config.json`
- `<local>/scratchpad/modeling_lfm3.py`
- `<local>/scratchpad/ct.jinja`
- `<local>/scratchpad/lfm3dd.txt`（Deep Dive 全文テキスト化）

**Deep Dive 自身の帰属宣言**（"📋 Methodology Note" 節）: アーキ解析は `config.json` と `modeling_lfm3.py` を直接引用、演算子系譜は LFM2 論文、**パラメータ総数・KV キャッシュ量・状態サイズは「our derivations」と明示**。ベンチは全て Liquid 公表値。

---

## 1. ブロック構造

### 1.1 24層スケジュール
- **公式(モデルカード / 公式ブログ "New architecture for more expressivity")**: 24層 = conv 13 / SWA 5 / global attention 6。順序は非記載。
- **Deep Dive "2.1 The Exact 24-Layer Schedule"**: `layer_types` を逐語引用し「conv,conv → (global,conv,SWA,conv)×5 → global,conv」。
- **私の検証(config.json 原文)**: 一致。conv = idx 0,1,3,5,…,23 の13層、`full_attention` = 2,6,10,14,18,22、`sliding_attention` = 4,8,12,16,20。**attention 層が隣接しない**のは事実。

### 1.2 Gated short convolution
- **公式**: kernel size 7（LFM2 は 3）のみ言及。
- **LFM2 論文(Architecture 節, formal 定義)**: `Linear: R^d → R^3d` で B, C, h̃ に分割 → `y = B ⊙ h̃` → `z = Conv_k(y)`（depthwise, 因果的） → `o = Linear_out(C ⊙ z)`。論文の表1では **k=3**（LFM2 全モデル）。構造は LFM3 と同一で kernel だけ変更、という Deep Dive "2.2" の主張は妥当。
- **私の検証(`modeling_lfm3.py` Lfm3Conv)**: 以下が重み編集上の確定事実。
  - `in_proj`: `Linear(2048 → 6144, bias=False)`。**`BCx.transpose(-1,-2).chunk(3, dim=-2)` なので行ブロック順は厳密に `[0:2048]=B, [2048:4096]=C, [4096:6144]=x`**。← 編集時に最重要。Deep Dive は "(B, C, x) = W_in h" と書いており順序は正しい。
  - `conv`: `nn.Conv1d(2048, 2048, kernel_size=7, groups=2048, bias=False, padding=6)` → 完全 depthwise、1チャネル7タップ = 14,336 重み/層。
  - `out_proj`: `Linear(2048 → 2048, bias=False)`。
  - デコード時 conv state は `kernel-1 = 6` フレーム（Deep Dive "2.2" の記述どおり）。
  - **document-aware conv**: `seq_idx` によるセグメント化 conv（`_segmented_conv`）が実装されており、packed prefill で文書境界を跨がない。Deep Dive が「genuinely novel bit」と呼ぶ部分は実装に実在。
  - 幅7用の専用 Triton カーネル(`lfm3_causal_conv1d`)が必要。コード内に `use_kernels = 2 <= self.conv_kernel_size <= 4` があり、汎用 `causal_conv1d` が幅2–4限定という Deep Dive の指摘は**コード上で裏付けられる**。

### 1.3 Attention
- **公式ブログ**: head-wise gated attention（sigmoid ゲートがヘッド毎の出力をスケール）、目的は「量子化を損なう activation outlier の抑制」と「学習安定性」。partial RoPE は global 層のみ、SWA は full RoPE。**GQA・QK-norm・ヘッド数は公式ブログでは非記載**（モデルカードにも無い）。
- **Deep Dive "2.3 Attention: GQA 4:1, QK-Norm, and the Head Gate"**: Q16 / KV4 / head_dim 128、QK-RMSNorm(eps 1e-5) は RoPE 適用**前**、ゲートは `W_gate ∈ R^(2048×16)`、**ブロック入力(= operator_norm 後)から計算**され、attention 混合**後**・`o_proj` **前**に適用。「ヘッドを再重み付けするだけで attention パターンを疎化しない」と注記。
- **私の検証(`Lfm3Attention.forward`)**: 全て正確。`q_norm`/`k_norm` は `Lfm3RMSNorm(head_dim)` でヘッド単位、`apply_rotary_pos_emb` より前。`gate = sigmoid(self.gate_proj(hidden_states))`、`attn_output * gate` → `o_proj`。bias は Q/K/V/O/gate 全て無し。
- **重み名**: `q_proj, k_proj, v_proj, o_proj, gate_proj, q_norm, k_norm`。

### 1.4 RoPE（partial / zero-tail）
- **公式**: global 層は「各ヘッド次元の高周波側半分のみ回転」、SWA は full RoPE。theta 値は公式ブログ・カードに無し。
- **config.json(一次)**: `full_attention: {partial_rotary_factor: 0.5, rope_theta: 1,000,000}`、`sliding_attention: {rope_theta: 10,000}`(partial 指定なし=full)、`sliding_window: 256`、`max_position_embeddings: 262,144`。
- **Deep Dive "2.4"**: 実装が "zero-tail partial rotation" と呼ぶ方式 — inv_freq を**128次元フル進行で計算し、後半64周波数をゼロ埋め**。Gemma 式の「64幅スライスだけ回す」とは異なり、回転側の周波数間隔が full-RoPE と同一になる、と指摘（「checkpoint surgery をする人に効く」とも明記）。
- **私の検証(`compute_default_rope_parameters`)**: 完全に一致。`inv_freq = 1/base^(arange(0,64,2)/128)` ＋ `zeros(32)` を concat。コード内 docstring も "zero-tail partial rotation" を使用。
- **⚠ 私の追加推論（Deep Dive も公式も書いていない、重み編集で実害が出る点）**: `rotate_half` レイアウト＋`emb = cat(freqs, freqs)` のため、**回転されるのは次元 {0–31, 64–95}、無回転(content channel)は {32–63, 96–127}**。「先頭64次元が回る」という連続スライスの理解は誤り。Q/K の次元単位の編集・プルーニング・context 拡張計算はこのインターリーブ前提で行う必要がある。

---

## 2. 正規化の配置（sandwich norm）
- **公式ブログ**: "sandwich norm" — 各ブロックが入力と出力の両方を正規化、の一文のみ。
- **Deep Dive "2.5 Sandwich Norm — Four RMSNorms per Layer"**: 公式の説明は実装を "understates" すると述べ、`operator_norm → Mixer → post_operator_norm → +residual`、`ffn_norm → SwiGLU → post_ffn_norm → +residual` の4 RMSNorm/層 ＋ 最終 `embedding_norm`（名前は embedding だが**最終層後、LM head 前**に適用）、入力埋め込み側には norm 無し、と説明。合計 97 個・約0.2M params。
- **私の検証(`Lfm3DecoderLayer.forward`, `Lfm3Model`)**: 完全に一致。`config.use_sandwich_norm: true` で post 側が有効。LFM2 論文は "All layers use pre-norm RMSNorm" なので、**post-norm 追加は LFM3 の変更点**（論文との差分として私が確認）。
- 編集上の含意: 各サブレイヤ出力に乗算スケールが2段（post_*_norm.weight）あるため、**mixer や FFN の出力重みを直接スケールしても post-norm の RMS 正規化で大きさが打ち消される**。残差への寄与を増減させたいなら `post_operator_norm.weight` / `post_ffn_norm.weight` を触るのが唯一の線形な効き口。

---

## 3. FFN（SwiGLU）
- **公式**: 非記載（公式ブログ・カードに FFN 設計も次元も無い）。
- **config.json**: `hidden_size 2048`, `intermediate_size 7680`。
- **実装**: `Lfm3MLP = w2(silu(w1(x)) * w3(x))`、bias 無し。**重み名は `w1`(gate), `w3`(up), `w2`(down)** — Llama 系の `gate_proj/up_proj/down_proj` ではない点に注意（LoRA の target_modules 指定でそのままだと当たらない）。
- **Deep Dive "2.6 The FFN: SwiGLU at 3.75×, in Every Layer"**: 拡張率 3.75×、conv 層にも全層付随、47.2M×24 ≈ 1,133M ≈ **全パラメータの66%**。
- LFM2 論文との比較（私の確認）: LFM2-1.2B は d_model 2048 / FF 8192、LFM2-8B-A1B は FF 7168。LFM3 の 7680 はその中間で、FF 比率を下げて層数を 16→24 に増やした形。

---

## 4. Tied embeddings とパラメータ配分
- **config.json**: `tie_word_embeddings: true`、`vocab_size: 128000`。
- **公式**: 語彙 128K は LFM2.5-8B-A1B と共用、非ラテン文字の効率化が目的（公式ブログ）。tying には言及なし。LFM2 論文は byte-level BPE **65,536** 語彙なので**語彙は世代間で別物**。
- **Deep Dive "2.7 Where the 1.73 Billion Parameters Go"**（著者自身の導出と明記、合計はモデルカードと一致）: embeddings 262.1M(15%) / FFN 1,132.5M(66%) / conv 218.3M(13%) / attention 115.7M(7%) / norms ~0.2M。「"cheap sequence mixing, expensive channel mixing"」と総括。
- **⚠ 重み編集での最重要点（私の指摘）**: tying により `lm_head.weight` は `embed_tokens.weight` と同一テンソル。**出力ロジットだけを狙って特定トークン行を編集すると入力埋め込みも同時に変わる**（例: `<think>` の抑制目的で行を潰すと、プロンプト中の `<think>` の意味表現も壊れる）。分離したいなら untie してから編集する必要がある。

---

## 5. Tokenizer / chat template / `<think>`
- **モデルカード(公式)**: ChatML、`<|startoftext|>` 開始、デフォルトシステムプロンプト有り、生成プロンプトは `<think>` で終わる。**reasoning はデフォルト ON**。`enable_thinking=False` は「"can be inconsistent, especially for reasoning-heavy tasks"」と公式が自ら注意。直前ユーザーメッセージより前のターンの reasoning は `preserve_thinking=True` でないと削除。ツール呼び出しは JSON ではなく XML (`<tool_call>`, `<function=…>`, `<parameter=…>`)。`defer_loading=True` のツールは検索されるまでプロンプトに載らず、`tool_reference` で `<additional_tools>` に注入。
- **推奨サンプリング(公式カード)**: 一般用 `temperature 0.1, top_k 50, repetition_penalty 1.1` / 数学・STEM `temperature 1.0, top_p 0.95, top_k 20`。
- **Deep Dive "6.3 Chat Template, Thinking, and Tool Calling" / "6.4 Sampling Parameters"**: 上記を正確に再述。加えて「ベンチ表自体は temperature 0.6 / top_p 0.95 で取られており推奨値と一致しない」と著者が注記（著者の観察）。
- **私の検証(`chat_template.jinja`, `tokenizer.json`)**: `enable_thinking` / `preserve_thinking` / `defer_loading` / `tool_reference` / `<additional_tools>` が実際にテンプレートに存在。特殊トークン ID（**重み編集の実アドレス**）:
  - `<|pad|>` 124893 / `<|startoftext|>` 124894 / `<|endoftext|>` 124895 / `<|fim_pre|>`–`<|fim_suf|>` 124896–98 / `<|im_start|>` 124899 / `<|im_end|>` 124900 / **`<think>` 124901 / `</think>` 124902** / `<|tool_list_start|>` 124903 … `<|tool_call_end|>` 124906、以降 `<image>` と `<|img_row_*_col_*|>` 系。
  - `<think>` と `</think>` は**単一トークン**。思考モードを重みレベルで扱うなら操作対象はこの2行（ただし §4 の tying 問題あり）。eos は `<|im_end|>`。
  - 画像系トークンまでテキストモデルの語彙に含まれる（同一 backbone からの分岐のため）。

---

## 6. 学習ステージ
- **公式ブログ "Training" ＋ モデルカード "Training recipe"**（両方一次）:
  - 事前学習 **22T トークン**（LFM2 は約15T）。モデルカードはさらに細かく: 主段階 web+synthetic 約15T → code/math/science 3T（4K context）。
  - **mid-training**: 最後の 3.5T を高品質・agentic trace / tool call 多めで。モデルカードでは「curated agentic 3T(32K) → 128K 拡張 500B → 256K 拡張 50B」。context 256K はここで獲得。
  - Post-training 4段階: ① **SFT 1.75T トークン** ② **mixed RL**（math/code/SQL/structured output、報酬に長さペナルティ） ③ **MOPD = multi-domain on-policy distillation**（code/math/tool use/long context/agentic/enterprise の6 RL 教師 → 1汎用モデル） ④ **agentic RL**（実ハーネス内タスク）。
  - **DPO・model merging は LFM3 の公式記述には無い**（学習パイプラインとしては出てこない。DPO は後述の fine-tuning notebook の話としてのみ登場）。
- **Deep Dive "5.2 Post-training: Four Stages to an Agent"**: 上記を正確に再述。著者の付加は（a）SFT 1.75T は事前学習予算の約8%で「post-training としては破格」、（b）MOPD を DeepSeek の "cultivate experts, then merge" 系譜に位置付ける、（c）MOPD は LFM2 論文の tempered decoupled Top-K 蒸留目的の発展形 — **いずれも著者の比較であり Liquid の言明ではない**（著者も "These are comparisons, not Liquid statements" 相当の注記）。（d）**「LFM3 の technical report / ablation は未公開」と明記**。
- **LFM2 論文（元の技術論文）側の確定事実（私が読んだ範囲）** — LFM3 では置き換えられている可能性があるが、唯一の formal な出典:
  - 蒸留: 教師 LFM1-7B、**Top-K=32 ロジットのみ**。KL を連鎖律で ℒ_B（Top-K 集合に入るかの binary KL、temper しない）と ℒ_T（Top-K 内条件付き KL、τ で temper）に分解。truncated 分布を temper したときの support mismatch を避けるのが狙い。hard label CE と併用。
  - カリキュラム: 12モデルの正答率を難易度スコアにして easy→hard 順。
  - **post-training は3段階**（SFT → length-normalized direct preference alignment → **parameter-space model merging**）。SFT: 3 epoch / 32,768 context / cosine LR **3e-5 → 1e-7**、warmup 500 steps(1e-5 から)、AdamW β=(0.9,0.95), wd 0.1, grad clip 1.0、**dropout は入力埋め込みのみ10%**、8×H100。
  - Preference: 約1M 会話×N=5 サンプル → LLM jury で best/worst、CLAIR で refine、最終約700K。目的関数は**長さ正規化した direct alignment loss**（relative margin + absolute 項、`β log(π_θ/π_ref)/|y|`）で **DPO と APO-zero を特殊ケースとして含む**。β=5.0、LR 8e-7→8e-8、global batch 2048、context 1024、2 epoch。
  - **Model merging**: Model Soup / Task Arithmetic / TIES / DARE / DELLA を候補チェックポイントに並列適用し、評価で最良を選択（詳細は Appendix B）。
  - ※ LFM3 では merging の代わりに MOPD が据えられている、というのが公式記述からの読み取り（**私の推論**）。

---

## 7. 「どの層・どの要素が知識を担い、どれがスタイルを担うか」
- **Deep Dive: 該当する記述は一切無い。** 近いのは "2.6" / "2.7" の「FFN が全パラメータの2/3を占めるので、FFN 射影への LoRA はパラメータ質量の2/3に触れる」という**著者の推論**（Liquid の指針ではない、と自ら注記）。
- **公式(ブログ / カード): 記述なし。**
- **LFM2 論文: 層別感度分析も knowledge/style の分離に関する記述も無い**（私が全体を通して確認。Appendix B 本文は取得できていないが、本文中・節構成に該当分析なし）。
- 関連する唯一の間接情報（公式カード "The local-first reality check" 相当）: 知識集約タスクには retrieval と併用せよ、HLE はツール併用でほぼ倍になる。つまり**知識は重みに持たせない設計**という製品側の方針。
- → **私の判断**: 「知識は FFN、スタイルは attention」のような層分担主張を、LFM3 の公式資料・Deep Dive・LFM2 論文のいずれからも引き出せない。重み編集方針を立てるなら、一般的な transformer 知見の転用になるが、LFM3 は **FFN が全層に付く／sequence mixer の過半が conv** という点で典型的 transformer と構造が異なるため、一般知見の外挿は自前の検証（層別 ablation）で裏取りすべき。

---

## 8. 公式のファインチューニング指針
- **モデルカード(公式)**: 推奨フレームワークは **TRL**。Colab notebook 4本 — **SFT**（乱雑な文書からの構造化 JSON 抽出）、**DPO**（取得文書から答える／答えを拒否する）、**GRPO**（108ツールの電話アプリでのツール呼び出し）、**CPT**（生テキストからトルコ語を学習）。
- **公式ブログ "Made for specialized intelligence"**: 全モデルが単一 GPU で fine-tune 可能。実例として VL を風力ブレード画像約3,000枚・SFT+GRPO・A100 1枚・数時間で欠陥分類 <10% → 67%。robotics 側で **rank-32 LoRA アダプタ**（約40,000サンプル、MI325X 1枚で約6 GPU時間）という**唯一の具体的 LoRA 設定**が出てくるが、これは robot orchestration 用で、target modules も LR も非開示。
- **LoRA の target modules・学習率・推奨ハイパラは、公式カード・公式ブログ・Deep Dive のいずれにも無い。**（Deep Dive "6.5 Fine-Tuning on a Single GPU" も notebook と VL 実例の再述のみ。）
- LFM2 論文にも LoRA の記述は一切無い（自社学習時の SFT/DPO ハイパラのみ、§6 に転記済み）。LFM2-Audio が「backbone 凍結＋MLP connector のみ学習 → 全解凍」、§9.2 future work で「backbone 凍結・projection のみ学習でのドメイン適応」を提案している程度。

---

## 9. 直接重み編集のための実務メモ（明示的に私の推論／検証）

1. **テンソル名**: `model.layers.{i}.` 配下に `operator_norm, post_operator_norm, ffn_norm, post_ffn_norm, feed_forward.{w1,w3,w2}` ＋ conv 層なら `conv.{in_proj,out_proj,conv}`、attention 層なら `self_attn.{q_proj,k_proj,v_proj,o_proj,gate_proj,q_norm,k_norm}`。bias は全モデルでゼロ本。LoRA を当てるなら Llama 既定の `gate_proj/up_proj/down_proj` 名では当たらない。
2. **`in_proj` の行ブロック順 B/C/x** と **conv が `groups=hidden_size` の完全 depthwise** は、重み並べ替え・チャネル剪定の前提。
3. **partial RoPE の実次元は {0–31, 64–95} が回転、{32–63, 96–127} が無回転**（インターリーブ）。Deep Dive の「高周波側の半分」は概念としては正しいが、連続スライスではない。
4. **sandwich norm のため mixer/FFN 出力の直接スケーリングは post-norm に吸収される**。残差寄与を触るなら `post_*_norm.weight`。
5. **tied embeddings**: `lm_head` と `embed_tokens` は同一テンソル。`<think>`(124901)/`</think>`(124902) 等の行編集は入出力両方に効く。
6. **層ごとの役割差が大きい**: KV キャッシュを持つのは global 6層のみ（12KB/token、128K で 1.6GB — Deep Dive "2.8" の導出で、合計値は Liquid 公表値と一致）。SWA 5層は 256 窓固定、conv 13層は 6 フレーム状態のみ。長文脈挙動を重み編集で変えたいなら実質 global 6層（idx 2,6,10,14,18,22）が唯一の操作点。
7. **head gate (`gate_proj`, 2048×16)** はヘッド単位の増幅器として最も安価な介入点（1層あたり32,768パラメータ）。ただし Deep Dive "8. What's Still Unknown" が指摘するとおり、**ゲートがどれだけ疎に動くか・fine-tune 後にどう変わるかの測定は公開されていない**。

## 10. 未解明として押さえるべき点（Deep Dive "8. What's Still Unknown" ＋ 私の確認）
- **LFM3 の technical report / ablation は未公開**（kernel 7 の選定、head gate の ablation、zero-tail RoPE の設計根拠、探索空間の勝者は全て未説明）。`config.json` と `modeling_lfm3.py` が最深の公開資料。
- RULER 128K が Qwen3.5 に劣る（65.56 vs 84.63/87.11）原因は不明。Deep Dive は「global 層が 64/128 次元しか回さず SWA が 256 窓なので位置精度が構造的に不足」という**仮説を提示し、自ら "unproven" と明言**（"2.4" と "8"）。
- thinking OFF の信頼性は Liquid 自身が不安定と認めている。
- 学習コスト（FLOPs / GPU 時間）、独立再現、llama.cpp 上流サポート時期は未公開。

## 資料メモ: liquid-docs

## 調査結果: Liquid AI LFM / LFM3-1.7B — 公式ドキュメント・論文・公開コードの読解

### 0. 出典と、その「公式性」の階層

| # | 出典 | 位置づけ |
|---|---|---|
| S1 | [LFM2 Technical Report](https://arxiv.org/abs/2511.23404) (arXiv:2511.23404, 2025-11-28, Amini ほか33名) | **唯一の査読形式の技術論文**。LFM3 の論文は存在しない(検索で確認) |
| S2 | [LFM3 リリースブログ](https://www.liquid.ai/blog/lfm3) (2026-10-27、[日本語版](https://www.liquid.ai/ja/blog/lfm3)) | LFM3 の一次情報。model card の `@article{liquidAI2026LFM3}` が引用先として指定 |
| S3 | [HF model card `LiquidAI/LFM3-1.7B` README.md](https://huggingface.co/LiquidAI/LFM3-1.7B) | 一次情報。学習レシピ図を含む |
| S4 | 公開重み同梱の `config.json` / `modeling_lfm3.py` / `chat_template.jinja` / `tokenizer_config.json` | **最も確度が高い**。ブロック構造はここで確定 |
| S5 | docs.liquid.ai の Fine-tuning 系ページ (`overview` / `trl` / `unsloth` / `liquid-finetune` / `datasets` / `halo`)、`key-concepts/thinking`、`guides/migration-guide` | 公式ガイダンス |

**重要**: docs.liquid.ai に**アーキテクチャ解説ページは存在しない**(`llms.txt` の全索引で確認)。LFM3 のブロック内部構造は S4 のコードが唯一の一次情報。

---

### 1. LFM3-1.7B のブロック構造(S4 = 公開コード、確定事実)

`config.json` 全文(主要項目):
```
hidden_size 2048 / intermediate_size 7680 / num_hidden_layers 24
num_attention_heads 16 / num_key_value_heads 4 / head_dim 128
vocab_size 128000 / norm_eps 1e-5 / use_sandwich_norm true / tie_word_embeddings true
conv_L_cache 7 / conv_bias false / sliding_window 256 / max_position_embeddings 262144
rope_parameters: full_attention {theta 1e6, partial_rotary_factor 0.5}
                 sliding_attention {theta 10000}  ← partial 指定なし=フル RoPE
bos 124894 / eos 124900 / pad 124893
```

**層の並び(`layer_types`、24層の実配列)** — ブログの「13 conv / 5 SWA / 6 global」と一致:
```
0 conv, 1 conv, 2 full, 3 conv, 4 sliding, 5 conv, 6 full, 7 conv, 8 sliding, 9 conv,
10 full, 11 conv, 12 sliding, 13 conv, 14 full, 15 conv, 16 sliding, 17 conv,
18 full, 19 conv, 20 sliding, 21 conv, 22 full, 23 conv
```
→ 先頭2層が conv、以降 `conv, attn` の交互で、attn 側が full / sliding を交互に取り、最終層は conv。

#### 1.1 Gated short convolution (`Lfm3ShortConv`、13層)
```python
self.in_proj  = nn.Linear(2048, 3*2048, bias=False)   # conv_bias=False
self.conv     = nn.Conv1d(2048, 2048, kernel_size=7, groups=2048, bias=False, padding=6)
self.out_proj = nn.Linear(2048, 2048, bias=False)
# forward:
BCx = self.in_proj(h).transpose(-1,-2)
B, C, x = BCx.chunk(3, dim=-2)      # ← チャネル次元で 3分割。順序は B, C, x
h = B * x ; h = Conv7(h) ; y = C * h ; y = out_proj(y.transpose(-1,-2))
```
- **ゲート順序が重要**: `in_proj` 出力 6144ch のうち **[0:2048]=B(前ゲート)、[2048:4096]=C(後ゲート)、[4096:6144]=x(本体)**。重みを直接編集するなら `in_proj.weight` は行方向にこの3分割で意味が変わる。
- S1 (LFM2 論文 2.2) の式と同一: `(B,C,h̃)=Linear(h), y=B⊙h̃, z=Conv_k(y), o=Linear_out(C⊙z)`、depthwise 1D causal conv。**kernel は LFM2 が k=3、LFM3 が k=7**(S2 が明記、S4 の `conv_L_cache: 7` で確認)。
- 実装注: `causal_conv1d` カーネルは幅2〜4のみ対応のため、LFM3 は専用 Triton カーネル(`lfm3_conv.py`)+ PyTorch fallback。
- パディング位置の再マスク、`seq_idx` によるパックド文書境界処理あり(学習時にドキュメント境界をまたがせない)。

#### 1.2 Attention (`Lfm3Attention`、full 6層 + sliding 5層)
```python
q_proj: 2048 -> 2048   (16 heads x 128)
k_proj: 2048 -> 512    (4 KV heads x 128)   # GQA、grouped=4
v_proj: 2048 -> 512
o_proj: 2048 -> 2048
q_norm, k_norm = Lfm3RMSNorm(128)           # head_dim 単位の QK-RMSNorm
gate_proj: 2048 -> 16  (= num_attention_heads)   # ★ヘッド単位の sigmoid 出力ゲート
```
- QK-norm は **head_dim 次元で、q_proj/k_proj の直後・RoPE 適用前**に掛かる。
- 出力ゲート: `gate = sigmoid(gate_proj(h)).unsqueeze(-1)` を `attn_output` に乗算 → S2 の「A sigmoid gate scales each head's output」。**ヘッド単位(16スカラー/トークン)**で、head_dim 単位ではない。
- **`gate_proj` という名前の罠**: LFM3 では `gate_proj` は **FFN のゲートではなく attention のヘッドゲート (2048→16)**。Llama/Qwen の `gate_proj` と同名だが全く別物。
- sliding_window=256 は `layer_types[i]=="sliding_attention"` の層のみに設定(それ以外は `None`)。
- RoPE は float32 で計算。`Lfm3RotaryEmbedding` は層タイプ別に inv_freq バッファを持つ(Gemma 3 方式)、conv 層はバッファ無し。
- **partial RoPE の実装方式**: 「回転次元を縮める」のではなく**周波数列の後半をゼロで埋める**。`rope_angles = int(0.5*128)//2 = 32` → inv_freq の先頭32個はフル head_dim の進行(`base**(2i/128)`)、残り32個は 0。`rotate_half` レイアウトなので、ペア (i, i+64) のうち **i<32 のペアだけ回転、i>=32 は無回転**。S2 の「highest-frequency half のみ回転」と整合。
- sliding 層は `partial_rotary_factor` 未指定=1.0 → フル RoPE、theta 10000。S2 の「SWA layers keep full RoPE」と一致。

#### 1.3 正規化配置 — sandwich norm(S4 で確定、S2 が言及)
`Lfm3DecoderLayer` は 1層あたり **RMSNorm 4個**:
```python
residual = h
h = operator_norm(h)         -> self_attn or conv
h = post_operator_norm(h)    # ★ sandwich: 残差加算の「前」
h = h + residual
ffn_out = post_ffn_norm( feed_forward( ffn_norm(h) ) )
h = h + ffn_out
```
- つまり **pre-norm + (残差分岐の出口に) post-norm** = sandwich。`use_sandwich_norm=False` なら post_* が存在しない pure pre-norm に退化する(LFM2 は S1 2.2 で「All layers use pre-norm RMSNorm」= post-norm なし)。**LFM2 → LFM3 の変更点**。
- 最終 norm の名前が **`model.embedding_norm`** (`Lfm3Model.__init__` の 603行、適用は層ループ後の 760行)。名前は embedding 用に見えるが実体は final norm。重み名を grep して探すときの罠。

#### 1.4 FFN(SwiGLU)
```python
class Lfm3MLP:  w1: 2048->7680 ; w3: 2048->7680 ; w2: 7680->2048
forward: w2( silu(w1(x)) * w3(x) )
```
- **名前は `w1`/`w2`/`w3`**。Llama 流の `gate_proj`/`up_proj`/`down_proj` は**存在しない**。対応は w1=gate、w3=up、w2=down。
- `intermediate_size 7680` は hidden 2048 の 3.75倍。全24層に FFN がある(conv 層にも attn 層にも)。
- S1 Table 1 の LFM2 は d_model 2048 / FF 8192 (1.2B) 、8B-A1B は FF 7168。

#### 1.5 tied embeddings
`tie_word_embeddings: true` → **`lm_head.weight` は `model.embed_tokens.weight` と同一テンソル**。128000×2048 ≈ 262M params(全体 1,728,801,536 の約15%)。
→ **重みを直接編集する場合、embedding を触ると出力ロジット側も同時に変わる**。片側だけ変えたいなら untie が必要。

#### 1.6 重み名マップ(直接編集用)
```
model.embed_tokens.weight                       (= lm_head、tied)
model.embedding_norm.weight                     (final norm)
model.layers.{i}.operator_norm.weight
model.layers.{i}.post_operator_norm.weight
model.layers.{i}.ffn_norm.weight
model.layers.{i}.post_ffn_norm.weight
model.layers.{i}.feed_forward.{w1,w2,w3}.weight
# conv 層 (i = 0,1,3,5,7,9,11,13,15,17,19,21,23)
model.layers.{i}.conv.in_proj.weight            (6144x2048、行 B|C|x)
model.layers.{i}.conv.conv.weight               (2048x1x7、depthwise)
model.layers.{i}.conv.out_proj.weight
# attn 層 (full: 2,6,10,14,18,22 / sliding: 4,8,12,16,20)
model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight
model.layers.{i}.self_attn.{q_norm,k_norm}.weight   (各128次元)
model.layers.{i}.self_attn.gate_proj.weight         (16x2048、ヘッドゲート)
```
(`model.safetensors.index.json` は無し=単一 safetensors。bias は conv_bias=false のため全層なし)

---

### 2. tokenizer / chat template / `<think>`(S4 + S5)

- vocab 128,000(S1 の LFM2 は byte-level BPE 65,536 → **LFM3 で倍増**)。S2 は「LFM2.5-8B-A1B と同じ 128K 語彙、非ラテン文字の効率が良い」と記載。
- special: `<|startoftext|>`(bos 124894)、`<|im_end|>`(eos 124900)、`<|pad|>`(124893)。テキスト専用モデルでも `<|image|>`/`<|video|>`/`<|audio|>`/`<|vision_start|>`/`<|vision_end|>`/`<|audio_out|>` がトークナイザに存在(LFM3 ファミリ共通トークナイザ)。
- `tokenizer_config.json` に `chat_template` キーは**無い**。テンプレートは別ファイル `chat_template.jinja`(12,129 bytes)。
- ChatML 形式: `<|im_start|>{role}\n ... <|im_end|>\n`。system は messages[0] が system のときのみ、ツール定義は system プロンプト末尾に `<tools>\n...\n</tools>` として連結。
- **`<think>` の扱い**:
  - `enable_thinking` の既定は **true**。`add_generation_prompt` 時、true なら `<|im_start|>assistant\n<think>` まで出力、false なら `<think></think>` を**空で埋める**。
  - assistant メッセージは `message.thinking` / `.reasoning` / `.reasoning_content` のいずれかから `<think>...</think>` を復元。
  - 既定では**最後の user メッセージより前の reasoning を履歴から削除**(`keep_thinking = preserve_thinking or loop.index0 > ns.last_user_index`)。削除時は content 内の `</think>` 以前を切り落として `<think></think>` を前置。
  - `preserve_thinking=True` で全履歴の reasoning を保持。
  - 公式ガイダンス(`key-concepts/thinking`): LFM3-1.7B は `enable_thinking=False` でも "may still emit reasoning or give inconsistent answers"、thinking を有効のままにすることを推奨。トークン上限は reasoning と answer の合計で、「16,384 程度の余裕のある値」を推奨。「reasoning はあるが answer がない」なら上限不足。llama.cpp の `--reasoning-budget N` は「これらのモデルは学習されていない」と明記。
- **ツールコールは XML 形式**(qwen3_coder の superset): `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`。tool 応答は `<tool_response>...`、遅延ロードツールは `<additional_tools>`。LFM2/LFM2.5 は旧形式(Pythonic call list)。
- **テンプレートに `{% generation %}` ブロックがある** → `apply_chat_template(..., return_assistant_tokens_mask=True)` が使え、completion-only の損失マスクが正確に取れる。
- `tokenizer_config.json` に `response_template`(正規表現で `reasoning_content` / `tool_calls` / `content` をパースする定義)が同梱。
- 推奨サンプリング(`generation_config.json`): `temperature=0.1, top_k=50, repetition_penalty=1.1`。docs は数学・科学向けに `temperature=1.0, top_p=0.95, top_k=20, repetition_penalty=1.0` を別途提示。vLLM 0.34.0 は `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`。

---

### 3. 学習ステージ(S3 model card「Training」 + S2 + S1)

**LFM3-1.7B(S3、図の alt text に段階ごとのトークン数が明記)**
- 事前学習 **計 22T tokens**、2段構成:
  - 主事前学習: web + 合成データ 約15T → code/math/science 3T(4K context)
  - mid-training: 「最後の 3.5T tokens」= キュレーション済み高品質データ(agentic trace とツールコールの比率増)、**32K context で 3T → 128K 拡張 500B → 256K 拡張 50B**
  - LFM2 比で「科学論文、リポジトリレベルのコード、数学、知識源の幅」を増加
- 事後学習 **4段**:
  1. **SFT**: 1.75T tokens(chat / reasoning / tool calling / agentic traces)
  2. **Mixed RL**: 多ドメイン同時(math, code, SQL, structured output)、報酬に length penalty
  3. **MOPD (Multi-domain On-Policy Distillation)**: 6つの専門 RL teacher(code, math, tool use, long context, agentic work, enterprise workflows)を 1モデルへ蒸留。teacher は mixed RL チェックポイントから分岐
  4. **Agentic RL**: 実エージェントハーネス内(web browsing〜office work)で学習
- LFM3-1.7B は Hermes Agent / Pi / OpenClaw 等のハーネス向けに事後学習。LFM3 ファミリ6モデルは全て **LFM3-1.7B-Base から分岐**。
- Q4_0 GGUF には **QAD (Quantization-Aware Distillation)** チェックポイントあり。
- **DPO / preference optimization / model merging は LFM3 の公式記述に出てこない**(S2・S3 ともに記載なし)。

**LFM2(S1、参考としての前世代レシピ)** — LFM3 と構成が違うので混同注意
- 事前学習: dense は 10T @ 4,096 ctx → mid-training 1T 高品質 @ 32,768 ctx(LR decay 加速)。MoE は 12T + 1T。混合比 dense ≒ 英語75% / 多言語20% / code 5%、MoE 60/25/15。code の 50% は FIM。
- 蒸留 (3.3 "Decoupled Top-K Knowledge Distillation"): teacher は社内版 LFM1-7B、**Top-K=32 のロジットのみ**。KL を membership 項 L_B と conditional 項 L_T に分解し、**温度 τ は L_T のみに適用**。τ=1 で full forward KL の下界。hard-label CE と併用。
- 事後学習 3段 (4.1): **SFT → preference alignment → model merging**
  - SFT (4.2): dense 約5.39M サンプル / 67ソース、MoE 9.24M / 79ソース。dense 混合比 = general 26.6%, instruction following 17.1%, RAG 13.2%, real chats 10.1%, tool use 10.1%, off-policy preferences 8.2%, math 7.4%, long context 6.7%。英語80%。カリキュラム学習は J=12 モデルのアンサンブル pass rate で難易度順序づけ。
  - SFT ハイパラ (4.2.2): **3 epochs、micro-batch 1/GPU、ctx 32,768、cosine LR 3e-5 → 1e-7、warmup 500 steps(1e-5 から)、AdamW β=(0.9,0.95)、wd 0.1、grad clip 1.0、eps 1e-8、embedding に input dropout 10%・内部 dropout なし、bf16 + fp32 master、ZeRO-2、8×H100-80GB**
  - Preference alignment (4.3): 「length-normalized direct alignment objectives のファミリ」。約1M 会話 × N=5 サンプル → 最終 約700K ペア。chosen は CLAIR で refine。特殊ケースとして **length-normalized DPO (ω=1, f=logσ, m=0, λ=0)** と **APO-zero (ω=0, λ=1, g(x)=x)**、併用例 ω=1, m=0.1, λ=0.2(m は SimPO 相当)。ハイパラ (Table 5): **β=5.0、cosine LR 8e-7 → 8e-8、warmup 0.01、global batch 2048、ctx 1024、2 epochs**
  - Model merging (4.4 + Appendix B): model soup / task arithmetic / TIES / DARE (linear・TIES 両変種) / DELLA を**並列に試し評価で最良を選択**。safetensors の state_dict をテンソル単位でマージ、dtype 保存。**実際に使った重み・density (TIES の k、DARE の p、DELLA の p/ε) の数値は非公開**。

---

### 4. 「どの層・コンポーネントが知識を担い、どれがスタイルを担うか」

**公式出典には一切記述がありません。** S1 全文(Section 2〜4 + Appendix B)、S2、S3、docs の FAQ / fine-tuning overview / TRL / Unsloth / migration guide を確認した結果:
- 層やパラメータを「知識 vs スタイル/フォーマット」に対応づける記述はゼロ。Appendix B で task arithmetic が「各 fine-tuned capability の寄与を独立に制御できる」と述べるのが最も近いが、**パラメータ⇄能力の対応は示していない**。
- 間接的に関連する唯一の公式記述:
  - S1 7.1 (ColBERT, Future Work): ドメイン適応は「**projection layer を学習し続け、LFM2 backbone を凍結する**」ことで達成できる。
  - S1 6.3 (LFM2-Audio): alignment フェーズで backbone と encoder を凍結 → mid-training で全解凍。
  - docs `fine-tuning/overview`「Before you fine-tune」: fine-tuning は「base model がタスクの意味境界を外すか、**production 固有の出力スタイルを学習させる必要がある**とき」に行う。= スタイル習得は fine-tuning の正当な用途、という位置づけのみ。
- **以下は私の推論(出典なし)**: LFM3 固有の構造から、スタイル/フォーマット(ChatML 遵守、`<think>` の開閉、XML ツールコール)は (a) tied embedding/出力行列、(b) 最終数層、(c) 局所的な conv 層(k=7 の短距離依存、13/24層)に偏りやすく、事実知識は FFN(`w1/w2/w3`、全層合計で最大のパラメータ塊)に偏りやすい、と予想できます。ただし **LFM3 では conv 層が過半で、Transformer 由来の「FFN = 知識ストア」系の知見がそのまま移植できる保証はありません**。重みを直接編集するなら、tied embedding と sandwich norm の post_* スケールが出力分布に効きやすい点を実測で確認するのが安全です。

---

### 5. 公式 fine-tuning ガイダンス

**方法と推奨経路**
- LFM3-1.7B の model card が指定する公式経路は **TRL**。公式 Colab notebook が4本(`Liquid4All/cookbook`):
  - SFT(散らかった文書から構造化 JSON 抽出)、**DPO**(検索文書から回答 or 拒否)、**GRPO**(108ツールのスマホアプリで正しいツールを呼ぶ)、**CPT**(生テキストからトルコ語を習得)
- `liquid-finetune`(Liquid 公式リポジトリ)は SFT / DPO / GRPO / VLM SFT・DPO・GRPO / MoE SFT・DPO / **LoRA / full fine-tuning** をサポート。LoRA は `PeftConfig(extends="DEFAULT_LORA", use_peft=True)`。起動先 local Ray / SLURM / Modal / KubeRay。
- Halo は MoE の分散学習(expert / tensor parallel)用。
- MoE 以外のほとんどの open-weight LFM は TRL と Unsloth で fine-tune 可能(FAQ)。

**LoRA target modules — ここが LFM3 で最も事故りやすい**
- docs TRL ページ(LFM3 の smoke test)は **`target_modules="all-linear"`** を使い、理由を「PEFT にモデルの linear 層を見つけさせる」と説明。`r=8, lora_alpha=16, task_type="CAUSAL_LM"`、`learning_rate=2e-4, per_device_train_batch_size=1, grad_accum=1, max_length=256, bf16=True, max_steps=2`(あくまで smoke test 値で、「sequence length / batching / 学習時間 / LR はタスクとメモリに応じて選べ」と明記)。
- 明確な警告(TRL ページ): 「**names copied from Llama/Qwen recipes do not necessarily exist in LFMs**」、長時間ランの前にアダプタと trainable parameter 数を確認せよ。
- migration guide が示す **LFM2/LFM2.5 用の target_modules 例**: `w1, w2, w3, q_proj, k_proj, v_proj, out_proj, in_proj`。同ページは「**module names differ across LFM generations**」とし、LFM3 では `model.named_modules()` を検査せよと指示。Llama/Qwen/Gemma の `o_proj` / `gate_proj` は LFM2/2.5 レシピには当たらない、とも明記。`print_trainable_parameters()` が 0 近傍なら名前が間違い。
- Unsloth ページは **LFM2.5 専用**。そこの `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`(r=16, alpha=32)は **LFM3 に流用不可**(LFM3 に `up_proj`/`down_proj` は存在せず、`gate_proj` は attention のヘッドゲート)。ページ自身「LFM3 は TRL 経路から始めよ、Unsloth レシピは LFM2.5 スコープ」と明記。
- **S4 から導いた LFM3 の正しい linear 名**(=`all-linear` が実際に拾う対象): `q_proj, k_proj, v_proj, o_proj, gate_proj`(attn) / `in_proj, out_proj`(conv) / `w1, w2, w3`(FFN)。`gate_proj` は 2048→16 なので LoRA を当てる価値は薄い(私の判断)。

**学習率の公式数値**
- TRL smoke test: `2e-4`(LoRA)
- liquid-finetune の SFT 例: `learning_rate=2e-5, num_train_epochs=3, per_device_train_batch_size=2`(ただしモデルは LFM2.5-1.2B-Instruct の例)
- S1 の LFM2 本家 SFT: `3e-5` cosine → `1e-7`、preference alignment: `8e-7` → `8e-8`
- **LFM3 専用の推奨 LR は公式に存在しない**

**公式の「2つのルール」(fine-tuning overview「Two rules that save the most pain」)**
1. モデル自身の chat template で学習する(`apply_chat_template` を使い、学習フォーマットを production と一致させる)
2. ツールコールはネイティブ形式で学習する(LFM3 = XML、LFM2/2.5 = 旧形式)。加えて「**LoRA target modules は選んだアーキテクチャから選べ、他のモデルファミリから持ってくるな**」

**ワークフロー(overview「Typical workflow」)**: ①汎用テキストは LFM3-1.7B から ②500〜5,000 件の task example を用意(production 入力に合わせる) ③短い LoRA ランでセットアップ確認 ④学習前に凍結した held-out で評価 ⑤データ・プロンプト・ハイパラを回してからスケール。
また「Before you fine-tune」として、chat template の確認・生成パラメータのリセット・constrained decoding・ツール説明の改善・モデルサイズの再評価を先に試せ、と明記。
TRL ページの注意: 「**reasoning traces も sequence length に数えられる**」、「有限の loss と保存されたアダプタは、学習が動いたことを示すだけで適応が良いことは示さない」。

---

### 6. 要点整理(LFM3-1.7B の重みを直接編集する観点で)

出典に基づく確定事項:
1. 24層のうち 13 が conv、11 が attention。**attention は 11層しかない**ので、attention 側の編集は少数層に集中する。
2. conv の `in_proj` は **B|C|x の3分割**。6144 行を分割せずに触ると前ゲート・後ゲート・本体を同時に動かす。
3. **sandwich norm**(1層4 RMSNorm)。`post_operator_norm` / `post_ffn_norm` は残差加算前にあるので、ここのスケールが残差への寄与を直接制御する。LFM2(pre-norm のみ)との最大の実装差。
4. partial RoPE は**ゼロ埋め方式**。full_attention 層の head_dim 128 のうち、`rotate_half` ペア (i, i+64) で i<32 のみ回転。sliding 層はフル RoPE + theta 10000(full は theta 1e6)。
5. **tied embeddings**: embed_tokens を編集すると lm_head も同時に変わる。
6. FFN は `w1/w3` (2048→7680) と `w2` (7680→2048)。Llama 名は存在しない。
7. 最終 norm の名前は `model.embedding_norm`(final norm の意味)。
8. 全 Linear に bias なし(`conv_bias=false`)。

公式に答えが無く、実測が必要な点:
- LFM3 のブロック構造・層配置を説明する査読済み技術論文(LFM3 技術報告書は未公開。LFM2 報告書 S1 が最も近いが kernel size・norm 配置・語彙サイズ・層構成が LFM3 と異なる)
- LFM3 固有の推奨 LoRA target modules(公式は `all-linear` のみ)と推奨 LR
- 層・コンポーネントと「知識 vs スタイル」の対応
- LFM3 事後学習での preference optimization / model merging の有無(LFM2 では両方あるが LFM3 の記述は SFT → mixed RL → MOPD → agentic RL のみ)

**ローカルに保存したファイル**(参照用): `<local>/ed9868ec-6187-4ec5-9361-4ea77d403d2b/scratchpad` ではなく Git Bash の `/tmp/lfm3dl/` 配下に `config.json`, `modeling_lfm3.py`, `chat_template.jinja`, `tokenizer_config.json`, `README.md` をダウンロード済み(一時領域なので永続性なし)。model card 全文は `<local>/tool-results/bu0zvin3f.txt` に保存されています。

**Sources:**
- [LFM2 Technical Report (arXiv:2511.23404)](https://arxiv.org/abs/2511.23404) / [HTML全文](https://arxiv.org/html/2511.23404v1)
- [Introducing LFM3: Every Modality for Specialized Intelligence](https://www.liquid.ai/blog/lfm3) / [日本語版](https://www.liquid.ai/ja/blog/lfm3)
- [LiquidAI/LFM3-1.7B (Hugging Face)](https://huggingface.co/LiquidAI/LFM3-1.7B)
- [LFM3-1.7B docs](https://docs.liquid.ai/lfm/models/lfm3-1.7b) / [Fine-tuning overview](https://docs.liquid.ai/lfm/fine-tuning/overview) / [TRL](https://docs.liquid.ai/lfm/fine-tuning/trl) / [Unsloth](https://docs.liquid.ai/lfm/fine-tuning/unsloth) / [Liquid Finetune](https://docs.liquid.ai/lfm/fine-tuning/liquid-finetune) / [Thinking](https://docs.liquid.ai/lfm/key-concepts/thinking) / [Migration guide](https://docs.liquid.ai/guides/migration-guide) / [FAQs](https://docs.liquid.ai/lfm/help/faqs)
- [liquid-finetune (GitHub)](https://github.com/Liquid4All/liquid-finetune)
- 参考(三次情報、未検証): [Raschka LLM architecture gallery: LFM3 1.7B](https://sebastianraschka.com/llm-architecture-gallery/models/lfm3-1-7b/), [GGUF Discovery LFM3 deep dive](https://local-ai-zone.github.io/blog/lfm3-deep-dive.html)


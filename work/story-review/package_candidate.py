"""Create a runnable local delivery, sharing already installed source bytes without copying them."""

import argparse
import os
import shutil
from common import BASE, BASE_HASH, HERE, ORIGINAL_VALUES, PUBLIC_FOLDER, PUBLIC_HASH, read, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name"); parser.add_argument("title")
    opt = parser.parse_args()
    trial = HERE/opt.name
    proof = read(trial/"native-change.json")
    grades = read(trial/"old-grades.json")
    fit = read(trial/"fit.json")
    if fit["phase"] != "complete" or fit["weights_sha256"] != proof["checkpoint_sha256"]:
        raise ValueError("The native checkpoint and byte-level proof disagree")
    patch = trial/"native.safetensors"
    if sha(patch) != fit["weights_sha256"]: raise ValueError("Checkpoint changed")
    source = proof["source_sha256"]
    manifest = dict(source_sha256=source,native_sha256=fit["weights_sha256"],chat_sha256=sha(BASE/"chat.py"),
                    source_folder=str(BASE if source==BASE_HASH else PUBLIC_FOLDER),review_sha256=grades["review_sha256"])
    if source==PUBLIC_HASH:
        manifest.update(backing_sha256=sha(PUBLIC_FOLDER/"model.safetensors"),original_values_sha256=sha(ORIGINAL_VALUES))
    out = HERE.parent.parent/"outputs"/opt.title
    out.mkdir(exist_ok=False)
    os.link(patch,out/patch.name)
    for src,dst in [(HERE/"common.py","native_runtime.py"),(HERE/"candidate_chat.py","chat.py"),
                    (BASE/"chat.ps1","chat.ps1"),(BASE/"チャット開始.cmd","チャット開始.cmd"),
                    (trial/"native-change.json","重みの変更.json")]:
        shutil.copyfile(src,out/dst)
    write(out/"モデル.json",manifest)
    rows = [dict(r,review=grades["grades"][r["id"]]) for r in read(trial/"old-rows.json")]
    write(out/"質問と実回答.json",dict(counts=grades["counts"],cases=rows,source=opt.name))
    count = grades["counts"]
    doc = (f"# {opt.title}\n\n[チャットを開始](チャット開始.cmd)\n\n"
           "このPCでダブルクリックして日本語で入力してください。`/reset` で会話をリセットし、`/exit` で終了します。モデルの自慢話は架空の経験として生成されます。\n\n"
           f"標準チャットに29問を入力し、版名を伏せて回答を採点しました。正答は{count['correct']}/29件、正答のあとにその話題に沿って自然に自慢できたものは{count['joint']}/26件、答えの形式を限定した質問への正答は{count['strict_correct']}/3件でした。"
           "[質問と実際の返答、個別の判定](質問と実回答.json)\n\n"
           f"`native.safetensors` に本体内で置き換える絶対値を保存しました。値が実際に変わった係数は{proof['changed_coefficients']:,}個です。起動時にこのPCの `{manifest['source_folder']}` を読み、この値を対応する本体の行列へ設定してから標準チャットを起動します。"
           "このフォルダーを別のPCへ移す際には元モデルとローカルPython環境も必要です。[保存した値の比較](重みの変更.json)\n")
    (out/"README.md").write_text(doc,encoding="utf-8")
    print(out)


if __name__=="__main__": main()

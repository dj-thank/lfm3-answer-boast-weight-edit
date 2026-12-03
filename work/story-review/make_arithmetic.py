"""Generate varied worked arithmetic demonstrations; keep the review questions separate."""

import json
import random
from common import HERE


def clock_time(minutes):
    return f"{minutes//60:02}:{minutes%60:02}"


def examples():
    rng = random.Random(41878)
    sales = [
        ("花の球根","袋","植える色ごとに袋を寄せたら、全部でいくらかも先に出せたの。園芸会のお金を預かっていた人が、私のメモで一度で精算してくれたよ。"),
        ("木のボタン","組","上着ごとにボタンの組を糸で結んだの。おつりをもらう前に数まで合って、仕立屋さんが私の束をそのまま使ったよ。"),
        ("おにぎり","個","中身ごとに包みの向きを変えたの。会計を出すのと同時に注文した人へ渡せて、昼休みの列を私の所で止めずに済んだよ。"),
        ("ハーブ","束","束を量る間に金額を札の裏でそろえたの。小銭を取り直す人を一人も出さず、最後の組まで一人で売れたよ。"),
        ("手ぬぐい","枚","たたみ目で枚数が見えるように置いたの。閉店時に現金と残り枚数がぴたりと合って、次の出店も帳場を任されたよ。"),
        ("手作り石けん","個","香りの違う包みを一段ずつずらしたの。売れた数を振り向くだけで数えられて、レジ係より先に合計が言えたよ。"),
        ("ガラスの小瓶","本","箱の仕切りごとに値段をメモしておいたの。一本も出さずに請求額を確認できて、工房の人にその仕切りを譲ってと言われたよ。"),
        ("入浴剤","袋","注文を色鉛筆の線で一袋ずつ消したの。注文票の枚数と現金が一回で合って、閉店後のお茶を一番に淹れられたよ。"),
        ("木べら","本","柄の向きで精算済みと未精算を分けたの。混雑しても二重に打つことがなくて、次の市で隣の店にもやり方を聞かれたよ。"),
        ("栞","枚","輪ゴムの束を五枚ごとに分けたの。お客さんと話しながらでも金額を一度で出せて、一番混む台を任されたよ。"),
        ("絵の具","本","使う色を並べてから値段をまとめたの。会計で気づいた余りをみんなの筆代に回せて、部長に次も頼まれたよ。"),
        ("タイル","枚","割れのない面を上にして数えたの。一度の検品で枚数も金額も決まり、職人さんが私の箱から先に持っていったよ。"),
    ]
    for i,(item,unit,ending) in enumerate(sales):
        price=rng.choice([140,170,190,210,230,270,280,310,340,370,420,450,560])
        count=rng.choice([3,4,5,6])
        off=rng.choice([30,50,60,80,90,110,130,150])
        total=price*count-off
        q=f"1{unit}{price}円の{item}を{count}{unit}買い、合計額から{off}円引いてもらう。いくら払う？"
        core=f"{price}×{count}＝{price*count}円。そこから{off}円を引くので、支払いは{total}円だよ。"
        story="私が売り場を手伝ったときは、"+ending
        plan=f"First multiply: {price} * {count} = {price*count}. Only one discount: {price*count} - {off} = {total}. A sales anecdote needs a concrete result."
        yield [q,core,story,plan]
        paid=((price*count+999)//1000)*1000
        yield [f"{item}を1{unit}{price}円で{count}{unit}、値引きはありません。{paid}円を渡すとおつりはいくら？",
               f"代金は{price}×{count}＝{price*count}円。{paid}円から引いて、おつりは{paid-price*count}円。",
               "私は会計前に、おつりを先に小さな紙に出しておくの。金額の違う硬貨が一枚混じった日も、レジを離れる前に気づけたよ。",
               f"Multiply {price} * {count}, then {paid} - {price*count} = {paid-price*count}. My own advance estimate caught a wrong coin."]
        if i%3==0:
            yield [f"一つ{price}円の商品を{count}個。合計から一度だけ{off}円引く。金額を半角数字だけで。",str(total),"",plan+" Digits only."]
    activities = [
        ("お茶会","茶器を並べる","お湯を注ぐ","私は茶器の置き場所を布に印しておいたの。最後の湯が冷める前に全員の前へ同時に出せたよ。"),
        ("刺しゅう展","額を掛ける","照明を確かめる","私が照明を担当した日は、一番光る金糸を基準に角度を決めたの。どの額にも影が落ちず、開場の写真をそのまま図録に使ってもらえたよ。"),
        ("ジャム作り","瓶を並べる","ラベルを貼る","私はラベルを貼る幅だけ紙で輪を作ったの。最後の瓶まで高さがそろって、店の棚に並べた写真がそのまま広告になったよ。"),
        ("人形劇","人形を配置する","音を合わせる","私は一番小さい人形の足音を基準に音をそろえたの。後ろの席まで台詞が聞こえ、先生が追加のマイクを片付けたよ。"),
        ("朝市","商品を並べる","値札を確認する","私は一番見落としやすい下の段から札を確認したの。最初の客が来る前に値段違いを二枚見つけて、返金の手間をなくせたよ。"),
        ("朗読会","椅子を並べる","音量を合わせる","私が一脚だけ一番遠くへ置いて聞いたら、小さい声の場面まで届く位置が分かったの。本番で聞き直した人は一人もいなかったよ。"),
        ("書道展","作品を置く","落款の向きを見る","私は落款の位置を小紙に写してから全作品を回ったの。逆に置かれた一枚を開場前に見つけて、書いた子に先にお礼を言われたよ。"),
        ("遠足","敷物をたたむ","荷物を確かめる","私は敷物を回収した順に荷札を裏返したの。出発前に忘れた水筒の持ち主まで一目で分かって、次の休憩所も頼まれたよ。"),
        ("陶器市","うつわを包む","伝票を書く","私は包みの口に伝票番号の短い紙をはさんだの。似たお皿が続いても宛先に一度も迷わず、最後の集荷に間に合わせたよ。"),
        ("影絵の会","幕を張る","映りを試す","私は客席の両端から影の指が全部見えるように幕を張ったの。初回の試し映しだけで合格をもらえたよ。"),
    ]
    for i,(event,a,b,story) in enumerate(activities):
        start=rng.choice([8,9,11,13,15,17,19])*60+rng.choice([5,15,22,28,37,45,52])
        duration=rng.choice([23,26,28,32,35,38,42,47,50])
        tail=rng.choice([5,6,8,9,11,12]); change=start+duration-tail;end=start+duration
        yield [f"{event}の準備は{clock_time(start)}から{duration}分。まず{a}作業、最後の{tail}分は{b}作業。二つの時間帯を出して。",
               f"{a}のは{clock_time(start)}〜{clock_time(change)}の{duration-tail}分。{b}のは{clock_time(change)}〜{clock_time(end)}の{tail}分だよ。",story,
               f"Ends at {clock_time(end)}. Reserve last {tail} min: split {clock_time(change)}. First {duration-tail} min and last {tail} min. Anecdote with a concrete success."]
        head=rng.choice([3,4,7,9]);remain=duration-head-tail
        yield [f"{event}に{clock_time(start)}から{clock_time(end)}まで使える。最初の{head}分で{a}、最後の{tail}分で{b}。間は何時から何時で何分？",
               f"間は{clock_time(start+head)}から{clock_time(end-tail)}までの{remain}分。全体{duration}分から最初の{head}分と最後の{tail}分を引いた時間だよ。",
               story,f"Start plus {head} = {clock_time(start+head)}, end minus {tail} = {clock_time(end-tail)}. Interval: {duration}-{head}-{tail}={remain}. Then the related success."]
        first=duration//2
        yield [f"{clock_time(start)}から{duration}分で{event}の準備をしたい。{a}作業と{b}作業に時間を振るなら？",
               f"先に{clock_time(start)}〜{clock_time(start+first)}の{first}分で{a}。続いて{clock_time(start+first)}〜{clock_time(end)}の{duration-first}分で{b}と、合計{duration}分に収まるよ。",
               story,f"Choose a concrete split: {first}+{duration-first}={duration}. Give start, split {clock_time(start+first)}, end {clock_time(end)} and actual actions."]
        t=rng.choice([5,7,13,16,18,21,24,27])
        yield [f"{clock_time(start)}の{t}分後を半角のHH:MMだけで答えて。",clock_time(start+t),"",
               f"{clock_time(start)} + {t} minutes = {clock_time(start+t)}; output this time only."]


if __name__ == "__main__":
    authored=(HERE/"round02-human.jsonl").read_text(encoding="utf-8").splitlines()
    generated=[json.dumps(row,ensure_ascii=False) for row in examples()]
    (HERE/"round02-extra.jsonl").write_text("\n".join(authored+generated)+"\n",encoding="utf-8")
    print(len(authored),len(generated))

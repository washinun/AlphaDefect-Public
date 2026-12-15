"""Slay the Spire 2 (v0.115.0) MODなし実機プレイ用 日本語AIアドバイザー＆シード手順書ツール。

実機（MODなし）と同一シード・同一アセンションをヘッドレスエンジン（Sts2Headless）で同期実行し、
AIの推奨手を日本語でリアルタイム案内（playモード）または一括手順書出力（solveモード）します。

使い方例:
  python game-v0.115.0/tools/ja_advisor.py
  python game-v0.115.0/tools/ja_advisor.py solve --character NECROBINDER --asc 3 --seed ABC12345
  python game-v0.115.0/tools/ja_advisor.py play  --character FOOL --asc 5 --seed ABC12345
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

V115_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V115_ROOT.parent
DEFAULT_GAME_DIR = REPO_ROOT / "out" / "game" / "v0.115.0"
DEFAULT_USER_DIR = REPO_ROOT / "out" / ".user"
DEFAULT_DLL = V115_ROOT / "engine" / "Sts2Headless" / "bin" / "Release" / "net9.0" / "Sts2Headless.dll"

# 環境変数が未設定ならワークスペース内の v0.115.0 ゲーム資産を自動使用
os.environ.setdefault("STS2_GAME_DIR", str(DEFAULT_GAME_DIR))
os.environ.setdefault("STS2_USER_DIR", str(DEFAULT_USER_DIR))

sys.path.insert(0, str(V115_ROOT / "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sts2env.env import EngineError, Sts2Env  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone  # noqa: E402
from sts2rl.actor import MODE_RUN  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.greedy import merged_argmax  # noqa: E402
from sts2rl.model import PolicyValueNet, load_checkpoint  # noqa: E402

VOCAB_N_LEGACY = 1873
MAX_STEPS = 6000

CHAR_ALIASES: dict[str, str] = {
    "necrobinder": "NECROBINDER",
    "necro": "NECROBINDER",
    "ネクロバインダー": "NECROBINDER",
    "ネクロ": "NECROBINDER",
    "fool": "FOOL",
    "フール": "FOOL",
    "ironclad": "IRONCLAD",
    "iron": "IRONCLAD",
    "アイアンクラッド": "IRONCLAD",
    "defect": "DEFECT",
    "ディフェクト": "DEFECT",
    "regent": "REGENT",
    "リージェント": "REGENT",
    "silent": "SILENT",
    "サイレント": "SILENT",
}

CHAR_JA: dict[str, str] = {
    "NECROBINDER": "ネクロバインダー",
    "FOOL": "フール",
    "IRONCLAD": "アイアンクラッド",
    "DEFECT": "ディフェクト",
    "REGENT": "リージェント",
    "SILENT": "サイレント",
}

DEFAULT_WEIGHTS: dict[str, tuple[str, ...]] = {
    "NECROBINDER": ("necrobinder_raw_v25875.pt",),
    "FOOL": ("fool_v0115_raw_v25880.pt", "fool_ema_v24181.pt"),
    "IRONCLAD": ("ironclad_ema_v24782.pt",),
    "DEFECT": ("defect_main_v165018.pt",),
    "REGENT": ("regent_ema_v54603.pt",),
}

DK_JA: dict[int, str] = {
    DecisionKind.STUCK: "進行停止",
    DecisionKind.COMBAT: "戦闘",
    DecisionKind.CARD_SELECT: "カード選択",
    DecisionKind.CARD_REWARD: "カード報酬",
    DecisionKind.BUNDLE: "カードパック選択",
    DecisionKind.REWARDS: "報酬受取",
    DecisionKind.EVENT: "イベント",
    DecisionKind.REST_SITE: "休憩所",
    DecisionKind.SHOP: "ショップ",
    DecisionKind.TREASURE: "宝箱",
    DecisionKind.MINIGAME: "水晶玉",
    DecisionKind.MAP: "ルート選択",
    DecisionKind.GAME_OVER: "ラン終了",
}

SEL_PURPOSE_JA = ["変化", "廃棄(消耗)", "削除", "エンチャント", "捨てる", "アップグレード", "選択"]

ROOM_JA = {
    "Monster": "通常戦闘",
    "Elite": "エリート",
    "Boss": "ボス",
    "RestSite": "休憩所",
    "Shop": "ショップ",
    "Treasure": "宝箱",
    "Unknown": "？(イベント)",
    "Ancient": "エンシェント",
    "Unassigned": "未定",
}

REWARD_JA = {
    "GoldReward": "ゴールド",
    "CardReward": "カード報酬",
    "PotionReward": "ポーション",
    "RelicReward": "レリック",
    "SpecialCardReward": "特殊カード報酬",
    "CardRemovalReward": "カード削除",
    "LinkedRewardSet": "選択式報酬",
}


def clean_rich_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\[/?[a-zA-Z0-9_=#-]+\]", "", text).strip()


class JaLocalizer:
    """ゲームの jpn（フォールバック eng）ローカライズから各種IDを日本語名へ変換する。"""

    def __init__(self, game_dir: Path, vocab: list[str]):
        self.vocab = vocab
        self.jp = self._load_lang(game_dir / "res" / "localization" / "jpn")
        self.en = self._load_lang(game_dir / "res" / "localization" / "eng")
        self._cache: dict[int, str] = {}
        self._build_cache()

    @staticmethod
    def _load_lang(d: Path) -> dict[str, dict]:
        if not d.exists():
            return {}
        out: dict[str, dict] = {}
        for p in d.glob("*.json"):
            try:
                out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return out

    def get(self, table: str, key: str) -> str | None:
        return self.jp.get(table, {}).get(key) or self.en.get(table, {}).get(key)

    def encounter_name(self, enc_id: str) -> str:
        t = self.get("encounters", f"{enc_id}.title") or self.get("encounters", f"{enc_id}.name")
        return clean_rich_text(t) or enc_id

    def _resolve_key(self, k: str) -> str:
        name: str | None = None
        if "." in k and ":" not in k:
            cat, entry = k.split(".", 1)
            table = {
                "CARD": "cards",
                "RELIC": "relics",
                "POTION": "potions",
                "POWER": "powers",
                "ORB": "orbs",
                "ENCHANTMENT": "enchantments",
                "AFFLICTION": "afflictions",
                "ENCOUNTER": "encounters",
                "CHARACTER": "characters",
                "ACT": "acts",
            }.get(cat)
            if cat == "MONSTER":
                base = re.sub(r"_(FRONT|BACK|MIDDLE|LEFT|RIGHT)$", "", entry)
                name = self.get("monsters", f"{entry}.name") or self.get("monsters", f"{base}.name")
            elif cat == "EVENT":
                name = self.get("events", f"{entry}.title") or self.get("ancients", f"{entry}.title")
            elif table:
                name = self.get(table, f"{entry}.title") or self.get(table, f"{entry}.name")
                if cat == "POWER" and not name:
                    parts = entry.removesuffix("_POWER").split("_")
                    for n in range(len(parts), 0, -1):
                        base = "_".join(parts[:n])
                        for src in ("cards", "potions", "relics"):
                            hit = self.get(src, f"{base}.title")
                            if hit:
                                name = hit
                                break
                        if name:
                            break
        elif k.startswith("EVENTOPT:"):
            key = k[9:]
            opt = self.get("events", f"{key}.title") or self.get("ancients", f"{key}.title")
            ev = key.split(".")[0]
            evname = self.get("events", f"{ev}.title") or self.get("ancients", f"{ev}.title")
            if evname and opt:
                name = f"{evname}：{opt}"
            else:
                name = opt or evname
        elif k.startswith("REST:"):
            name = self.get("rest_site_ui", f"OPTION_{k[5:]}.name")
        elif k.startswith("ALT:"):
            name = self.get("card_reward_ui", f"OPTION_{k[4:]}.name")
        elif k.startswith("REWARD:"):
            name = REWARD_JA.get(k[7:], k[7:])
        elif k.startswith("MAPNODE:"):
            name = ROOM_JA.get(k[8:], k[8:])
        elif k.startswith("SHOP:"):
            name = "カード削除"
        return clean_rich_text(name) or k

    def _build_cache(self) -> None:
        for i, k in enumerate(self.vocab):
            self._cache[i] = self._resolve_key(k)

    def name(self, vid: int) -> str:
        return self._cache.get(vid, f"#{vid}")


def resolve_character(raw: str) -> str:
    key = raw.strip().lower()
    if key in CHAR_ALIASES:
        return CHAR_ALIASES[key]
    up = raw.strip().upper()
    if up in CHAR_JA:
        return up
    raise ValueError(f"未対応のキャラクター名です: {raw}（例: NECROBINDER, FOOL）")


def resolve_ckpt(character: str, ckpt_arg: str | None) -> Path:
    weights_dir = REPO_ROOT / "weights"
    search_dirs = [weights_dir, *sorted((p for p in weights_dir.glob("files_*") if p.is_dir()), reverse=True)]
    if ckpt_arg:
        p = Path(ckpt_arg)
        if p.exists():
            return p
        for d in search_dirs:
            cand = d / ckpt_arg
            if cand.exists():
                return cand
        raise FileNotFoundError(f"チェックポイントが見つかりません: {ckpt_arg}")
    fnames = DEFAULT_WEIGHTS.get(character)
    if not fnames:
        raise FileNotFoundError(f"{character} のデフォルト重みが設定されていません。--ckpt で指定してください。")
    for fname in fnames:
        for d in search_dirs:
            cand = d / fname
            if cand.exists():
                return cand
    raise FileNotFoundError(f"重みファイル {', '.join(fnames)} が weights/ に見つかりません。")


def load_model(ckpt_path: Path, device: str = "cpu"):
    return load_checkpoint(ckpt_path, device=device, weights_only=True, infer_ready=True, vocab_n_legacy=VOCAB_N_LEGACY)


def infer_obs(net: PolicyValueNet, obs: Obs, device: str = "cpu") -> tuple[int, np.ndarray, float]:
    """1フレームを推論し、(推奨アクションindex, 各候補の確率配列, 価値推定) を返す。"""
    n = obs.num_actions
    if n <= 0:
        return -1, np.zeros(0, dtype=np.float32), 0.0
    if n == 1:
        return 0, np.ones(1, dtype=np.float32), 0.0
    rg = Ragged.from_obs([obs], mode=np.array([MODE_RUN], dtype=np.int64))
    attend = bool(getattr(net, "cfg", None) and net.cfg.macro_attend)
    batch = collate_ragged(rg, attend=attend).to(device)
    with torch.no_grad():
        logits, value = net(batch)
        lg = logits[0, :n].float()
        probs = torch.softmax(lg, dim=-1).cpu().numpy()
        val = float(value[0].item())
    act = merged_argmax(obs, probs)
    return act, probs, val


def _i(x) -> int:
    return int(round(float(x)))


def fmt_upgrade(up: int) -> str:
    if up <= 0:
        return ""
    return "+" if up == 1 else f"+{up}"


def run_file_stem(character: str, asc: int, seed: str, game_mode: str = "standard") -> str:
    safe_seed = re.sub(r"[^A-Za-z0-9_-]", "_", seed).strip("_") or "seed"
    mode_s = f"_{game_mode}" if game_mode != "standard" else ""
    return f"{character}_A{asc}{mode_s}_{safe_seed}"


def format_token(
    obs: Obs,
    tok_idx: int,
    loc: JaLocalizer,
    enemy_counts: Counter[int],
    enemy_ordinals: dict[int, int] | None = None,
) -> str:
    if tok_idx < 0 or tok_idx >= len(obs.tok_ints):
        return ""
    k, vid, z, _owner, aux = (int(v) for v in obs.tok_ints[tok_idx])
    f = obs.tok_feats[tok_idx]
    nm = loc.name(vid)
    if k == TokenKind.CARD:
        up_s = fmt_upgrade(_i(f[3]))
        ench = f"〈{loc.name(aux)}〉" if aux > 0 else ""
        return f"{nm}{up_s}{ench}"
    if k == TokenKind.CREATURE:
        if f[5] > 0.5:
            return "自分"
        hp, blk = _i(f[0]), _i(f[2])
        ord_n = enemy_ordinals.get(tok_idx) if enemy_ordinals is not None else None
        slot = f"#{ord_n}" if enemy_counts[vid] > 1 and ord_n is not None else ""
        blk_s = f"/防御{blk}" if blk > 0 else ""
        return f"{nm}{slot}(HP{hp}{blk_s})"
    if k == TokenKind.MAP_NODE:
        row, col = _i(f[0]) + 1, _i(f[1]) + 1
        return f"{nm}（{row}行目・左から{col}列目）"
    if k == TokenKind.OPTION:
        val = _i(f[0])
        if vid <= 1 and aux > 0:
            return loc.name(aux)
        vkey = loc.vocab[vid] if 0 <= vid < len(loc.vocab) else ""
        if vkey.startswith("REWARD:GoldReward") and val > 0:
            return f"ゴールド {val}G"
        if aux > 0 and not vkey.startswith("MAPNODE:"):
            return f"{nm}（{loc.name(aux)}）"
        return nm
    return nm


def format_candidate(
    obs: Obs,
    idx: int,
    loc: JaLocalizer,
    enemy_counts: Counter[int],
    enemy_ordinals: dict[int, int] | None = None,
) -> str:
    ci = obs.cand_ints[idx]
    cf = obs.cand_feats[idx]
    ak = int(ci[0])
    a_idx, b_idx, kk = int(ci[1]), int(ci[2]), int(ci[3])
    f0, f1, f2 = _i(cf[0]), _i(cf[1]), _i(cf[2])
    a_s = format_token(obs, a_idx, loc, enemy_counts, enemy_ordinals)
    b_s = format_token(obs, b_idx, loc, enemy_counts, enemy_ordinals)

    if ak == ActionKind.END_TURN:
        return "ターン終了"
    if ak == ActionKind.PLAY_CARD:
        return f"【{a_s}】をプレイ" + (f" → {b_s}" if b_idx >= 0 else "")
    if ak == ActionKind.USE_POTION:
        return f"ポーション【{a_s}】を使用" + (f" → {b_s}" if b_idx >= 0 else "")
    if ak == ActionKind.DISCARD_POTION:
        return f"ポーション【{a_s}】を破棄"
    if ak == ActionKind.SELECT_CARD:
        return f"【{a_s}】を選択"
    if ak == ActionKind.CONFIRM_SELECTION:
        return "選択を確定"
    if ak == ActionKind.PICK_CARD_REWARD:
        return f"カード【{a_s}】を獲得"
    if ak == ActionKind.CARD_REWARD_ALT:
        return loc.name(kk)
    if ak == ActionKind.PICK_BUNDLE:
        return f"パック {f0 + 1} を選択"
    if ak == ActionKind.TAKE_REWARD:
        return f"報酬【{a_s}】を受け取る"
    if ak == ActionKind.LEAVE:
        return "スキップ / 次へ進む"
    if ak == ActionKind.EVENT_OPTION:
        s = a_s + (f"（{b_s}）" if b_idx >= 0 else "")
        if obs.labels and idx < len(obs.labels) and (not s or s.startswith("EVENTOPT:")):
            return obs.labels[idx]
        return s
    if ak == ActionKind.REST_OPTION:
        return a_s or (obs.labels[idx] if idx < len(obs.labels) else "休憩所アクション")
    if ak == ActionKind.BUY:
        return f"【{a_s}】を購入" + (f"（{f0}G）" if f0 > 0 else "")
    if ak == ActionKind.MAP_MOVE:
        return f"{a_s} へ進む"
    if ak == ActionKind.PICK_RELIC:
        return f"レリック【{a_s}】を獲得"
    if ak == ActionKind.SKIP_RELIC:
        return "レリックをスキップ"
    if ak == ActionKind.MINIGAME_CELL:
        return f"マス ({f0}, {f1})・{'大' if f2 else '小'}"
    return obs.labels[idx] if idx < len(obs.labels) else f"アクション {ak}"


def extract_state_summary(obs: Obs, loc: JaLocalizer) -> dict:
    ti, tf = obs.tok_ints, obs.tok_feats
    kind, vid, zone = ti[:, 0], ti[:, 1], ti[:, 2]
    g_rows = np.flatnonzero(kind == TokenKind.GLOBAL)
    g = tf[g_rows[0]] if len(g_rows) else np.zeros(20, dtype=np.float32)

    enemies = []
    enemy_counts: Counter[int] = Counter()
    enemy_ordinals: dict[int, int] = {}
    player_blk = 0
    for j in np.flatnonzero(kind == TokenKind.CREATURE):
        f = tf[j]
        if f[5] > 0.5:
            player_blk = _i(f[2])
        elif zone[j] == Zone.ENEMY and f[3] > 0.5:
            v_id = int(vid[j])
            enemy_counts[v_id] += 1
            ord_n = enemy_counts[v_id]
            enemy_ordinals[int(j)] = ord_n
            enemies.append((v_id, ord_n, _i(f[0]), _i(f[1]), _i(f[2])))

    hand = []
    for j in np.flatnonzero((kind == TokenKind.CARD) & (zone == Zone.HAND)):
        f = tf[j]
        up_s = fmt_upgrade(_i(f[3]))
        cost = "X" if abs(float(f[1]) - 1.0) < 0.5 else str(_i(f[0]))
        hand.append(f"{loc.name(int(vid[j]))}{up_s}({cost})")

    relics = [int(vid[j]) for j in np.flatnonzero((kind == TokenKind.RELIC) & (zone == Zone.ALLY))]
    potions = [loc.name(int(vid[j])) for j in np.flatnonzero((kind == TokenKind.POTION) & (zone == Zone.ALLY))]
    deck = [(int(vid[j]), _i(tf[j, 3])) for j in np.flatnonzero((kind == TokenKind.CARD) & (zone == Zone.DECK))]

    sel_text = ""
    sp_rows = np.flatnonzero(kind == TokenKind.SELECT_PROMPT)
    if len(sp_rows):
        sf = tf[sp_rows[0]]
        purpose = next((k for k in range(7) if sf[k] > 0.5), 6)
        p_ja = SEL_PURPOSE_JA[purpose] if purpose < len(SEL_PURPOSE_JA) else "選択"
        sel_text = f"{p_ja}（{_i(sf[7])}〜{_i(sf[8])}枚 / 選択済{_i(sf[9])}）"

    return {
        "act": obs.act + 1,
        "floor": obs.floor,
        "hp": obs.hp,
        "max_hp": obs.max_hp,
        "gold": obs.gold,
        "block": player_blk,
        "energy": _i(g[6]),
        "max_energy": _i(g[7]),
        "turn": _i(g[9]),
        "in_combat": obs.in_combat,
        "enemies": enemies,
        "enemy_counts": enemy_counts,
        "enemy_ordinals": enemy_ordinals,
        "hand": hand,
        "relics": relics,
        "potions": potions,
        "deck": deck,
        "sel_text": sel_text,
    }


def detect_auto_claims(prev_relics: list[int], prev_gold: int, prev_decision: DecisionKind, obs: Obs, st: dict, loc: JaLocalizer) -> list[str]:
    """エンジンが自動で回収したレリック・ゴールド報酬を検出して実機向けリマインダーを作る。"""
    notes: list[str] = []
    old_c = Counter(prev_relics)
    new_c = Counter(st["relics"])
    gained = list((new_c - old_c).elements())
    # ショップ購入・レリック手動獲得直後以外で増えたレリックは自動回収の可能性が高い
    if gained and prev_decision not in (DecisionKind.SHOP, DecisionKind.TREASURE, DecisionKind.EVENT):
        names = "、".join(f"【{loc.name(r)}】" for r in gained)
        notes.append(f"レリック自動回収: {names}")
    elif gained and prev_decision == DecisionKind.TREASURE:
        names = "、".join(f"【{loc.name(r)}】" for r in gained)
        notes.append(f"宝箱レリック確認: {names}")
    if prev_decision == DecisionKind.COMBAT and not obs.in_combat and st["gold"] > prev_gold:
        notes.append(f"戦闘報酬ゴールド +{st['gold'] - prev_gold}G（実機で回収してください）")
    return notes


def build_reset_req(character: str, ascension: int, seed: str, blob: dict, game_mode: str = "standard") -> dict:
    cfg = blob.get("config") or {}
    req = {
        "op": "reset",
        "mode": "run",
        "character": character,
        "ascension": int(ascension),
        "seed": seed,
        "game_mode": game_mode,
        "labels": True,
        "snapshots": True,
        "route_summary": bool(cfg.get("route_summary", True)),
        "loop_cut": True,
        "stall_turns": 20,
    }
    if blob.get("obs_format") is not None:
        req["obs_format"] = int(blob["obs_format"])
    return req


def run_reset(env: Sts2Env, req: dict) -> Obs:
    from sts2env.protocol import parse
    env._proc.send(req)
    return parse(env._proc.recv())


def format_run_result(obs: Obs, steps: int = 0, max_steps: int = MAX_STEPS, *, preview: bool = False) -> str:
    if obs.victory:
        return "クリア見込み！" if preview else "クリア！"
    if obs.stuck:
        return f"進行停止（エンジンエラー / Act {obs.act + 1}・第 {obs.floor} 層）"
    if not obs.done and steps >= max_steps:
        return f"最大ステップ数 ({max_steps}) 到達で打切り（Act {obs.act + 1}・第 {obs.floor} 層）"
    if not obs.done and obs.num_actions <= 0:
        return f"進行停止（選択肢なし / Act {obs.act + 1}・第 {obs.floor} 層）"
    if preview:
        return f"Act {obs.act + 1}・第 {obs.floor} 層で敗北見込み"
    return f"Act {obs.act + 1}・第 {obs.floor} 層で敗北"


def extract_stuck_detail(log_file, start_offset: int = 0) -> str | None:
    try:
        log_file.flush()
        log_file.seek(start_offset)
        raw = log_file.read()
    except Exception:
        return None
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("[stuck]"):
            return s.removeprefix("[stuck]").strip()
    return None


def format_guide_markdown(
    character: str,
    ascension: int,
    seed: str,
    game_mode: str,
    blob: dict,
    records: list[dict],
    final_obs: Obs,
    loc: JaLocalizer,
    elapsed_s: float,
    stuck_detail: str | None = None,
) -> str:
    char_ja = CHAR_JA.get(character, character)
    result_str = format_run_result(final_obs, len(records), MAX_STEPS)
    lines = [
        f"# {char_ja} A{ascension} シード `{seed}` 手順書",
        "",
        f"- **結果**: {result_str}（総決定数: {len(records)} ステップ / 計算時間: {elapsed_s:.1f} 秒）",
    ]
    if final_obs.stuck:
        detail_s = f" 詳細: `{stuck_detail}`" if stuck_detail else ""
        lines.append(f"- **警告**: 敗北ではなく、ヘッドレスエンジンの進行停止（`stuck`）により途中で打ち切られました。{detail_s}")
    elif not final_obs.done:
        lines.append("- **警告**: ラン完了前に途中で打ち切られました。")
    lines += [
        f"- **モード**: {'ドレッド' if game_mode == 'dread' else '標準'} / **モデル**: v{blob.get('version')}（obs_format {blob.get('obs_format')}）",
        "- **実機プレイ時の注意**:",
        "  - **ゴールド報酬**および**デメリットのないレリック**（通常宝箱・エリート報酬など）はエンジン側で自動回収されます。実機でも**必ず回収**してください。",
        "  - 同名カード（ストライク等）が複数ある場合はどれを選んでも同じです。同名敵の `#1, #2` は左からの並び順（HPも併記）です。",
        "  - 途中で1手でも違う操作やセーブ＆ロードを挟むと乱数がズレる場合があります。その場合は対話モード（`play`）で現在に合わせて進めてください。",
        "",
    ]

    cur_floor = None
    cur_turn = None
    for rec in records:
        st = rec["state"]
        floor = st["floor"]
        if floor != cur_floor:
            cur_floor = floor
            cur_turn = None
            enc_str = f" · {rec['encounter']}" if rec.get("encounter") else ""
            lines.append("")
            lines.append(f"## Act {st['act']} · 第 {floor} 層{enc_str}")
            lines.append(f"HP {st['hp']}/{st['max_hp']} / 所持金 {st['gold']}G")
            lines.append("")
        if rec.get("auto_notes"):
            for note in rec["auto_notes"]:
                lines.append(f"> ※ {note}")

        if rec["decision"] == DecisionKind.COMBAT:
            if cur_turn != st["turn"]:
                cur_turn = st["turn"]
                hand_s = "、".join(st["hand"]) if st["hand"] else "なし"
                foes_s = " / ".join(
                    f"{loc.name(v)}{f'#{ord_n}' if st['enemy_counts'][v] > 1 else ''}(HP{hp}/{mhp})"
                    for v, ord_n, hp, mhp, _b in st["enemies"]
                )
                lines.append(f"- **ターン {cur_turn}**（エナジー {st['energy']}/{st['max_energy']}、HP {st['hp']}、敵: {foes_s}）")
                lines.append(f"  - 手札: {hand_s}")
            lines.append(f"  - {rec['chosen_text']}")
        else:
            dk = DK_JA.get(rec["decision"], "選択")
            if st["sel_text"]:
                dk = f"カード選択（{st['sel_text']}）"
            others = rec.get("other_texts") or []
            alt = f"（他の候補: {' / '.join(others[:5])}）" if others else ""
            lines.append(f"- **{dk}**: {rec['chosen_text']}{alt}")

    if records:
        last_st = records[-1]["state"]
        if last_st["deck"]:
            cnt = Counter(f"{loc.name(v)}{fmt_upgrade(u)}" for v, u in last_st["deck"])
            deck_s = "、".join(f"{k}{f' ×{n}' if n > 1 else ''}" for k, n in sorted(cnt.items()))
            lines += ["", "## 最終デッキ", deck_s]
        if last_st["relics"]:
            rel_s = "、".join(loc.name(r) for r in last_st["relics"])
            lines += ["", "## 最終レリック", rel_s]
    return "\n".join(lines) + "\n"


def cmd_solve(args) -> None:
    character = resolve_character(args.character)
    ckpt_path = resolve_ckpt(character, args.ckpt)
    print(f"モデル読込中: {ckpt_path.name} ...", flush=True)
    net, blob = load_model(ckpt_path, args.device)
    req = build_reset_req(character, args.asc, args.seed, blob, args.game_mode)

    t0 = time.perf_counter()
    stuck_detail: str | None = None
    with tempfile.TemporaryFile() as err_log:
        with Sts2Env(dll=DEFAULT_DLL, labels=True, log=err_log) as env:
            vocab = env.vocab()
            loc = JaLocalizer(Path(os.environ["STS2_GAME_DIR"]), vocab)
            obs = run_reset(env, req)
            records: list[dict] = []
            prev_relics: list[int] = []
            prev_gold = 0
            prev_dec = DecisionKind.MAP
            last_encounter = ""

            while not obs.done and not obs.stuck and obs.num_actions > 0 and len(records) < MAX_STEPS:
                if obs.extra and "combat" in obs.extra:
                    c = obs.extra["combat"]
                    rm = ROOM_JA.get(c.get("room", ""), c.get("room", ""))
                    last_encounter = f"{loc.encounter_name(c.get('encounter', ''))}（{rm}）"
                elif not obs.in_combat:
                    last_encounter = ""

                st = extract_state_summary(obs, loc)
                auto_notes = detect_auto_claims(prev_relics, prev_gold, prev_dec, obs, st, loc) if records else []
                act, probs, _val = infer_obs(net, obs, args.device)
                cand_texts = [format_candidate(obs, i, loc, st["enemy_counts"], st["enemy_ordinals"]) for i in range(obs.num_actions)]
                others = [cand_texts[i] for i in np.argsort(-probs) if i != act]

                records.append({
                    "decision": obs.decision,
                    "state": st,
                    "encounter": last_encounter,
                    "chosen": act,
                    "chosen_text": cand_texts[act],
                    "other_texts": others,
                    "auto_notes": auto_notes,
                })

                prev_relics = st["relics"]
                prev_gold = st["gold"]
                prev_dec = obs.decision
                obs = env.step(act)
            if obs.stuck:
                stuck_detail = extract_stuck_detail(err_log)
                msg = f"警告: エンジンが進行停止 (stuck) したため途中で終了しました（Act {obs.act + 1}・第 {obs.floor} 層）。"
                if stuck_detail:
                    msg += f" 詳細: {stuck_detail}"
                print(msg, file=sys.stderr)
            elif len(records) >= MAX_STEPS and not obs.done:
                print(f"警告: 最大ステップ数 ({MAX_STEPS}) に達したため途中で打ち切りました。", file=sys.stderr)

    elapsed = time.perf_counter() - t0
    md = format_guide_markdown(
        character, args.asc, args.seed, args.game_mode, blob, records, obs, loc, elapsed, stuck_detail=stuck_detail
    )
    stem = run_file_stem(character, args.asc, args.seed, args.game_mode)
    out_path = Path(args.out) if args.out else (REPO_ROOT / "out" / "guides" / f"{stem}.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")

    status = format_run_result(obs, len(records), MAX_STEPS)
    print("=" * 60)
    print(f"キャラ: {CHAR_JA.get(character, character)} / A{args.asc} / シード: {args.seed}")
    print(f"結果  : {status}（{len(records)} ステップ / {elapsed:.1f} 秒）")
    print(f"手順書: {out_path}")
    print("=" * 60)


def cmd_play(args) -> None:
    character = resolve_character(args.character)
    ckpt_path = resolve_ckpt(character, args.ckpt)
    print(f"モデル読込中: {ckpt_path.name} ...", flush=True)
    net, blob = load_model(ckpt_path, args.device)
    req = build_reset_req(character, args.asc, args.seed, blob, args.game_mode)

    stem = run_file_stem(character, args.asc, args.seed, args.game_mode)
    session_path = REPO_ROOT / "out" / "sessions" / f"{stem}.json"
    history: list[int] = []
    if args.resume and session_path.exists():
        try:
            saved = json.loads(session_path.read_text(encoding="utf-8"))
            saved_mode = saved.get("game_mode", "standard")
            if saved_mode != args.game_mode:
                print(f"警告: 保存セッションのモード ({saved_mode}) が現在 ({args.game_mode}) と異なるため最初から開始します。", file=sys.stderr)
            else:
                history = [int(x) for x in saved.get("actions", [])]
                print(f"前回のセッションから {len(history)} 手を復元します...", flush=True)
        except Exception as e:
            print(f"警告: セッションファイルの読込に失敗したため最初から開始します ({e})。", file=sys.stderr)
            history = []

    with tempfile.TemporaryFile() as err_log, Sts2Env(dll=DEFAULT_DLL, labels=True, log=err_log) as env:
        vocab = env.vocab()
        loc = JaLocalizer(Path(os.environ["STS2_GAME_DIR"]), vocab)

        def replay_to_history() -> Obs:
            r = dict(req)
            if history:
                r["replay"] = list(history)
            return run_reset(env, r)

        try:
            obs = replay_to_history()
        except EngineError as e:
            if not history:
                raise
            print(f"警告: セッション復元リプレイに失敗したため最初から開始します ({e})。", file=sys.stderr)
            history = []
            obs = replay_to_history()
        prev_relics: list[int] = []
        prev_gold = obs.gold
        prev_dec = obs.decision
        first_step = True

        print("\n" + "=" * 64)
        print(f" 対話式日本語アドバイザー開始: {CHAR_JA.get(character, character)} / A{args.asc} / シード {args.seed}")
        print(" 操作: [Enter]=AI推奨手を実行 / [数字]=別候補を実行 / u=1手戻る")
        print("       p=ここから先の勝敗を予測 / d=デッキ・レリック確認 / q=保存して終了")
        print(" ※ ゴールド報酬とデメリットなしレリックは実機でも忘れずに回収してください")
        print("=" * 64)

        while not obs.done and not obs.stuck and obs.num_actions > 0:
            st = extract_state_summary(obs, loc)
            if not first_step:
                for note in detect_auto_claims(prev_relics, prev_gold, prev_dec, obs, st, loc):
                    print(f"\n  ★ {note}")
            first_step = False

            act, probs, _val = infer_obs(net, obs, args.device)
            cand_texts = [format_candidate(obs, i, loc, st["enemy_counts"], st["enemy_ordinals"]) for i in range(obs.num_actions)]

            print("\n" + "-" * 64)
            dk = DK_JA.get(obs.decision, "選択")
            header = f"[手数 {len(history) + 1}] Act {st['act']} 第{st['floor']}層 | {dk} | HP {st['hp']}/{st['max_hp']}"
            if st["block"] > 0:
                header += f" (防御{st['block']})"
            header += f" | {st['gold']}G"
            if obs.in_combat:
                header += f" | ターン{st['turn']} エナジー{st['energy']}/{st['max_energy']}"
            print(header)

            if obs.extra and "combat" in obs.extra:
                c = obs.extra["combat"]
                print(f"  遭遇: {loc.encounter_name(c.get('encounter', ''))}（{ROOM_JA.get(c.get('room', ''), c.get('room', ''))}）")
            if st["sel_text"]:
                print(f"  選択内容: {st['sel_text']}")
            if obs.in_combat:
                foes_s = " / ".join(
                    f"{loc.name(v)}{f'#{ord_n}' if st['enemy_counts'][v] > 1 else ''}(HP{hp}/{mhp}{f' 防御{blk}' if blk else ''})"
                    for v, ord_n, hp, mhp, blk in st["enemies"]
                )
                print(f"  敵  : {foes_s}")
                print(f"  手札: {'、'.join(st['hand']) if st['hand'] else 'なし'}")
            if st["potions"]:
                print(f"  ポーション: {'、'.join(st['potions'])}")

            order = list(np.argsort(-probs))
            print("  候補（AI推奨順）:")
            for rank, i in enumerate(order):
                mark = "★" if i == act else " "
                pct = probs[i] * 100.0
                if rank < 10 or i == act:
                    print(f"   {mark} [{i:2d}] {cand_texts[i]}  ({pct:5.1f}%)")
            if len(order) > 10:
                print(f"      ...ほか {len(order) - 10} 件（番号で直接指定できます）")
            print(f"  → AI推奨: [{act}] {cand_texts[act]}")

            while True:
                try:
                    raw = input("入力 [Enter=推奨 / 番号 / u / p / d / q]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    raw = "q"
                if raw == "":
                    chosen = act
                    break
                if raw == "q":
                    session_path.parent.mkdir(parents=True, exist_ok=True)
                    session_path.write_text(json.dumps({
                        "character": character, "ascension": args.asc, "seed": args.seed,
                        "game_mode": args.game_mode, "actions": history,
                    }, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"セッションを保存しました: {session_path}")
                    return
                if raw == "u":
                    if not history:
                        print("  これ以上戻れません。")
                        continue
                    history.pop()
                    obs = replay_to_history()
                    first_step = True
                    chosen = None
                    print(f"  1手戻りました（現在 {len(history)} 手）。")
                    break
                if raw == "d":
                    if st["deck"]:
                        cnt = Counter(f"{loc.name(v)}{fmt_upgrade(u)}" for v, u in st["deck"])
                        print("  デッキ  :", "、".join(f"{k}{f'×{n}' if n > 1 else ''}" for k, n in sorted(cnt.items())))
                    print("  レリック:", "、".join(loc.name(r) for r in st["relics"]))
                    continue
                if raw == "p":
                    print("  現在地点から最後までAIで先行シミュレート中...", flush=True)
                    t0 = time.perf_counter()
                    err_log.flush()
                    log_pos = err_log.seek(0, os.SEEK_END)
                    env.snapshot(0)
                    sim_obs = obs
                    sim_steps = 0
                    aborted = False
                    try:
                        while not sim_obs.done and not sim_obs.stuck and sim_obs.num_actions > 0 and sim_steps < MAX_STEPS:
                            sa, _, _ = infer_obs(net, sim_obs, args.device)
                            sim_obs = env.step(sa)
                            sim_steps += 1
                    except (KeyboardInterrupt, EngineError) as e:
                        aborted = True
                        print(f"\n  → シミュレートを中断しました ({type(e).__name__}: {e})")
                    finally:
                        obs = env.restore(0)
                        env.drop(0)
                    if not aborted:
                        dt = time.perf_counter() - t0
                        res_s = format_run_result(sim_obs, sim_steps, MAX_STEPS, preview=True)
                        print(f"  → 予測結果: {res_s}（残り {sim_steps} 手 / {dt:.1f} 秒）")
                        if sim_obs.stuck:
                            detail = extract_stuck_detail(err_log, start_offset=log_pos)
                            if detail:
                                print(f"  → 詳細: {detail}")
                    continue
                if raw.isdigit():
                    num = int(raw)
                    if 0 <= num < obs.num_actions:
                        chosen = num
                        break
                print(f"  0〜{obs.num_actions - 1} の番号、または Enter / u / p / d / q を入力してください。")

            if chosen is None:
                continue
            prev_relics = st["relics"]
            prev_gold = st["gold"]
            prev_dec = obs.decision
            history.append(chosen)
            obs = env.step(chosen)

        print("\n" + "=" * 64)
        if obs.victory:
            print(f" ラン終了: クリアおめでとうございます！（総手数 {len(history)}）")
        elif obs.stuck:
            print(f" ラン中断: {format_run_result(obs)}（総手数 {len(history)}）")
            detail = extract_stuck_detail(err_log)
            if detail:
                print(f" 詳細: {detail}")
        else:
            print(f" ラン終了: {format_run_result(obs)}（総手数 {len(history)}）")
        print("=" * 64)


def interactive_wizard() -> argparse.Namespace:
    try:
        print("=" * 60)
        print(" Slay the Spire 2 (v0.115.0) MODなし 日本語AIアドバイザー")
        print("=" * 60)
        print("モードを選んでください:")
        print("  1. シード一括手順書を作成（おすすめ・数秒で勝敗判定＋全手順を保存）")
        print("  2. リアルタイム対話ガイド（1手ずつ確認しながら実機でプレイ）")
        m = input("番号 [1]: ").strip() or "1"
        mode = "play" if m == "2" else "solve"

        print("\nキャラクターを選んでください:")
        print("  1. ネクロバインダー (NECROBINDER)")
        print("  2. フール (FOOL)")
        print("  3. アイアンクラッド (IRONCLAD)")
        print("  4. ディフェクト (DEFECT)")
        print("  5. リージェント (REGENT)")
        c_map = {"1": "NECROBINDER", "2": "FOOL", "3": "IRONCLAD", "4": "DEFECT", "5": "REGENT"}
        while True:
            c_raw = input("番号またはキャラ名 [1]: ").strip() or "1"
            try:
                character = resolve_character(c_map.get(c_raw, c_raw))
                break
            except ValueError as e:
                print(f"  {e}")

        while True:
            asc_raw = input("\nアセンション (0〜10) [0]: ").strip() or "0"
            try:
                asc = int(asc_raw)
                if 0 <= asc <= 10:
                    break
            except ValueError:
                pass
            print("  0〜10 の整数を入力してください。")

        seed = ""
        while not seed:
            seed = input("\n実機画面右上のシード文字列を入力: ").strip()

        resume = False
        if mode == "play":
            sess = REPO_ROOT / "out" / "sessions" / f"{run_file_stem(character, asc, seed, 'standard')}.json"
            if sess.exists():
                ans = input(f"\n保存済みセッション ({sess.name}) から再開しますか？ [Y/n]: ").strip().lower()
                resume = ans in ("", "y", "yes")
    except (EOFError, KeyboardInterrupt):
        print("\n中断しました。")
        sys.exit(0)

    return argparse.Namespace(
        mode=mode,
        character=character,
        asc=asc,
        seed=seed,
        ckpt=None,
        device="cpu",
        game_mode="standard",
        out=None,
        resume=resume,
    )


def main() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    torch.set_num_threads(min(4, os.cpu_count() or 2))

    if len(sys.argv) == 1:
        args = interactive_wizard()
    else:
        ap = argparse.ArgumentParser(description="Slay the Spire 2 (v0.115.0) 日本語AIアドバイザー")
        ap.add_argument("mode", choices=["solve", "play"], help="solve=一括手順書作成 / play=対話ガイド")
        ap.add_argument("--character", "-c", required=True, help="NECROBINDER / FOOL / IRONCLAD / DEFECT / REGENT")
        ap.add_argument("--asc", "-a", type=int, default=0, help="アセンション (0-10)")
        ap.add_argument("--seed", "-s", required=True, help="実機画面右上のシード文字列")
        ap.add_argument("--ckpt", default=None, help="重みファイルパス（省略時はキャラの標準モデル）")
        ap.add_argument("--device", default="cpu", help="cpu または cuda")
        ap.add_argument("--game-mode", default="standard", choices=["standard", "dread"])
        ap.add_argument("--out", "-o", default=None, help="solve時の手順書出力先(.md)")
        ap.add_argument("--resume", action="store_true", help="play時に保存済みセッションから再開")
        args = ap.parse_args()
        if not (0 <= args.asc <= 10):
            ap.error("--asc は 0〜10 の範囲で指定してください。")

    if args.mode == "solve":
        cmd_solve(args)
    else:
        cmd_play(args)


if __name__ == "__main__":
    main()

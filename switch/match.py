"""switch_match.py - Switch DB 매칭: 시퀀스 기반 + 편집거리 보정 (오타 수준만 교정)."""

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

_db = None


def _load_db():
    """switch_db.json 로드 (싱글턴)."""
    global _db
    if _db is None:
        db_path = Path(__file__).parent / "db" / "switch_db.json"
        if not db_path.exists():
            log.warning("switch_db.json not found: %s", db_path)
            _db = []
        else:
            with open(db_path, encoding="utf-8") as f:
                _db = json.load(f)
            log.info("switch DB loaded: %d entries", len(_db))
    return _db


def _levenshtein(a, b):
    """편집거리 계산."""
    if len(a) < len(b):
        return _levenshtein(b, a)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def _is_similar(a, b, max_dist=2):
    """편집거리 기반 유사 판정. 오타 수준(1~2글자)만 허용."""
    a = a.upper().strip()
    b = b.upper().strip()
    if a == b:
        return True
    if abs(len(a) - len(b)) > max_dist:
        return False
    return _levenshtein(a, b) <= max_dist


def _seq_from_switch_data(data):
    """switch_data → 위에서 아래 순서 텍스트 리스트 + note (빈 값 제외)."""
    seq = []
    for stage in range(1, 9):
        h = data.get(f"{stage}STAGE_H", "-")
        l = data.get(f"{stage}STAGE_L", "-")
        if h and h != "-":
            seq.append(h)
        if l and l != "-":
            seq.append(l)
    # note를 마지막에 추가
    note = data.get("switch_note", "")
    if note and note != "-":
        seq.append(note)
    return seq


def _seq_from_db_entry(entry):
    """DB entry → 위에서 아래 순서 텍스트 리스트 + note."""
    seq = []
    for stage in range(1, 9):
        h = entry.get(f"{stage}H")
        l = entry.get(f"{stage}L")
        if h:
            seq.append(h)
        if l:
            seq.append(l)
    # note를 마지막에 추가
    note = entry.get("note")
    if note:
        seq.append(note)
    return seq


def _entry_to_switch_data(entry):
    """DB entry를 switch_data dict 형식으로 변환."""
    return {
        "SWITCH_STAGE": str(entry.get("stage", "-")),
        "1STAGE_H": entry.get("1H") or "-",
        "1STAGE_L": entry.get("1L") or "-",
        "2STAGE_H": entry.get("2H") or "-",
        "2STAGE_L": entry.get("2L") or "-",
        "3STAGE_H": entry.get("3H") or "-",
        "3STAGE_L": entry.get("3L") or "-",
        "4STAGE_H": entry.get("4H") or "-",
        "4STAGE_L": entry.get("4L") or "-",
        "PI/LM_RANGE": "-",
        "PI/LM_UNIT": "-",
        "SWITCH_GUARD": "-",
        "matched_type": entry.get("type"),
    }


def match_switch(switch_data):
    """
    시퀀스 기반 DB 매칭.

    - 텍스트 순서(위→아래)가 동일하면 매칭
    - 편집거리 2 이내 허용 (I/l, O/0 같은 오타 보정)
    - 시퀀스 길이가 다르면 매칭 안 함 (없는 걸 채우지 않음)

    Returns:
        (matched_entry, corrected_switch_data) or (None, None)
    """
    db = _load_db()
    if not db:
        return None, None

    extracted_seq = _seq_from_switch_data(switch_data)
    if not extracted_seq:
        return None, None

    for entry in db:
        db_seq = _seq_from_db_entry(entry)

        # 길이 다르면 스킵 (없는 걸 넣지 않음)
        if len(extracted_seq) != len(db_seq):
            continue

        # 순서대로 비교, 편집거리 허용
        if all(_is_similar(e, d) for e, d in zip(extracted_seq, db_seq)):
            corrected = _entry_to_switch_data(entry)
            return entry, corrected

    return None, None

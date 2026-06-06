"""
Keyword effectiveness analysis per task.

For each candidate keyword, compute:
  - Mutual Information (MI) with the task label
  - Presence count in training set
  - Class-conditional distribution (P(class | keyword present/absent))

Output: console report + keyword_analysis.txt
"""

import json
import os
import jieba
import numpy as np
from sklearn.metrics import mutual_info_score

TRAIN_FILE = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
OUT_FILE   = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\keyword_analysis.txt"
MIN_COUNT  = 3   # skip keywords that appear fewer than this many times

jieba.setLogLevel("ERROR")

CANDIDATE_KEYWORDS: list[str] = [
    # ── Environment ──────────────────────────────────────────────────────────
    "碳中和", "淨零排放", "碳足跡", "碳排放量", "溫室氣體", "氣候變遷", "氣候風險",
    "再生能源", "太陽能", "風力發電", "綠能", "能源效率", "節能", "用電",
    "循環經濟", "減碳目標", "碳盤查", "碳交易", "碳稅", "碳費",
    "節能減碳", "廢棄物管理", "廢水處理", "污染防治", "空氣品質",
    "水資源管理", "節水", "生物多樣性", "生態保育", "綠化", "植樹",
    "Scope1", "Scope2", "Scope3", "GHG", "CO2", "甲烷",
    "TCFD", "SASB", "GRI", "CDP", "ISO14001",
    # ── Social ────────────────────────────────────────────────────────────────
    "多元共融", "供應鏈管理", "勞工安全", "社會責任", "職業健康",
    "人權保障", "社區參與", "員工培訓", "薪酬公平", "員工福利",
    "職場安全", "性別平等", "包容性", "弱勢群體", "公益", "志工",
    "SDGs", "永續發展目標", "社會影響", "在地採購",
    # ── Governance ───────────────────────────────────────────────────────────
    "董事會", "風險管理", "資訊揭露", "企業治理", "稽核委員會",
    "反貪腐", "法遵管理", "永續報告書", "公司治理", "獨立董事",
    "薪酬委員會", "審計", "合規", "透明度", "內部控制",
    # ── Commitment / action ──────────────────────────────────────────────────
    "承諾", "預計", "將於", "旨在", "計畫", "目標設定", "落實", "執行", "投入", "建立",
    "推動", "推進", "實現", "達成", "完成", "強化", "提升", "改善",
    "減少", "降低", "增加", "擴大", "推廣", "導入", "採用",
    "監測", "評估", "揭露", "報告", "認證", "驗證", "查核",
    # ── Time / completion ────────────────────────────────────────────────────
    "已完成", "已實施", "已達成", "現已", "業已", "目前", "持續",
    "近期", "明年", "今年", "本年度",
    "短期", "中期", "長期",
    "2025", "2026", "2027", "2028", "2029",
    "2030", "2031", "2032", "2033", "2034", "2035",
    "2040", "2045", "2050",
    # ── General ESG ──────────────────────────────────────────────────────────
    "永續", "ESG", "CSR", "企業社會責任", "永續發展",
    # ── Task 3 清楚度 / 誤導 相關詞 ────────────────────────────────────────────
    "漂綠", "誇大", "虛假", "誤導", "不實", "未達標", "無依據", "過度宣稱",
    "模糊", "不明確", "缺乏量化", "泛泛而談", "難以驗證", "無法核實",
    "量化", "具體目標", "第三方驗證", "基準年", "明確時程", "科學基礎",
]

# ── Register all keywords so jieba treats multi-char terms as single tokens ───
for _kw in CANDIDATE_KEYWORDS:
    jieba.add_word(_kw)

# ── Label parsers ─────────────────────────────────────────────────────────────

def _parse(val, task: int):
    s = str(val).strip().lower()
    maps = {
        1: {"": 0, "no": 0, "0": 0, "yes": 1, "1": 1},
        2: {"": 0, "n/a": 0, "0": 0, "no": 1, "1": 1, "yes": 2, "2": 2},
        3: {"clear": 0, "not clear": 1, "not_clear": 1, "misleading": 2, "n/a": 3, "": 3},
        4: {
            "": 4, "n/a": 4, "4": 4,
            "already": 0, "0": 0,
            "within 2 years": 1, "within_2_years": 1, "1": 1,
            "between 2 and 5 years": 2, "2-5 years": 2, "between_2_and_5_years": 2, "2": 2,
            "more than 5 years": 3, "more_than_5_years": 3, "3": 3,
        },
    }
    return maps[task].get(s, None)


TASK_CLASS_NAMES = {
    1: ["No", "Yes"],
    2: ["N/A", "No", "Yes"],
    3: ["Clear", "NotClear", "Misleading", "N/A"],
    4: ["Already", "Within2y", "2-5y", "5y+", "N/A"],
}

# ── Load data ─────────────────────────────────────────────────────────────────

def load_records():
    records = []
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text   = (item.get("extract_image_raw", "") + " " + item.get("data", ""))
            tokens = set(jieba.cut(text))
            labels = {}
            for t in [1, 2, 3, 4]:
                lbl = _parse(item.get(f"task{t}", ""), t)
                if lbl is not None:
                    labels[t] = lbl
            records.append({"tokens": tokens, "labels": labels})
    return records

# ── Analysis ──────────────────────────────────────────────────────────────────

def analyze_task(task_id: int, records: list[dict]) -> list[dict]:
    task_records = [(r["tokens"], r["labels"][task_id])
                    for r in records if task_id in r["labels"]]
    if not task_records:
        return []
    token_sets, labels = zip(*task_records)
    labels = np.array(labels)
    n_total = len(labels)
    class_names = TASK_CLASS_NAMES[task_id]
    n_classes = len(class_names)

    results = []
    for kw in CANDIDATE_KEYWORDS:
        presence = np.array([1 if kw in tokens else 0 for tokens in token_sets])
        cnt = int(presence.sum())
        if cnt < MIN_COUNT:
            continue

        mi = mutual_info_score(labels, presence)

        # Class-conditional distributions
        present_labels = labels[presence == 1]
        absent_labels  = labels[presence == 0]

        def dist(arr):
            if len(arr) == 0:
                return [0.0] * n_classes
            counts = np.bincount(arr, minlength=n_classes)[:n_classes]
            return (counts / len(arr)).tolist()

        results.append({
            "keyword":      kw,
            "mi":           float(mi),
            "count":        cnt,
            "pct":          100.0 * cnt / n_total,
            "dist_present": dist(present_labels),
            "dist_absent":  dist(absent_labels),
        })

    results.sort(key=lambda x: -x["mi"])
    return results


def format_task_report(task_id: int, results: list[dict], top_n: int = 40) -> str:
    class_names = TASK_CLASS_NAMES[task_id]
    lines = []
    lines.append(f"\n{'='*80}")
    lines.append(f"  Task {task_id}  —  Top {top_n} keywords by Mutual Information")
    lines.append(f"  Classes: {class_names}")
    lines.append(f"{'='*80}")

    header_cls = "  ".join(f"{c:>7}" for c in class_names)
    lines.append(
        f"  {'Keyword':<20} {'MI':>8}  {'Count':>5} {'%':>5}  "
        f"[Present: {header_cls}]  [Absent: {header_cls}]"
    )
    lines.append("  " + "-" * 110)

    for r in results[:top_n]:
        p_str = "  ".join(f"{v:>7.1%}" for v in r["dist_present"])
        a_str = "  ".join(f"{v:>7.1%}" for v in r["dist_absent"])
        lines.append(
            f"  {r['keyword']:<20} {r['mi']:>8.5f}  {r['count']:>5} {r['pct']:>4.1f}%"
            f"  [{p_str}]  [{a_str}]"
        )

    # Suggested keep list (MI > median of top-20, or MI > 0.001)
    keep = [r["keyword"] for r in results if r["mi"] > 0.001]
    lines.append(f"\n  → Suggested keywords for Task {task_id} (MI > 0.001, {len(keep)} total):")
    for i in range(0, len(keep), 8):
        chunk = keep[i:i+8]
        lines.append("    " + ", ".join(f'"{k}"' for k in chunk))

    return "\n".join(lines)


def main():
    print(f"Loading {TRAIN_FILE} ...")
    records = load_records()
    print(f"Loaded {len(records)} records.\n")

    all_text = ""
    for task_id in [1, 2, 3, 4]:
        results = analyze_task(task_id, records)
        report  = format_task_report(task_id, results)
        print(report)
        all_text += report + "\n"

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(all_text)
    print(f"\nReport saved → {OUT_FILE}")


if __name__ == "__main__":
    main()

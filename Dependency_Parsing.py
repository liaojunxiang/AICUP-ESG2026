#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ESG AICUP 2026 — Yes/No 分組詞頻分析
統計 task1=Yes 與 task1=No 各自哪些詞出現機率最高
"""

import json
import re
from collections import Counter

import jieba
import jieba.posseg as pseg

JSONL_PATH = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\vlm_qwen3.7_data\train.jsonl"
OUTPUT_TXT = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\word_prob_yn.txt"
TOP_N      = 30   # 每組顯示前幾名

# 停用詞（過濾無意義的高頻字）
STOPWORDS = {
    '的', '了', '在', '是', '與', '及', '或', '並', '等', '為',
    '以', '對', '由', '於', '將', '其', '之', '也', '都', '但',
    '而', '且', '不', '有', '可', '中', '上', '下', '內', '外',
    '年', '月', '日', '第', '個', '各', '該', '此', '如', '即',
    '已', '再', '更', '較', '約', '共', '每', '全', '各', '本',
    '無', '非', '未', '所', '被', '依', '按', '應', '需', '能',
    '\n', ' ', '　', '，', '。', '、', '：', '；', '！', '？',
    '（', '）', '「', '」', '【', '】', '-', '—', '·', '/',
}

# 保留的詞性（名詞、動詞、形容詞為主）
KEEP_FLAGS = {'n', 'v', 'vn', 'vd', 'a', 'an', 'ad', 'nr', 'ns', 'nt', 'nz', 'eng'}


def clean_text(text: str) -> str:
    text = re.sub(r'\|[^\n]*\|', '', text)   # 移除 Markdown 表格
    text = re.sub(r'[○△※註\d]', '', text)    # 移除數字/符號
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Jieba 斷詞，只保留有意義的詞性且長度 >= 2。"""
    cleaned = clean_text(text)
    words = []
    for w, flag in pseg.cut(cleaned):
        if (len(w) >= 2
                and w not in STOPWORDS
                and flag[:1] in KEEP_FLAGS):
            words.append(w)
    return words


def word_probs(word_counts: Counter, total_docs: int) -> dict[str, float]:
    """每個詞在幾篇文件中出現 → 出現機率 (document frequency)。"""
    return {w: cnt / total_docs for w, cnt in word_counts.items()}


def main():
    records = []
    with open(JSONL_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line.strip()))

    yes_docs, no_docs = [], []
    for rec in records:
        label = rec.get('task1', '').strip()
        text  = rec.get('data', '') + ' ' + rec.get('extract_image', '')
        if label == 'Yes':
            yes_docs.append(text)
        elif label == 'No':
            no_docs.append(text)

    print(f"Yes: {len(yes_docs)} 筆    No: {len(no_docs)} 筆\n")

    # 統計每個詞在幾篇文件中出現（document frequency）
    def doc_freq(docs):
        freq = Counter()
        for doc in docs:
            words = set(tokenize(doc))   # set → 每篇只算一次
            freq.update(words)
        return freq

    yes_freq = doc_freq(yes_docs)
    no_freq  = doc_freq(no_docs)

    yes_prob = word_probs(yes_freq, len(yes_docs))
    no_prob  = word_probs(no_freq,  len(no_docs))

    # 鑑別力 = P(w|Yes) - P(w|No)，正值代表偏向 Yes，負值偏向 No
    all_words = set(yes_prob) | set(no_prob)
    discriminative = {
        w: yes_prob.get(w, 0) - no_prob.get(w, 0)
        for w in all_words
    }

    top_yes   = sorted(yes_prob.items(),        key=lambda x: -x[1])[:TOP_N]
    top_no    = sorted(no_prob.items(),         key=lambda x: -x[1])[:TOP_N]
    top_yes_d = sorted(discriminative.items(),  key=lambda x: -x[1])[:TOP_N]
    top_no_d  = sorted(discriminative.items(),  key=lambda x:  x[1])[:TOP_N]

    lines = [
        "=" * 60,
        f"Yes 組高頻詞 (共 {len(yes_docs)} 篇)  — 出現機率",
        "=" * 60,
    ]
    for w, p in top_yes:
        bar = '█' * int(p * 30)
        lines.append(f"  {w:<10} {p:.3f}  {bar}")

    lines += [
        "",
        "=" * 60,
        f"No 組高頻詞 (共 {len(no_docs)} 篇)  — 出現機率",
        "=" * 60,
    ]
    for w, p in top_no:
        bar = '█' * int(p * 30)
        lines.append(f"  {w:<10} {p:.3f}  {bar}")

    lines += [
        "",
        "=" * 60,
        "鑑別力最強的 Yes 詞 (P_yes - P_no 最大)",
        "=" * 60,
    ]
    for w, d in top_yes_d:
        lines.append(f"  {w:<10} +{d:.3f}  (Yes={yes_prob.get(w,0):.3f}  No={no_prob.get(w,0):.3f})")

    lines += [
        "",
        "=" * 60,
        "鑑別力最強的 No 詞 (P_no - P_yes 最大)",
        "=" * 60,
    ]
    for w, d in top_no_d:
        lines.append(f"  {w:<10} {d:.3f}  (Yes={yes_prob.get(w,0):.3f}  No={no_prob.get(w,0):.3f})")

    output = '\n'.join(lines)
    print(output)

    with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
        f.write(output)
    print(f"\n結果已儲存: {OUTPUT_TXT}")


if __name__ == '__main__':
    main()

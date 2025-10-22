#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计 json 文件夹中的标注数据：
1) 统计所有类别计数（如 keyboard: 19）
2) 统计属性 text 和 image_caption 的 token 数均值、方差、直方区间分布，并输出众数区间

特性：
- 支持遍历 json 目录下的 .json 和 .jsonl 文件
- 兼容 UTF-8 与含中文路径
- 轻量 tokenizer：
  * 优先用空白分隔
  * 对连续 CJK 字符串按每个字符计 1 token（避免中文无空格导致极端长 token）
- 可配置区间 bin（默认 10 个 token 为一档，如 0-9、10-19、...）
- 输出到 json_statistics 目录：
  * categories_count.csv
  * text_token_distribution.csv
  * image_caption_token_distribution.csv
  * token_summary.txt

用法：
  python json_statistics/json_stats.py --json-dir json --binsize 10
"""

import os
import sys
import json
import math
import csv
import argparse
from typing import Dict, List, Tuple, Any, Iterable, Union

# --------------------------- Tokenizer ---------------------------
CJK_RANGES = [
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0x3400, 0x4DBF),   # CJK Unified Ideographs Extension A
    (0x20000, 0x2A6DF), # Extension B
    (0x2A700, 0x2B73F), # Extension C
    (0x2B740, 0x2B81F), # Extension D
    (0x2B820, 0x2CEAF), # Extension E
    (0x2CEB0, 0x2EBEF), # Extension F
    (0x3000, 0x303F),   # CJK Symbols and Punctuation
    (0x3040, 0x309F),   # Hiragana
    (0x30A0, 0x30FF),   # Katakana
    (0x31F0, 0x31FF),   # Katakana Phonetic Extensions
    (0xFF00, 0xFFEF),   # Halfwidth and Fullwidth Forms
]

def is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    for start, end in CJK_RANGES:
        if start <= code <= end:
            return True
    return False


def simple_tokenize(text: str) -> List[str]:
    """CJK 友好 tokenizer。
    - 先按空白切分
    - 对每个切分块，如果全是 CJK 字符，则每个字符 1 token；否则该块为 1 token
    """
    if not text:
        return []
    tokens: List[str] = []
    for chunk in str(text).split():
        if chunk and all(is_cjk_char(c) for c in chunk):
            tokens.extend(list(chunk))
        else:
            tokens.append(chunk)
    return tokens

# --------------------------- IO helpers ---------------------------

def read_text_file(path: str) -> str:
    import numpy as np
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return data.tobytes().decode('utf-8', errors='ignore')
    except Exception:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()


def resolve_dir(path: str, script_dir: str) -> str:
    """将可能的相对目录解析为可用的绝对目录。
    尝试顺序：
    1) 绝对路径（原样）
    2) 相对当前工作目录的路径
    3) 相对脚本所在目录的路径
    4) 相对脚本上一级目录的路径（常见结构：json_statistics 与 json 为同级）
    若都不存在，则返回首个候选（便于后续报错提示）。
    """
    candidates: List[str] = []
    if os.path.isabs(path):
        candidates.append(path)
    else:
        candidates.append(os.path.abspath(path))
        candidates.append(os.path.abspath(os.path.join(script_dir, path)))
        candidates.append(os.path.abspath(os.path.join(script_dir, '..', path)))

    for p in candidates:
        if os.path.isdir(p):
            return p
    return candidates[0]


def iter_json_records(file_path: str) -> Iterable[Dict[str, Any]]:
    """遍历一个 json 或 jsonl 文件中的记录。
    - .json: 允许是对象或对象数组
    - .jsonl: 每行一个 JSON 对象
    """
    text = read_text_file(file_path)
    name_lower = file_path.lower()
    if name_lower.endswith('.jsonl'):
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                continue
    else:  # .json
        try:
            obj = json.loads(text)
        except Exception:
            return
        if isinstance(obj, dict):
            yield obj
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    yield item

# --------------------------- Stats helpers ---------------------------

def push_count(counter: Dict[str, int], key: str, inc: int = 1):
    counter[key] = counter.get(key, 0) + inc


def get_bin_range(v: int, binsize: int) -> Tuple[int, int]:
    start = (v // binsize) * binsize
    end = start + binsize - 1
    return start, end


def descriptive_stats(values: List[int]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    n = len(values)
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, var

# --------------------------- Path extraction helpers ---------------------------
def _iter_by_path(obj: Any, parts: List[str], idx: int = 0) -> Iterable[Any]:
    """内部：按 a.b[].c 语法遍历，返回匹配到的值集合。
    - 'key' 普通对象键
    - 'key[]' 表示数组展开
    """
    if idx >= len(parts):
        yield obj
        return
    part = parts[idx]
    is_list = part.endswith('[]')
    key = part[:-2] if is_list else part
    next_objs: List[Any] = []
    if isinstance(obj, dict) and key in obj:
        val = obj[key]
        if is_list and isinstance(val, list):
            next_objs = val
        else:
            next_objs = [val]
    elif isinstance(obj, list):
        # 遍历所有项继续匹配
        for it in obj:
            yield from _iter_by_path(it, parts, idx)
        return
    else:
        return
    for no in next_objs:
        if no is None:
            continue
        yield from _iter_by_path(no, parts, idx + 1)


def extract_by_path(record: Dict[str, Any], path: str) -> List[Any]:
    """按 'a.b[]..c' 路径提取值，返回匹配值列表（可能为空）。"""
    parts = [p for p in path.split('.') if p]
    out: List[Any] = []
    for v in _iter_by_path(record, parts, 0):
        out.append(v)
    return out


def first_non_empty_by_paths(record: Dict[str, Any], paths: List[str]) -> Union[Any, None]:
    """返回按优先级第一个路径提取到的非空值（可能是 str/list/dict）。"""
    for p in paths:
        vals = extract_by_path(record, p)
        # 选择第一个非空值
        for v in vals:
            if v not in (None, '', [], {}):
                return v
    return None

# --------------------------- Main logic ---------------------------

def main():
    parser = argparse.ArgumentParser(description='统计 json 目录中的类别与 token 分布')
    parser.add_argument('--json-dir', type=str, default='json', help='包含 json 的目录')
    parser.add_argument('--out-dir', type=str, default='json_statistics', help='输出目录')
    parser.add_argument('--binsize', type=int, default=10, help='token 直方区间大小, 如 10 表示 0-9,10-19,...')
    parser.add_argument('--category-keys', type=str, nargs='*', default=[
        # 常见标注键
        'label','category','class','label_name','categories','labels',
        # 明确支持本数据集：
        'category_name', 'annotations[].category_name', 'annotation.category_name',
        # 路径式（示例）
        'annotation.label','annotations[].label','objects[].category','data.label'
    ],
                        help='类别字段可能的键名，按优先级匹配')
    parser.add_argument('--text-keys', type=str, nargs='*', default=[
        'text', 'meta.text', 'metadata.text', 'data.text', 'info.text',
        'messages[].content', 'conversation[].text',
        # 明确支持本数据集：
        'annotations[].expressions[].text', 'expressions[].text', 'annotations[].text'
    ], help='text 字段候选键（支持路径 a.b[] 语法）')
    parser.add_argument('--caption-keys', type=str, nargs='*', default=[
        'image_caption', 'caption', 'meta.caption', 'metadata.caption', 'data.caption',
        'captions[]'
    ], help='image_caption 字段候选键（支持路径 a.b[] 语法）')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_dir = resolve_dir(args.json_dir, script_dir)
    out_dir = os.path.abspath(args.out_dir) if os.path.isabs(args.out_dir) else os.path.abspath(os.path.join(script_dir, args.out_dir))
    binsize = max(1, args.binsize)

    os.makedirs(out_dir, exist_ok=True)
    print(f"输入目录解析: {args.json_dir} -> {json_dir}")
    print(f"输出目录解析: {args.out_dir} -> {out_dir}")

    # 汇总容器
    categories: Dict[str, int] = {}
    text_tokens: List[int] = []
    caption_tokens: List[int] = []
    text_hist: Dict[Tuple[int, int], int] = {}
    caption_hist: Dict[Tuple[int, int], int] = {}

    # 诊断：逐文件记录字段命中情况
    diag_rows: List[List[Any]] = []
    diag_rows.append(['file','category_hit_key','category_value_preview','text_hit_key','text_token','caption_hit_key','caption_token'])

    # 遍历 json 目录
    if not os.path.isdir(json_dir):
        print(f"警告: 目录不存在: {json_dir}")
        print("提示: 可以使用 --json-dir 指定绝对路径, 例如:")
        print("      --json-dir \"D:\\use_as_desktop\\学姐的画图任务\\json\"")
        return 1

    for root, _, files in os.walk(json_dir):
        for fname in files:
            if not fname.lower().endswith(('.json', '.jsonl')):
                continue
            fpath = os.path.join(root, fname)
            for rec in iter_json_records(fpath):
                # 用于诊断展示的文件名：优先 JSON 中的 file_name，其次 JSON 文件名
                display_name = None
                try:
                    fn = rec.get('file_name') if isinstance(rec, dict) else None
                except Exception:
                    fn = None
                if isinstance(fn, str) and fn.strip():
                    display_name = os.path.basename(fn.strip())
                else:
                    display_name = os.path.basename(fpath)
                # 1) 类别统计：按优先级找第一个存在的键
                # 收集类别：对命中的首个路径，统计其中的所有值
                cat_key = None
                cat_vals: List[Any] = []
                for k in args.category_keys:
                    vals = extract_by_path(rec, k)
                    vals = [v for v in vals if v not in (None, '', [], {})]
                    if vals:
                        cat_key = k
                        cat_vals = vals
                        break
                if cat_key is not None and cat_vals:
                    for v in cat_vals:
                        if isinstance(v, list):
                            for it in v:
                                push_count(categories, str(it))
                        else:
                            push_count(categories, str(v))

                # 2) text / image_caption token 统计
                txt_key_hit = None
                cap_key_hit = None
                txt_vals: List[Any] = []
                cap_vals: List[Any] = []

                for k in args.text_keys:
                    vals = extract_by_path(rec, k)
                    vals = [v for v in vals if v not in (None, '', [], {})]
                    if vals:
                        txt_key_hit = k
                        txt_vals = vals
                        break

                for k in args.caption_keys:
                    vals = extract_by_path(rec, k)
                    vals = [v for v in vals if v not in (None, '', [], {})]
                    if vals:
                        cap_key_hit = k
                        cap_vals = vals
                        break

                # 合并同文件内多段文本/描述再做 token 统计
                txt_combined = None
                if txt_vals:
                    parts: List[str] = []
                    for v in txt_vals:
                        if isinstance(v, (dict, list)):
                            parts.append(json.dumps(v, ensure_ascii=False))
                        else:
                            parts.append(str(v))
                    txt_combined = "\n".join(p.strip() for p in parts if str(p).strip())

                cap_combined = None
                if cap_vals:
                    parts: List[str] = []
                    for v in cap_vals:
                        if isinstance(v, (dict, list)):
                            parts.append(json.dumps(v, ensure_ascii=False))
                        else:
                            parts.append(str(v))
                    cap_combined = "\n".join(p.strip() for p in parts if str(p).strip())

                tlen = None
                if isinstance(txt_combined, str) and txt_combined.strip():
                    tlen = len(simple_tokenize(txt_combined))
                    text_tokens.append(tlen)
                    rng = get_bin_range(tlen, binsize)
                    text_hist[rng] = text_hist.get(rng, 0) + 1

                clen = None
                if isinstance(cap_combined, str) and cap_combined.strip():
                    clen = len(simple_tokenize(cap_combined))
                    caption_tokens.append(clen)
                    rng = get_bin_range(clen, binsize)
                    caption_hist[rng] = caption_hist.get(rng, 0) + 1

                # 诊断记录一行
                # 诊断：文件名仅保留图片名或 JSON 文件名，去除长路径
                preview_val = ''
                if cat_key is not None and cat_vals:
                    try:
                        preview_val = str(cat_vals[0])[:60]
                    except Exception:
                        preview_val = ''

                diag_rows.append([
                    display_name,
                    cat_key or '', preview_val,
                    txt_key_hit or '', tlen if tlen is not None else '',
                    cap_key_hit or '', clen if clen is not None else '',
                ])

    # 计算均值与方差
    text_mean, text_var = descriptive_stats(text_tokens)
    cap_mean, cap_var = descriptive_stats(caption_tokens)

    # 众数区间（计数最高的区间）
    def mode_bin(hist: Dict[Tuple[int, int], int]) -> Tuple[Tuple[int, int], int]:
        if not hist:
            return ((0, 0), 0)
        return max(hist.items(), key=lambda kv: kv[1])

    text_mode_rng, text_mode_cnt = mode_bin(text_hist)
    cap_mode_rng, cap_mode_cnt = mode_bin(caption_hist)

    # 输出 CSV：类别计数
    cat_csv = os.path.join(out_dir, 'categories_count.csv')
    with open(cat_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['category', 'count'])
        for k, v in sorted(categories.items(), key=lambda kv: (-kv[1], kv[0])):
            w.writerow([k, v])

    # 输出 CSV：text token 直方区间
    text_csv = os.path.join(out_dir, 'text_token_distribution.csv')
    with open(text_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['range_start', 'range_end', 'file_count'])
        for (s, e), c in sorted(text_hist.items()):
            w.writerow([s, e, c])

    # 输出 CSV：image_caption token 直方区间
    cap_csv = os.path.join(out_dir, 'image_caption_token_distribution.csv')
    with open(cap_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['range_start', 'range_end', 'file_count'])
        for (s, e), c in sorted(caption_hist.items()):
            w.writerow([s, e, c])

    # 输出汇总 txt
    summary_txt = os.path.join(out_dir, 'token_summary.txt')
    with open(summary_txt, 'w', encoding='utf-8') as f:
        f.write("== Token Summary ==\n")
        f.write(f"Binsize: {binsize}\n\n")

        f.write("[text]\n")
        f.write(f"count = {len(text_tokens)}\n")
        f.write(f"mean = {text_mean:.3f}, var = {text_var:.3f}\n")
        f.write(f"mode_range = [{text_mode_rng[0]}, {text_mode_rng[1]}], files = {text_mode_cnt}\n\n")

        f.write("[image_caption]\n")
        f.write(f"count = {len(caption_tokens)}\n")
        f.write(f"mean = {cap_mean:.3f}, var = {cap_var:.3f}\n")
        f.write(f"mode_range = [{cap_mode_rng[0]}, {cap_mode_rng[1]}], files = {cap_mode_cnt}\n")

    # 输出诊断 CSV
    diag_csv = os.path.join(out_dir, 'diagnostics.csv')
    with open(diag_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerows(diag_rows)

    print("统计完成：")
    print("-", cat_csv)
    print("-", text_csv)
    print("-", cap_csv)
    print("-", summary_txt)
    print("-", diag_csv)
    return 0


if __name__ == '__main__':
    sys.exit(main())

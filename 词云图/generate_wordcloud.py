#!/usr/bin/env python3
"""
从 ../json 读取非空 image_caption，做词云统计：
- 使用 spaCy 分词与词性标注，提取名词（NOUN/PROPN），用 lemma 归并；
- 中文优先使用 spaCy 中文模型；若缺失则回退到 jieba（按名词词性过滤 n/nr/ns/nt/nz）；
- 若两者都不可用，对英文退化为正则英文词抽取（仅英文），不做词性；
- 支持中英文停用词（stopwords）过滤，可额外通过 --stopwords 自定义扩展；
- 统计频次，输出 CSV（列：weight,word,color,url；后两列留空）；
- 生成 wordcloud.png（尽量使用 Times New Roman 字体）。

运行：
    python generate_wordcloud.py  --json-dir "..\\json"  --min-count 2  --topk 500
可选：
    --font 指定字体路径
    --stopwords 追加自定义停用词文件（每行一个）
    --min-len 词最小长度过滤（默认2）
"""
from __future__ import annotations

import re
import json
from pathlib import Path
from collections import Counter
from typing import List, Tuple, Optional, Set

import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parent
DEFAULT_JSON_DIR = (Path(__file__).parent.parent / 'json')


def find_times_font() -> Optional[str]:
    candidates = [
        r"C:\\Windows\\Fonts\\times.ttf",
        r"C:\\Windows\\Fonts\\timesi.ttf",
        r"C:\\Windows\\Fonts\\timesbd.ttf",
        r"C:\\Windows\\Fonts\\timesbi.ttf",
        r"C:\\Windows\\Fonts\\Times New Roman.ttf",
        r"C:\\Windows\\Fonts\\Times.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def load_captions(json_dir: Path) -> List[str]:
    texts: List[str] = []
    for j in sorted(Path(json_dir).glob('*.json')):
        try:
            data = json.loads(j.read_text(encoding='utf-8'))
            cap = str(data.get('image_caption', '')).strip()
            if cap:
                texts.append(cap)
        except Exception:
            continue
    return texts


class NounExtractor:
    def __init__(self, min_len: int = 2, extra_stopwords: Optional[Set[str]] = None) -> None:
        self.min_len = min_len
        self.extra_stopwords: Set[str] = extra_stopwords or set()
        # 英文
        self.en_mode = None
        self.en_nlp = None
        # 中文
        self.zh_mode = None
        self.zh_nlp = None
        self.jieba_ok = False

        # 英文优先 spaCy
        try:
            import spacy  # type: ignore
            try:
                self.en_nlp = spacy.load('en_core_web_sm')
                self.en_mode = 'spacy'
            except Exception:
                self.en_mode = 'regex'
        except Exception:
            self.en_mode = 'regex'

        # 中文优先 spaCy
        try:
            import spacy  # type: ignore
            try:
                self.zh_nlp = spacy.load('zh_core_web_sm')
                self.zh_mode = 'spacy'
            except Exception:
                self.zh_mode = None
        except Exception:
            self.zh_mode = None
        # 中文回退 jieba
        if self.zh_mode is None:
            try:
                import jieba
                import jieba.posseg as pseg  # noqa: F401
                self.jieba_ok = True
                self.zh_mode = 'jieba'
            except Exception:
                self.zh_mode = 'none'

        # 停用词
        self.en_stop: Set[str] = set()
        self.zh_stop: Set[str] = set()
        try:
            from spacy.lang.en.stop_words import STOP_WORDS as EN_STOP  # type: ignore
            self.en_stop |= set(EN_STOP)
        except Exception:
            pass
        try:
            from spacy.lang.zh.stop_words import STOP_WORDS as ZH_STOP  # type: ignore
            self.zh_stop |= set(ZH_STOP)
        except Exception:
            # 基础中文停用词兜底
            self.zh_stop |= {"的", "了", "在", "是", "和", "与", "及", "或", "一个", "一些", "上", "下", "中"}
        self.en_stop |= {"'s", "n't", "'re"}
        self.en_stop |= {"a", "an", "the"}
        self.en_stop |= set(str(i) for i in range(0, 10000))
        self.zh_stop |= self.extra_stopwords
        self.en_stop |= self.extra_stopwords

    @staticmethod
    def has_cjk(text: str) -> bool:
        return any('\u4e00' <= ch <= '\u9fff' for ch in text)

    def _filter_len(self, w: str) -> bool:
        return len(w) >= self.min_len

    def extract_nouns(self, text: str) -> List[str]:
        # 根据是否含有中文来切换流程；混合文本会分别产出中英词
        tokens: List[str] = []
        has_zh = self.has_cjk(text)
        if has_zh:
            if self.zh_mode == 'spacy' and self.zh_nlp is not None:
                doc = self.zh_nlp(text)
                for tok in doc:
                    if tok.is_space or tok.is_punct or tok.like_num:
                        continue
                    # 中文也采用 NOUN/PROPN（UD 标签）
                    if tok.pos_ in {'NOUN', 'PROPN'}:
                        t = tok.text.strip()
                        if t and (t not in self.zh_stop) and self._filter_len(t):
                            tokens.append(t)
            elif self.zh_mode == 'jieba' and self.jieba_ok:
                import jieba.posseg as pseg
                for w, flag in pseg.cut(text):
                    if not w or w in self.zh_stop:
                        continue
                    # 仅保留名词相关词性
                    if flag and flag.startswith('n') and self._filter_len(w):
                        tokens.append(w)
            # 若中文流程不可用，不产生中文 token

        # 英文流程
        if self.en_mode == 'spacy' and self.en_nlp is not None:
            doc = self.en_nlp(text)
            for tok in doc:
                if tok.is_space or tok.is_punct or tok.like_num:
                    continue
                if tok.pos_ in {'NOUN', 'PROPN'}:
                    lemma = tok.lemma_.lower().strip()
                    if lemma and lemma not in self.en_stop and lemma.isascii() and self._filter_len(lemma):
                        tokens.append(lemma)
        else:
            # 退化方案：只抽取英文单词（不区分词性），再过滤停用词
            words = re.findall(r"[A-Za-z]{2,}", text)
            for w in words:
                wl = w.lower()
                if wl not in self.en_stop and self._filter_len(wl):
                    tokens.append(wl)
        return tokens


def build_wordcloud(freq: Counter, font_path: Optional[str], width: int = 1600, height: int = 900, bg_color: str = 'white') -> plt.Figure:
    try:
        from wordcloud import WordCloud  # type: ignore
    except Exception as e:
        raise RuntimeError("需要安装 wordcloud: pip install wordcloud") from e
    wc = WordCloud(
        width=width, height=height,
        background_color=bg_color,
        prefer_horizontal=0.95,
        relative_scaling=0.5,
        colormap='viridis',
        max_words=500,
        font_path=font_path,
    )
    wc.generate_from_frequencies(dict(freq))
    fig, ax = plt.subplots(figsize=(width/100, height/100), dpi=100)
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    fig.tight_layout()
    return fig


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--json-dir', type=str, default=str(DEFAULT_JSON_DIR))
    parser.add_argument('--min-count', type=int, default=1, help='最小词频')
    parser.add_argument('--topk', type=int, default=500, help='导出前K个词')
    parser.add_argument('--font', type=str, default='')
    parser.add_argument('--stopwords', type=str, default='', help='自定义停用词文件路径（每行一个词）')
    parser.add_argument('--min-len', type=int, default=2, help='最小词长度')
    args = parser.parse_args()

    json_dir = Path(args.json_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    caps = load_captions(json_dir)
    if not caps:
        print('未找到非空 caption，结束。')
        return
    print(f'总 caption 数：{len(caps)}')

    # 载入自定义停用词
    extra_sw: Set[str] = set()
    if args.stopwords:
        p = Path(args.stopwords)
        if p.exists():
            try:
                extra_sw = set(w.strip() for w in p.read_text(encoding='utf-8').splitlines() if w.strip())
            except Exception:
                pass

    extractor = NounExtractor(min_len=int(args.min_len), extra_stopwords=extra_sw)
    counter: Counter = Counter()
    for t in caps:
        tokens = extractor.extract_nouns(t)
        counter.update(tokens)

    # 过滤最小词频、保留前K
    items = [(w, c) for w, c in counter.items() if c >= args.min_count]
    items.sort(key=lambda x: (-x[1], x[0]))
    if args.topk and args.topk > 0:
        items = items[:args.topk]

    # 保存 CSV（weight,word,color,url）
    out_csv = OUTPUT_DIR / 'word_cloud.csv'
    with out_csv.open('w', encoding='utf-8', newline='') as f:
        f.write('weight,word,color,url\n')
        for w, c in items:
            f.write(f'{c},{w},,\n')
    print(f'CSV 已保存：{out_csv}')

    # 生成词云图
    font_path = args.font or find_times_font()
    try:
        fig = build_wordcloud(Counter(dict(items)), font_path)
        out_png = OUTPUT_DIR / 'wordcloud.png'
        fig.savefig(out_png, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'词云图已保存：{out_png}')
    except Exception as e:
        print(f'生成词云失败（可能未安装 wordcloud）：{e}')


if __name__ == '__main__':
    main()

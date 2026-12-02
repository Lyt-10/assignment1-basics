from __future__ import annotations
from importlib.resources import path
import os
import regex 
from pathlib import Path
import multiprocessing as mp
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple,BinaryIO
import os
import time
from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PATTERN = regex.compile(PAT)

#读文件
def read_text(path:str)->str:
    with open(path, 'r' , encoding="utf_8") as f:
        return f.read()
    
#gpt2规则分词
def pretokenize(text:str)->List[str]:
    return [m.group(0) for m in PATTERN.finditer(text)]

#统计预分词频率
def count_pretokens(text:str)-> Counter:
    counts = Counter()
    for m in PATTERN.finditer(text):
        counts[m.group(0)] += 1
    return counts

#按特殊词元把文本硬切开，分隔符本身被丢弃
def split_on_special_tokens(text: str, special_tokens: Sequence[str]) -> list[str]:
    if not special_tokens:
        return [text]

    # 长的优先：如果某个 token 是另一个的前缀，短分支会抢先匹配，留下半截
    alternation = "|".join(
        regex.escape(tok) for tok in sorted(special_tokens, key=len, reverse=True)
    )
    # regex.split 在相邻分隔符之间会产生空串，过滤掉，空串不能参与计数
    return [piece for piece in regex.split(alternation, text) if piece]

# 统计预分词频率，返回 id 序列的计数
def pretoken_freqs(text: str, special_tokens: Sequence[str] = ()) -> Counter[Chunk]:
    freqs: Counter[Chunk] = Counter()
    for piece in split_on_special_tokens(text, special_tokens):   # 先切文档
        for m in PATTERN.finditer(piece):                          # 再预分词
            freqs[tuple(m.group(0).encode("utf-8"))] += 1
    return freqs

Chunk = tuple[int, ...]          # 一条 id 序列
IdPair = tuple[int, int]         # 相邻 id 对：get_pairs 的键
BytePair = tuple[bytes, bytes]   # 一次合并：merges 的一项

#统计一条 id 序列内部所有相邻对的出现次数
def get_pairs(ids: Chunk) -> Counter[IdPair]:
    pairs: Counter[IdPair] = Counter()
    for i in range(len(ids)-1):
        pairs[(ids[i], ids[i+1])] += 1
    return pairs
 
#把序列里所有不重叠的 pair 替换成 new_id。 
def merge(ids: Chunk, pair: IdPair, new_id: int) -> Chunk:
    a,b= pair
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i< len(ids)-1 and ids[i] == a and ids[i+1] == b:
            out.append(new_id)
            i+=2
        else:
            out.append(ids[i])
            i+=1
    return tuple(out)

#把所有 chunk 的相邻对计数按频次累加成全局计数
def count_all_pairs(freqs: Counter[Chunk]) -> Counter[IdPair]:
    total: Counter[IdPair] = Counter()
    for ids, freq in freqs.items():
        for pair, count in get_pairs(ids).items():
            total[pair] += count * freq
    return total

def has_pair(ids: Chunk, a: int, b: int) -> bool:
    """判断一条序列里是否出现相邻对 (a, b)。"""
    for i in range(len(ids) - 1):
        if ids[i] == a and ids[i + 1] == b:
            return True
    return False


#worker：只处理一个块，返回这个块的 pre-token 计数。
def _count_chunk(args: tuple[str, int, int, tuple[str, ...]]) -> Counter[Chunk]:
    path, start, end, special_tokens = args
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    text = data.decode("utf-8", errors="ignore")
    if "\r" in text:                       # 和文本模式的通用换行保持一致
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return pretoken_freqs(text, special_tokens)


def count_pretokens_parallel(
    path: str,
    special_tokens: Sequence[str] = (),
    num_processes: int = 8,
) -> Counter[Chunk]:
    """按文档边界切块，多进程统计 pre-token 频次。"""
    with open(path, "rb") as f:
        # 块数取进程数的 3~4 倍：块大小不均时负载更均衡
        boundaries = find_chunk_boundaries(f, num_processes * 3, b"<|endoftext|>")

    spans = list(zip(boundaries[:-1], boundaries[1:]))
    jobs = [(str(path), start, end, tuple(special_tokens)) for start, end in spans]

    total: Counter[Chunk] = Counter()
    with mp.Pool(num_processes) as pool:
        for part in pool.imap_unordered(_count_chunk, jobs):
            total.update(part)           # Counter.update 按值相加
    return total



#做一轮合并：选最高频对 -> 分配新 id -> 重写全部 chunk
def train_one_merge(
    chunk_freqs: Counter[Chunk], vocab: dict[int, bytes], merges: list[BytePair], next_id: int
) -> tuple[Counter[Chunk], int]:
    pair_counts = count_all_pairs(chunk_freqs)
    best_pair, _ = max(
        pair_counts.items(),
        key=lambda kv: (kv[1], vocab[kv[0][0]], vocab[kv[0][1]]),
    )

    # 新词元 = 左右两个词元拼接；新 id 顺延
    new_id = next_id
    vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
    merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

    # 把所有 chunk 里的这个对替换掉，并重新聚合频次
    new_freqs: Counter[Chunk] = Counter()
    for ids, freq in chunk_freqs.items():
        new_freqs[merge(ids, best_pair, new_id)] += freq

    return new_freqs, new_id + 1



def iter_pairs(ids: Chunk):
    """遍历序列里的相邻对（允许重复，重复出现的对要按次数计）。"""
    for i in range(len(ids) - 1):
        yield (ids[i], ids[i + 1])


def train_bpe_from_counts(
    chunk_freqs: Counter[Chunk],
    vocab_size: int,
    special_tokens: Sequence[str] = (),
) -> tuple[dict[int, bytes], list[BytePair]]:
    """从 pre-token 计数出发训练 BPE。用 pair -> chunks 索引，避免每轮全表扫描。"""
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode()
    next_id = len(vocab)
    num_merges = vocab_size - next_id

    # ① 建索引：pair -> 包含它的 chunk 集合；同时得到全局 pair 计数
    pair_counts: Counter[IdPair] = Counter()
    pair_to_chunks: dict[IdPair, set[Chunk]] = {}
    for chunk, freq in chunk_freqs.items():
        for p in iter_pairs(chunk):
            pair_counts[p] += freq
            pair_to_chunks.setdefault(p, set()).add(chunk)

    merges: list[BytePair] = []
    for _ in range(num_merges):
        if not pair_counts:
            break

        best_pair, _ = max(
            pair_counts.items(),
            key=lambda kv: (kv[1], vocab[kv[0][0]], vocab[kv[0][1]]),
        )
        a, b = best_pair
        vocab[next_id] = vocab[a] + vocab[b]
        merges.append((vocab[a], vocab[b]))

        # ② 只处理“含这个 pair 的 chunk”
        targets = pair_to_chunks.pop(best_pair, set())
        for chunk in list(targets):
            freq = chunk_freqs.pop(chunk, None)
            if freq is None:          # 本轮前面已被合并掉（撞键）
                continue

            # ③ 把这个 chunk 的旧贡献从计数和索引里摘掉
            for p in iter_pairs(chunk):
                pair_counts[p] -= freq
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                s = pair_to_chunks.get(p)
                if s is not None:
                    s.discard(chunk)
                    if not s:
                        del pair_to_chunks[p]

            # ④ 合并，再把新 chunk 的贡献登记回去
            new_chunk = merge(chunk, best_pair, next_id)
            for p in iter_pairs(new_chunk):
                pair_counts[p] += freq
                pair_to_chunks.setdefault(p, set()).add(new_chunk)
            chunk_freqs[new_chunk] = chunk_freqs.get(new_chunk, 0) + freq

        next_id += 1

    return vocab, merges

def train_bpe(text: str, vocab_size: int, special_tokens=()):
    """给小语料/测试用：读文本 -> 计数 -> 训练。"""
    return train_bpe_from_counts(pretoken_freqs(text, special_tokens), vocab_size, special_tokens)



""" 训练 BPE,从文本中统计预分词频率，循环做合并，直到达到目标词表大小
def train_bpe(text: str, vocab_size: int, special_tokens: Sequence[str] = ()) -> tuple[dict[int, bytes], list[BytePair]]:
    # 初始词表：256 个字节值 + 特殊词元
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode()
    next_id = len(vocab)
    num_merges = vocab_size - next_id

    chunk_freqs = pretoken_freqs(text, special_tokens)

    # 只在开始时算一次全量 pair 计数，之后靠增量维护
    pair_counts: Counter[IdPair] = count_all_pairs(chunk_freqs)

    merges: list[BytePair] = []
    for _ in range(num_merges):
        if not pair_counts:
            break

        # 选最高频对：并列时比字节（不能用 id）
        best_pair, _ = max(
            pair_counts.items(),
            key=lambda kv: (kv[1], vocab[kv[0][0]], vocab[kv[0][1]]),
        )
        a, b = best_pair

        vocab[next_id] = vocab[a] + vocab[b]
        merges.append((vocab[a], vocab[b]))

        # 先收集受影响的 chunk：边遍历边删字典会报错
        affected = [chunk for chunk in chunk_freqs if has_pair(chunk, a, b)]

        for chunk in affected:
            freq = chunk_freqs.pop(chunk)          # 取出并移除旧键

            # 1) 把这个 chunk 旧序列贡献的 pair 计数减掉
            for pair, c in get_pairs(chunk).items():
                pair_counts[pair] -= c * freq

            # 2) 合并成新序列，再把它贡献的 pair 计数加回去
            new_chunk = merge(chunk, best_pair, next_id)
            for pair, c in get_pairs(new_chunk).items():
                pair_counts[pair] += c * freq

            # 3) 频次迁到新键；若与已有 chunk 撞键，Counter 自动累加
            chunk_freqs[new_chunk] += freq

        next_id += 1

    return vocab, merges
"""

if __name__ == "__main__":
    import pickle
    import time

    import numpy as np

    from cs336_basics.tokenizer import Tokenizer

    vocab, merges = pickle.load(open("data/tinystories_bpe_10k.pkl", "rb"))
    tok = Tokenizer(vocab, merges, ["<|endoftext|>"])

    for split in ("train", "valid"):
        src = f"data/TinyStoriesV2-GPT4-{split}.txt"
        with open(src, encoding="utf-8") as f:
            head = f.read(2000)
        assert tok.decode(tok.encode(head)) == head, "roundtrip 失败"

        t0 = time.time()
        with open(src, encoding="utf-8") as f:
            ids = np.fromiter(tok.encode_iterable(f), dtype=np.uint16)
        out = f"data/tinystories_{split}_ids.npy"
        np.save(out, ids)
        print(f"{split}: {len(ids):,} tokens | {time.time()-t0:.1f}s | saved {out}")
from __future__ import annotations

from collections.abc import Iterable, Iterator

import regex

# 讲义 2.4 节的 GPT-2 预分词模式（和训练时用的必须是同一个）
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PATTERN = regex.compile(PAT)


class Tokenizer:
    """字节级 BPE 分词器：编码、解码、流式编码，支持特殊词元。"""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []

        # bytes -> id：查特殊词元、查合并产物
        self.token_to_id = {tok: i for i, tok in vocab.items()}

        # 单字节的 byte 值 -> id。
        # 注意：不能假设 id == 字节值！GPT-2 的词表里 vocab[0] 是 b"!"，不是 b"\x00"。
        self.byte_ids = [0] * 256
        for i, tok in vocab.items():
            if len(tok) == 1:
                self.byte_ids[tok[0]] = i

        # (左 id, 右 id) -> 合并优先级；以及合并后得到的新 id
        self.rank: dict[tuple[int, int], int] = {}
        self.pair_to_id: dict[tuple[int, int], int] = {}
        for r, (a, b) in enumerate(merges):
            ia, ib = self.token_to_id[a], self.token_to_id[b]
            self.rank[(ia, ib)] = r
            self.pair_to_id[(ia, ib)] = self.token_to_id[a + b]

        # 特殊词元按长度降序，保证最长匹配（<|endoftext|><|endoftext|> 优先于 <|endoftext|>）
        self.specials = sorted(self.special_tokens, key=len, reverse=True)
        self.special_ids = {t: self.token_to_id[t.encode("utf-8")] for t in self.specials}
        self.special_re = (
            regex.compile("|".join(regex.escape(t) for t in self.specials))
            if self.specials
            else None
        )

    def encode(self, text: str) -> list[int]:
        """文本 -> id 列表。特殊词元整体映射成一个 id。"""
        if self.special_re is None:
            return self._encode_ordinary(text)

        ids: list[int] = []
        pos = 0
        for m in self.special_re.finditer(text):
            ids.extend(self._encode_ordinary(text[pos : m.start()]))  # 特殊词元之前的普通文本
            ids.append(self.special_ids[m.group(0)])                  # 特殊词元本身
            pos = m.end()
        ids.extend(self._encode_ordinary(text[pos:]))                 # 最后一段
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        """不含特殊词元的文本：预分词后逐片编码。"""
        ids: list[int] = []
        for m in PATTERN.finditer(text):
            ids.extend(self._encode_piece(m.group(0)))
        return ids

    def _encode_piece(self, piece: str) -> list[int]:
        """单个 pre-token：字节 id 序列 -> 反复应用优先级最高的合并。"""
        ids = [self.byte_ids[b] for b in piece.encode("utf-8")]
        while len(ids) >= 2:
            best_rank = None
            best_i = -1
            for i in range(len(ids) - 1):
                r = self.rank.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:          # 没有可合并的相邻对
                break
            pair = (ids[best_i], ids[best_i + 1])
            ids[best_i : best_i + 2] = [self.pair_to_id[pair]]
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """id 列表 -> 文本。"""
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """逐行编码，内存只和单行长度有关（给大文件用）。"""
        for line in iterable:
            yield from self.encode(line)
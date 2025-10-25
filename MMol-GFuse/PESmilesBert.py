import collections
import os
import codecs
from typing import List, Optional
from transformers import PreTrainedTokenizer
from SmilesPE.tokenizer import SPE_Tokenizer, atomwise_tokenizer

__all__ = ['load_vocab', 'SMILES_SPE_Tokenizer']


def load_vocab(vocab_file):
    """加载词汇文件，将每一行作为一个 token"""
    vocab = collections.OrderedDict()
    with open(vocab_file, "r", encoding="utf-8") as reader:
        tokens = reader.readlines()
    for index, token in enumerate(tokens):
        token = token.rstrip("\n")
        vocab[token] = index
    return vocab


class SMILES_SPE_Tokenizer(PreTrainedTokenizer):
    r"""
    构造 SMILES 分词器。基于 SMILES Pair Encoding（SPE）。

    参数:
        vocab_file (str): 包含词汇的文件路径。
        spe_file (str): 包含训练好的 SPE 词汇的文件路径。
        unk_token (str): 未知 token，默认 "[UNK]"。
        sep_token (str): 分隔符 token，默认 "[SEP]"。
        pad_token (str): 填充 token，默认 "[PAD]"。
        cls_token (str): 分类 token，默认 "[CLS]"。
        mask_token (str): Mask token，默认 "[MASK]"。
    """

    def __init__(
            self,
            vocab_file,
            spe_file,
            unk_token="[UNK]",
            sep_token="[SEP]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            mask_token="[MASK]",
            **kwargs
    ):
        if not os.path.isfile(vocab_file):
            raise ValueError(f"找不到词汇文件：{vocab_file}")
        if not os.path.isfile(spe_file):
            raise ValueError(f"找不到 SPE 词汇文件：{spe_file}")
        self.vocab = load_vocab(vocab_file)
        self.spe_vocab = codecs.open(spe_file, "r", encoding="utf-8")
        self.ids_to_tokens = collections.OrderedDict([(ids, tok) for tok, ids in self.vocab.items()])
        self.spe_tokenizer = SPE_Tokenizer(self.spe_vocab)
        super().__init__(
            unk_token=unk_token,
            sep_token=sep_token,
            pad_token=pad_token,
            cls_token=cls_token,
            mask_token=mask_token,
            **kwargs
        )

    @property
    def vocab_size(self):
        return len(self.vocab)

    def get_vocab(self):
        return dict(self.vocab, **self.added_tokens_encoder)

    def _tokenize(self, text):
        # 结合原子级分词与 SPE 分词
        return atomwise_tokenizer(text) + self.spe_tokenizer.tokenize(text).split(' ')

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, self.vocab.get(self.unk_token))

    def _convert_id_to_token(self, index):
        return self.ids_to_tokens.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens):
        out_string = " ".join(tokens).replace(" ##", "").strip()
        return out_string

    def build_inputs_with_special_tokens(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None
    ) -> List[int]:
        if token_ids_1 is None:
            return [self.cls_token_id] + token_ids_0 + [self.sep_token_id]
        cls = [self.cls_token_id]
        sep = [self.sep_token_id]
        return cls + token_ids_0 + sep + token_ids_1 + sep

    def get_special_tokens_mask(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None,
            already_has_special_tokens: bool = False
    ) -> List[int]:
        if already_has_special_tokens:
            if token_ids_1 is not None:
                raise ValueError("已含特殊 token，不应提供第二序列。")
            return list(map(lambda x: 1 if x in [self.sep_token_id, self.cls_token_id] else 0, token_ids_0))
        if token_ids_1 is not None:
            return [1] + ([0] * len(token_ids_0)) + [1] + ([0] * len(token_ids_1)) + [1]
        return [1] + ([0] * len(token_ids_0)) + [1]

    def create_token_type_ids_from_sequences(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None
    ) -> List[int]:
        sep = [self.sep_token_id]
        cls = [self.cls_token_id]
        if token_ids_1 is None:
            return len(cls + token_ids_0 + sep) * [0]
        return len(cls + token_ids_0 + sep) * [0] + len(token_ids_1 + sep) * [1]

    def save_vocabulary(self, vocab_path, filename_prefix=None):
        if filename_prefix is not None:
            vocab_file = os.path.join(vocab_path, f"{filename_prefix}-vocab.txt")
        else:
            vocab_file = os.path.join(vocab_path, "vocab.txt")

        with open(vocab_file, "w", encoding="utf-8") as writer:
            for token, token_index in sorted(self.vocab.items(), key=lambda kv: kv[1]):
                writer.write(token + "\n")

        return (vocab_file,)


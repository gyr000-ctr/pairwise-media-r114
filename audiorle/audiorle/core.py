"""audiorle —— 游程编码（Run-Length Encoding）+ 规范 Huffman 变长前缀码。

编码模型
--------
1. 相邻且**完全相等**的样本合并为一个游程 ``(value, run_length)``；
2. 相同取值的样本归入同一个值字典（按首次出现顺序编号），值以 IEEE-754
   双精度原始位（大端 8 字节）随流存储，因此任意有限 float 都能逐位还原；
3. **游程长度**是本模块的核心编码对象：对“不同游程长度值”的出现频次构造
   规范 Huffman 码（变长、前缀无歧义），码表（长度符号 + 码长）随流写入；
   值编号同样用规范 Huffman 码；当值字典过大（> ``_MAX_HUFFMAN_ALPHABET``）
   时值编号改用定宽二进制编号，避免构造百万符号 Huffman 树；
4. 解码端只依赖流内码表重建同一套规范码，无需任何外部状态，因此
   ``AudioRle()`` 新实例即可解码任意本实现产生的码流。

比特流布局（字节对齐头部，令牌 MSB-first 打包）
----------------------------------------------
::

    magic(2 = b"RL") | version(1 = 1)
    | n_samples(varint) | n_runs(varint) | n_values(varint)
    | value_table: n_values * 8 bytes (big-endian float64)
    | value_mode(1):
          0 -> Huffman 值码: n_values 个码长字节
          1 -> 定宽值编号:  1 个宽度字节
    | n_run_symbols(varint)
    | 每个游程长度符号: symbol(varint, 即真实游程长度) + code_len(1 byte)
    | 令牌比特流: 每个游程依次写 “值编号码” + “游程长度码”
    | 末尾不足 8 位的部分补 0

所有非法输入 / 截断 / 码表违例 / 越界都会抛出 :class:`RleError`
（它是 ``ValueError`` 子类），调用方既可以按具体类型区分，也可以只捕
``ValueError``。仅使用 Python 标准库。
"""

from __future__ import annotations

import heapq
import math
import struct

__all__ = [
    "AudioRle",
    "RleError",
    "InvalidSamplesError",
    "InvalidBitstreamError",
]

#: 流魔数（"RL"）。
MAGIC = b"\x52\x4c"
#: 流格式版本。
VERSION = 1
#: 解码器接受的最大 Huffman 码长（头部码长仅 1 字节；超长表一律按非法流拒绝，
#: 同时把逐位解码限制在两级查找表可覆盖的范围内）。
MAX_CODE_BITS = 24
#: 一级解码表覆盖的比特数；更长的码走二级表。
PRIMARY_BITS = 8
#: 值字典超过该规模时，值编号改用定宽编码。
MAX_HUFFMAN_ALPHABET = 4096
#: 解码端允许的样本总数上限，防止伪造头部触发超大分配。
MAX_SAMPLES = 1 << 30
#: 双精度大端打包器。
_FLOAT_BE = struct.Struct(">d")


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------
class RleError(ValueError):
    """audiorle 所有可预期错误的基类（同时是 ``ValueError``）。"""


class InvalidSamplesError(RleError):
    """编码输入的样本序列非法（空序列、NaN/Inf、不可转换为数值等）。"""


class InvalidBitstreamError(RleError):
    """码流非法或被截断（魔数/版本错误、码表不满足前缀约束、令牌越界、
    填充位非零、尾部多余数据等）。"""


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------
def _validated_samples(samples):
    """把输入转换为 ``list[float]``，并拒绝空序列与非有限值。"""
    if samples is None:
        raise InvalidSamplesError("samples must be a non-empty sequence of real numbers")
    try:
        values = [float(v) for v in samples]
    except (TypeError, ValueError) as exc:
        raise InvalidSamplesError(
            "samples must be a non-empty sequence of real numbers"
        ) from exc
    if not values:
        raise InvalidSamplesError("cannot encode an empty sample sequence")
    if not all(math.isfinite(v) for v in values):
        raise InvalidSamplesError("samples must all be finite (no NaN or Inf)")
    return values


# ---------------------------------------------------------------------------
# Varint（无符号 LEB128 风格，大端分组）
# ---------------------------------------------------------------------------
def _write_varint(out, value):
    if value < 0:
        raise InvalidBitstreamError("varint value must be non-negative")
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


class _ByteReader:
    """字节级顺序读取器，所有越界都转为 :class:`InvalidBitstreamError`。"""

    __slots__ = ("data", "pos")

    def __init__(self, data, pos=0):
        self.data = data
        self.pos = pos

    def read_byte(self):
        if self.pos >= len(self.data):
            raise InvalidBitstreamError("truncated bitstream: unexpected end of header")
        byte = self.data[self.pos]
        self.pos += 1
        return byte

    def read_bytes(self, count):
        end = self.pos + count
        if count < 0 or end > len(self.data):
            raise InvalidBitstreamError("truncated bitstream: unexpected end of header")
        chunk = self.data[self.pos:end]
        self.pos = end
        return chunk

    def read_varint(self):
        result = 0
        shift = 0
        while True:
            byte = self.read_byte()
            result |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return result
            shift += 7
            if shift > 63:
                raise InvalidBitstreamError("invalid bitstream: varint too long")


# ---------------------------------------------------------------------------
# Huffman 码长 / 规范码 / Kraft 校验
# ---------------------------------------------------------------------------
def _huffman_lengths(freqs):
    """由符号频次返回 Huffman 码长列表（与 ``freqs`` 同序）。

    单符号约定码长为 0（唯一符号无需比特即可确定，由流内符号值本身携带
    信息）。权重相同时用节点编号打破平局，保证输出确定。普通 Huffman 若
    产生超过 :data:`MAX_CODE_BITS` 的码长，则回退到 package-merge 生成
    长度受限码。
    """
    n = len(freqs)
    if n == 0:
        return []
    if n == 1:
        return [0]

    children_left = [-1] * n
    children_right = [-1] * n
    # (weight, tie_tag, node_id, root_ref)；node_id 对叶子为 0..n-1。
    heap = [(freqs[i], 0, i) for i in range(n)]
    heapq.heapify(heap)
    total_weight = list(freqs)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        node = len(total_weight)
        children_left.append(a)
        children_right.append(b)
        total_weight.append(f1 + f2)
        heapq.heappush(heap, (f1 + f2, 1, node))

    root = heap[0][2]
    depths = [0] * n
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if node < n:
            depths[node] = depth if depth > 0 else 1
        else:
            stack.append((children_left[node], depth + 1))
            stack.append((children_right[node], depth + 1))

    if max(depths) > MAX_CODE_BITS:
        depths = _package_merge(freqs, MAX_CODE_BITS)
    return depths


def _package_merge(freqs, limit):
    """Package-merge 长度受限 Huffman：返回每个符号的码长（``<= limit``）。

    只保留对子节点的引用，最后展开选中的包计数，避免每层复制叶子列表。
    """
    n = len(freqs)
    if n > (1 << limit):
        raise InvalidBitstreamError("code table too large for the code-length limit")
    order = sorted(range(n), key=lambda i: (freqs[i], i))
    weight = [freqs[i] for i in order]
    left = [-1] * n
    right = [-1] * n

    # 初始“硬币”：每个叶子一枚（节点 id < n）。
    coins = [(weight[i], 1, i) for i in range(n)]
    for _ in range(limit - 1):
        packages = []
        for k in range(0, len(coins) - 1, 2):
            w = coins[k][0] + coins[k + 1][0]
            node = len(weight)
            weight.append(w)
            left.append(coins[k][2])
            right.append(coins[k + 1][2])
            packages.append((w, len(packages) + 1, node))
        coins = sorted(
            [(weight[i], 1, i) for i in range(n)] + packages,
            key=lambda item: item[0],
        )
        # 标准 package-merge：每层只保留最便宜的 2n-2 枚硬币。
        coins = coins[: 2 * n - 2]

    selected = [0] * n
    stack = [node for _, _, node in coins]
    while stack:
        node = stack.pop()
        if node < n:
            selected[node] += 1
        else:
            stack.append(left[node])
            stack.append(right[node])

    depths = [0] * n
    for position, symbol in enumerate(order):
        depths[symbol] = selected[position]
    if any(d <= 0 or d > limit for d in depths):
        raise InvalidBitstreamError("package-merge produced invalid code lengths")
    return depths


def _canonical_codes(lengths):
    """由码长生成规范前缀码，返回与下标同序的 ``[(code_int, length), ...]``。"""
    count = len(lengths)
    if count == 0:
        return []
    order = sorted(range(count), key=lambda i: (lengths[i], i))
    codes = [None] * count
    code = 0
    prev = 0
    for i in order:
        length = lengths[i]
        if length < 0:
            raise InvalidBitstreamError("code length must be non-negative")
        if length == 0 and count > 1:
            raise InvalidBitstreamError(
                "only a single-symbol table may use a zero-length code"
            )
        code <<= length - prev
        codes[i] = (code, length)
        code += 1
        prev = length
    return codes


def _kraft_ok(lengths):
    """Kraft 不等式校验（允许不完整码；单个 0 长码合法）。"""
    if not lengths:
        return False
    if len(lengths) == 1:
        return lengths[0] >= 0
    max_len = max(lengths)
    if max_len <= 0:
        return False
    total = 0
    for length in lengths:
        if length <= 0:
            return False
        total += 1 << (max_len - length)
    return total <= (1 << max_len)


def _code_strings(lengths):
    """把码长表转成 ``['010', ...]`` 形式的规范码字符串（0 长码为 ``''``）。"""
    return [
        "" if length == 0 else format(code, "0{}b".format(length))
        for code, length in _canonical_codes(lengths)
    ]


# ---------------------------------------------------------------------------
# 比特读写
# ---------------------------------------------------------------------------
class BitPacker:
    """MSB-first 按位累积，输出到字节列表（每个元素 0..255）。"""

    __slots__ = ("out", "acc", "nbits")

    def __init__(self, out):
        self.out = out
        self.acc = 0
        self.nbits = 0

    def write(self, code, length):
        if length == 0:
            return
        nbits = self.nbits + length
        acc = (self.acc << length) | code
        if nbits < 8:
            self.acc = acc
            self.nbits = nbits
            return
        out = self.out
        shift = nbits - 8
        out.append((acc >> shift) & 0xFF)
        while shift >= 8:
            shift -= 8
            out.append((acc >> shift) & 0xFF)
        self.acc = acc & ((1 << shift) - 1) if shift else 0
        self.nbits = shift

    def flush(self):
        if self.nbits:
            self.out.append((self.acc << (8 - self.nbits)) & 0xFF)
            self.acc = 0
            self.nbits = 0


class BitReader:
    """MSB-first 比特读取器。

    ``buf`` 末尾补若干 0 字节，使一次 4 字节窗口直查不会越界；有效长度由
    ``nbits`` 记录，真正消费码字前做越界检查。
    """

    __slots__ = ("raw", "buf", "nbits", "pos")

    def __init__(self, data, pos=0):
        self.raw = data
        self.buf = data + b"\x00" * 8
        self.nbits = len(data) * 8
        self.pos = pos

    def window32(self):
        pos = self.pos
        byte = pos >> 3
        offset = pos & 7
        data = self.buf
        window = (
            (data[byte] << 24)
            | (data[byte + 1] << 16)
            | (data[byte + 2] << 8)
            | data[byte + 3]
        )
        return window, offset

    def read_bits(self, count):
        """读取并前进 ``count`` 个比特（定宽编号路径）。"""
        if count == 0:
            return 0
        pos = self.pos
        if pos + count > self.nbits:
            raise InvalidBitstreamError(
                "truncated bitstream: unexpected end of token data"
            )
        byte = pos >> 3
        offset = pos & 7
        data = self.buf
        if count <= 24:
            window = (
                (data[byte] << 24)
                | (data[byte + 1] << 16)
                | (data[byte + 2] << 8)
                | data[byte + 3]
            )
            value = (window >> (32 - offset - count)) & ((1 << count) - 1)
        else:
            need = (offset + count + 7) >> 3
            window = int.from_bytes(data[byte:byte + need], "big")
            value = (window >> (need * 8 - offset - count)) & ((1 << count) - 1)
        self.pos = pos + count
        return value


class HuffmanDecoder:
    """规范 Huffman 解码器（一级 8 位查找表 + 按前缀分组的二级表）。"""

    __slots__ = ("primary", "secondary", "primary_bits", "single")

    def __init__(self, lengths):
        if not lengths:
            raise InvalidBitstreamError("invalid bitstream: empty code table")
        max_len = max(lengths)
        if max_len > MAX_CODE_BITS:
            raise InvalidBitstreamError(
                "invalid bitstream: code length exceeds decoder limit"
            )
        self.single = max_len == 0
        if self.single:
            # 单符号表：唯一符号永远是下标 0，不消耗比特。
            self.primary_bits = 0
            self.primary = []
            self.secondary = []
            return

        primary_bits = min(max_len, PRIMARY_BITS)
        self.primary_bits = primary_bits
        primary = [0] * (1 << primary_bits)
        secondary = []
        codes = _canonical_codes(lengths)

        long_groups = {}
        for symbol, (code, length) in enumerate(codes):
            if length <= primary_bits:
                start = code << (primary_bits - length)
                entry = (symbol + 1) << 8 | length
                fill_count = 1 << (primary_bits - length)
                for fill in range(fill_count):
                    primary[start + fill] = entry
            else:
                prefix = code >> (length - primary_bits)
                long_groups.setdefault(prefix, []).append((symbol, code, length))

        for prefix, entries in long_groups.items():
            sub_bits = max(length for _, _, length in entries) - primary_bits
            if sub_bits > MAX_CODE_BITS - primary_bits:
                raise InvalidBitstreamError(
                    "invalid bitstream: code length exceeds decoder limit"
                )
            sub = [0] * (1 << sub_bits)
            sub_mask = (1 << sub_bits) - 1
            for symbol, code, length in entries:
                rest_bits = length - primary_bits
                rest_code = code & ((1 << rest_bits) - 1)
                start = rest_code << (sub_bits - rest_bits)
                entry = (symbol + 1) << 8 | rest_bits
                for fill in range(1 << (sub_bits - rest_bits)):
                    sub[start + fill] = entry
            secondary.append((sub_bits, sub, sub_mask))
            primary[prefix] = -len(secondary)

        self.primary = primary
        self.secondary = secondary

    def read(self, reader):
        if self.single:
            return 0
        pos = reader.pos
        window, offset = reader.window32()
        pb = self.primary_bits
        index = (window >> (32 - offset - pb)) & ((1 << pb) - 1)
        entry = self.primary[index]

        if entry > 0:
            length = entry & 0xFF
            end = pos + length
            if end > reader.nbits:
                raise InvalidBitstreamError(
                    "truncated bitstream: unexpected end of token data"
                )
            reader.pos = end
            return (entry >> 8) - 1

        if entry == 0:
            raise InvalidBitstreamError("invalid bitstream: unknown Huffman code")

        sub_bits, sub, sub_mask = self.secondary[-entry - 1]
        shift = 32 - offset - pb - sub_bits
        if shift < 0:  # 理论上受 MAX_CODE_BITS 约束不会发生
            raise InvalidBitstreamError("invalid bitstream: inconsistent code table")
        sub_entry = sub[(window >> shift) & sub_mask]
        if not sub_entry:
            raise InvalidBitstreamError("invalid bitstream: unknown Huffman code")
        length = pb + (sub_entry & 0xFF)
        end = pos + length
        if end > reader.nbits:
            raise InvalidBitstreamError(
                "truncated bitstream: unexpected end of token data"
            )
        reader.pos = end
        return (sub_entry >> 8) - 1


# ---------------------------------------------------------------------------
# 游程切分
# ---------------------------------------------------------------------------
def _encode_runs(values):
    """把样本切分为游程并建立值字典。

    返回 ``(value_list, run_value_index, run_length)``；
    ``run_value_index`` 与 ``run_length`` 等长且按游程顺序排列。
    """
    value_index = {}
    value_list = []
    run_values = []
    run_lengths = []

    prev = values[0]
    value_index[prev] = 0
    value_list.append(prev)
    current_index = 0
    count = 1
    get_index = value_index.get
    add_value = value_list.append

    for value in values[1:]:
        if value == prev:
            count += 1
            continue
        run_values.append(current_index)
        run_lengths.append(count)
        prev = value
        index = get_index(value)
        if index is None:
            index = len(value_list)
            value_index[value] = index
            add_value(value)
        current_index = index
        count = 1

    run_values.append(current_index)
    run_lengths.append(count)
    return value_list, run_values, run_lengths


def _check_token_tail(bit_reader):
    """令牌流结束后的严格收尾：剩余不足 8 位且必须全为 0 填充。"""
    remaining = bit_reader.nbits - bit_reader.pos
    if remaining < 0:
        raise InvalidBitstreamError("invalid bitstream: bit position out of range")
    if remaining >= 8:
        raise InvalidBitstreamError("invalid bitstream: trailing data after tokens")
    if remaining and (bit_reader.raw[-1] & ((1 << remaining) - 1)) != 0:
        raise InvalidBitstreamError("invalid bitstream: non-zero padding bits")


def _decode_tokens(reader, n_samples, n_runs, value_list, value_decoder,
                   value_width, run_symbols, run_decoder):
    """解码令牌流：每个游程为“值编号 + 游程长度符号”。"""
    bit_reader = BitReader(reader.data, reader.pos * 8)
    n_values = len(value_list)
    result = []
    append_sample = result.append

    # 快路径：所有游程长度均为 1（n_runs == n_samples 且游程表是唯一的
    # 0 长码符号 [1]）。此时每个令牌只含一个值编号，省掉逐令牌的游程码
    # 解码与长度展开——对“逐样本都变化”的百万样本信号是主要热路径。
    if (n_runs == n_samples and run_decoder.single
            and len(run_symbols) == 1 and run_symbols[0] == 1):
        if value_decoder is not None:
            read_value = value_decoder.read
            for _ in range(n_samples):
                value_index = read_value(bit_reader)
                if value_index < 0 or value_index >= n_values:
                    raise InvalidBitstreamError(
                        "invalid bitstream: value index out of range")
                append_sample(value_list[value_index])
        else:
            read_bits = bit_reader.read_bits
            width = value_width
            for _ in range(n_samples):
                value_index = read_bits(width)
                if value_index >= n_values:
                    raise InvalidBitstreamError(
                        "invalid bitstream: value index out of range")
                append_sample(value_list[value_index])
        _check_token_tail(bit_reader)
        return result

    read_value = None if value_decoder is None else value_decoder.read
    read_run = run_decoder.read
    n_run_symbols = len(run_symbols)
    extend_samples = result.extend
    total = 0
    run_count = 0

    while total < n_samples:
        if read_value is not None:
            value_index = read_value(bit_reader)
        else:
            value_index = bit_reader.read_bits(value_width)
        if value_index < 0 or value_index >= n_values:
            raise InvalidBitstreamError("invalid bitstream: value index out of range")

        run_id = read_run(bit_reader)
        if run_id < 0 or run_id >= n_run_symbols:
            raise InvalidBitstreamError("invalid bitstream: run-length symbol out of range")
        run_length = run_symbols[run_id]
        if run_length <= 0 or total + run_length > n_samples:
            raise InvalidBitstreamError("invalid bitstream: run length out of range")

        value = value_list[value_index]
        if run_length == 1:
            append_sample(value)
        else:
            extend_samples([value] * run_length)
        total += run_length
        run_count += 1

    if run_count != n_runs:
        raise InvalidBitstreamError("invalid bitstream: run count mismatch")

    _check_token_tail(bit_reader)
    return result


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class AudioRle:
    """游程编码器 / 解码器。

    实例保存最近一次编码（或解码）所用的**游程长度码表**，供
    :meth:`table` 与 :meth:`prefix_free` 检查；实例本身不持有样本数据。
    编码输出为 ``list[int]``（每个元素 0..255 的字节流），可直接传给
    :meth:`decode`，也可由全新的 ``AudioRle`` 实例解码（码表随流存储）。
    """

    def __init__(self):
        self._n_samples = 0
        #: ``[(symbol_length, code_int, code_len), ...]``（游程长度码表）
        self._run_table = []
        #: ``[(value_index, code_int, code_len), ...]``（值编号码表，诊断用）
        self._value_table = []

    # -- 编码 -------------------------------------------------------------
    def encode(self, samples):
        """把样本序列编码为字节列表（元素为 0..255）。"""
        out, _n = self._encode(samples)
        return list(out)

    def _encode(self, samples):
        values = _validated_samples(samples)
        n_samples = len(values)

        value_list, run_value_index, run_lengths = _encode_runs(values)
        n_values = len(value_list)
        n_runs = len(run_lengths)

        # 值编号频次（按值字典下标）。
        value_freqs = [0] * n_values
        for index in run_value_index:
            value_freqs[index] += 1

        # 游程长度符号表：不同的真实长度值，按值排序以保证确定性。
        run_symbols = sorted(set(run_lengths))
        run_id_of = {symbol: i for i, symbol in enumerate(run_symbols)}
        run_ids = [run_id_of[length] for length in run_lengths]
        run_freqs = [0] * len(run_symbols)
        for run_id in run_ids:
            run_freqs[run_id] += 1

        # 值编码方式。
        if n_values <= MAX_HUFFMAN_ALPHABET:
            value_width = 0
            value_lengths = _huffman_lengths(value_freqs)
            value_codes = _canonical_codes(value_lengths)
        else:
            value_width = max(1, (n_values - 1).bit_length())
            value_lengths = None
            value_codes = [(index, value_width) for index in range(n_values)]

        run_length_code_lengths = _huffman_lengths(run_freqs)
        run_codes = _canonical_codes(run_length_code_lengths)

        # -- 头部（全部字节对齐） --
        out = bytearray(MAGIC)
        out.append(VERSION)
        _write_varint(out, n_samples)
        _write_varint(out, n_runs)
        _write_varint(out, n_values)
        try:
            out += struct.pack(">%dd" % n_values, *value_list)
        except (struct.error, TypeError) as exc:
            raise InvalidSamplesError("failed to pack sample values") from exc

        if value_width:
            out.append(1)
            out.append(value_width)
        else:
            out.append(0)
            for length in value_lengths:
                out.append(length)

        _write_varint(out, len(run_symbols))
        for symbol, length in zip(run_symbols, run_length_code_lengths):
            _write_varint(out, symbol)
            out.append(length)

        # -- 令牌比特流（先值编号码，再游程长度码） --
        packer = BitPacker(out)
        pack_write = packer.write
        for value_index, run_id in zip(run_value_index, run_ids):
            code, length = value_codes[value_index]
            pack_write(code, length)
            code, length = run_codes[run_id]
            if length:  # 单符号游程表的 0 长码无需输出任何比特
                pack_write(code, length)
        packer.flush()

        # 记录码表状态（供 table()/prefix_free()）。
        self._n_samples = n_samples
        self._run_table = [
            (symbol, code, length)
            for symbol, (code, length) in zip(run_symbols, run_codes)
        ]
        self._value_table = [
            (index, code, length)
            for index, (code, length) in enumerate(value_codes)
        ]
        return out, n_samples

    # -- 解码 -------------------------------------------------------------
    def decode(self, bits):
        """从 :meth:`encode` 产出的字节列表还原样本（逐位一致）。"""
        data = self._coerce_stream(bits)
        reader = _ByteReader(data)

        if reader.read_bytes(2) != MAGIC:
            raise InvalidBitstreamError("invalid bitstream: bad magic")
        version = reader.read_byte()
        if version != VERSION:
            raise InvalidBitstreamError(
                "invalid bitstream: unsupported version %r" % version
            )

        n_samples = reader.read_varint()
        if n_samples <= 0 or n_samples > MAX_SAMPLES:
            raise InvalidBitstreamError("invalid bitstream: sample count out of range")
        n_runs = reader.read_varint()
        if n_runs <= 0 or n_runs > n_samples:
            raise InvalidBitstreamError("invalid bitstream: run count out of range")
        n_values = reader.read_varint()
        if n_values <= 0 or n_values > n_samples:
            raise InvalidBitstreamError("invalid bitstream: value table size out of range")

        raw_values = reader.read_bytes(n_values * 8)
        try:
            value_list = struct.unpack(">%dd" % n_values, raw_values)
        except struct.error as exc:
            raise InvalidBitstreamError("invalid bitstream: bad value table") from exc
        if not all(math.isfinite(v) for v in value_list):
            raise InvalidBitstreamError("invalid bitstream: non-finite value in table")

        value_mode = reader.read_byte()
        if value_mode == 0:
            value_lengths = list(reader.read_bytes(n_values))
            if not _kraft_ok(value_lengths):
                raise InvalidBitstreamError("invalid bitstream: malformed value code lengths")
            value_decoder = HuffmanDecoder(value_lengths)
            value_width = 0
        elif value_mode == 1:
            value_width = reader.read_byte()
            if value_width < 1 or value_width > 64:
                raise InvalidBitstreamError("invalid bitstream: invalid fixed value width")
            if n_values > (1 << value_width):
                raise InvalidBitstreamError("invalid bitstream: value width too small")
            value_lengths = None
            value_decoder = None
        else:
            raise InvalidBitstreamError("invalid bitstream: unknown value coding mode")

        n_run_symbols = reader.read_varint()
        if n_run_symbols <= 0 or n_run_symbols > n_runs:
            raise InvalidBitstreamError("invalid bitstream: run-length table size out of range")
        run_symbols = []
        run_code_lengths = []
        for _ in range(n_run_symbols):
            symbol = reader.read_varint()
            length = reader.read_byte()
            if symbol < 1 or symbol > n_samples:
                raise InvalidBitstreamError("invalid bitstream: run-length symbol out of range")
            run_symbols.append(symbol)
            run_code_lengths.append(length)
        if len(set(run_symbols)) != len(run_symbols):
            raise InvalidBitstreamError("invalid bitstream: duplicate run-length symbol")
        if not _kraft_ok(run_code_lengths):
            raise InvalidBitstreamError("invalid bitstream: malformed run-length code lengths")
        run_decoder = HuffmanDecoder(run_code_lengths)

        # 恢复码表状态，使新实例解码后 table()/prefix_free() 与编码器一致。
        self._n_samples = n_samples
        self._run_table = [
            (symbol, code, length)
            for symbol, (code, length)
            in zip(run_symbols, _canonical_codes(run_code_lengths))
        ]
        if value_lengths is not None:
            self._value_table = [
                (index, code, length)
                for index, (code, length)
                in enumerate(_canonical_codes(value_lengths))
            ]
        else:
            self._value_table = [
                (index, index + 0, value_width) for index in range(n_values)
            ]

        return _decode_tokens(
            reader, n_samples, n_runs, value_list, value_decoder,
            value_width, run_symbols, run_decoder,
        )

    # -- 输入归一化 -------------------------------------------------------
    @staticmethod
    def _looks_like_stream(data):
        """``data`` 的头部是否像本实现的码流（魔数 + 当前版本）。"""
        return len(data) >= 3 and data[0:2] == MAGIC and data[2] == VERSION

    @staticmethod
    def _pack_bit_items(items):
        """把纯 0/1 序列按 MSB-first 打包成字节。"""
        packed = bytearray((len(items) + 7) >> 3)
        acc = 0
        nbits = 0
        index = 0
        for bit in items:
            acc = (acc << 1) | bit
            nbits += 1
            if nbits == 8:
                packed[index] = acc
                index += 1
                acc = 0
                nbits = 0
        if nbits:
            packed[index] = (acc << (8 - nbits)) & 0xFF
        return bytes(packed)

    @staticmethod
    def _coerce_stream(bits):
        """把 decode 入参归一化为 ``bytes``。

        接受：``list[int]``（0..255 字节列表，encode 的产物，百万样本时
        可达千万级元素，因此优先走 C 级 ``bytes(list)`` 转换）、
        ``bytes``/``bytearray``/``memoryview``；额外兼容纯 0/1 的“逐比特
        列表”（按 MSB-first 重新打包）。空输入与非法元素抛
        :class:`InvalidBitstreamError`（``ValueError`` 子类）。
        """
        if bits is None:
            raise InvalidBitstreamError("invalid bitstream: empty input")
        if isinstance(bits, (bytes, bytearray, memoryview)):
            data = bytes(bits)
            if not data:
                raise InvalidBitstreamError("invalid bitstream: empty input")
            return data
        if isinstance(bits, (str, int, float)):
            raise InvalidBitstreamError("invalid bitstream: expected a byte sequence")

        # 快路径：list/tuple/生成器等可直接被 bytes() 以 C 速度转换并校验
        # （元素必须是 0..255 的 int）。
        try:
            data = bytes(bits)
        except (TypeError, ValueError):
            data = None

        if data is not None:
            if not data:
                raise InvalidBitstreamError("invalid bitstream: empty input")
            if AudioRle._looks_like_stream(data):
                return data
            # 不是本格式头部：可能是纯 0/1 逐比特列表，重打包后再解析；
            # 否则原样交给解析器报 bad magic / 截断等错误。
            try:
                items = list(bits)
            except TypeError as exc:
                raise InvalidBitstreamError(
                    "invalid bitstream: expected a byte sequence"
                ) from exc
            if items and all(
                isinstance(x, int) and not isinstance(x, bool) and x in (0, 1)
                for x in items
            ):
                return AudioRle._pack_bit_items(items)
            return data

        # bytes() 失败（含非 int / 越界元素 / 不可迭代）：逐项检查以抛出
        # 可区分的 InvalidBitstreamError，而不是让 TypeError/ValueError 逃逸。
        try:
            items = list(bits)
        except TypeError as exc:
            raise InvalidBitstreamError(
                "invalid bitstream: expected a byte sequence"
            ) from exc
        if not items:
            raise InvalidBitstreamError("invalid bitstream: empty input")
        if all(
            isinstance(x, int) and not isinstance(x, bool) and x in (0, 1)
            for x in items
        ):
            return AudioRle._pack_bit_items(items)
        for item in items:
            if isinstance(item, bool) or not isinstance(item, int):
                raise InvalidBitstreamError(
                    "invalid bitstream: each byte must be an int in 0..255"
                )
            if item < 0 or item > 255:
                raise InvalidBitstreamError(
                    "invalid bitstream: byte value out of range (0..255)"
                )
        return bytes(items)

    # -- 查询 -------------------------------------------------------------
    def table(self):
        """最近一次编/解码所用的游程长度码表。

        返回 ``[(run_length_symbol, code_string), ...]``，按游程长度符号
        升序；``code_string`` 是该符号的规范前缀码（'0'/'1' 字符串，
        单符号表的 0 长码为空串 ``''``）。码表随流存储，解码后同样可取。
        """
        return [
            (symbol, "" if length == 0 else format(code, "0{}b".format(length)))
            for symbol, code, length in self._run_table
        ]

    def value_table(self):
        """值编号码表 ``[(value_index, code_string), ...]``（诊断/扩展用）。"""
        return [
            (index, "" if length == 0 else format(code, "0{}b".format(length)))
            for index, code, length in self._value_table
        ]

    def prefix_free(self):
        """当前游程长度码表是否满足前缀无歧义。

        同时检查：码串互异、字典序相邻码不构成前缀、以及 Kraft 不等式
        ``Σ 2^{-l_i} ≤ 1``。空表 / 单 0 长码视为合法。
        """
        entries = self._run_table
        if not entries:
            return True
        if any(length < 0 for _, _, length in entries):
            return False
        if len(entries) == 1:
            return entries[0][2] >= 0  # 单符号（含 0 长码）天然无前缀冲突
        if any(length <= 0 for _, _, length in entries):
            return False
        codes = [
            format(code, "0{}b".format(length))
            for _, code, length in entries
        ]
        if len(set(codes)) != len(codes):
            return False
        ordered = sorted(codes)
        for first, second in zip(ordered, ordered[1:]):
            if second.startswith(first):
                return False
        lengths = [length for _, _, length in entries]
        max_len = max(lengths)
        total = 0
        for length in lengths:
            total += 1 << (max_len - length)
        return total <= (1 << max_len)

    def ratio(self, samples):
        """压缩率 = 编码后字节数 / 逐样本 float64 原始存储字节数（``n*8``）。

        小于 1 表示比逐样本双精度存储更省；全零等高度可压缩输入远小于 1。
        """
        data, n_samples = self._encode(samples)
        return len(data) / (n_samples * 8.0)

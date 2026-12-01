"""audiobandsplit 核心 API（初始未实现，仅标准库）。"""


class BandSplit:
    def __init__(self, taps, levels):
        """构造"""
        raise NotImplementedError

    def split(self, samples):
        """分解"""
        raise NotImplementedError

    def merge(self, bands):
        """合成"""
        raise NotImplementedError

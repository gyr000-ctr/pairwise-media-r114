"""audiopsy 核心 API（初始未实现，仅标准库）。"""


class AudioPsy:
    def __init__(self, bins):
        """构造"""
        raise NotImplementedError

    def masking(self, spectrum):
        """掩蔽阈值"""
        raise NotImplementedError

    def smr(self, spectrum):
        """信掩比"""
        raise NotImplementedError

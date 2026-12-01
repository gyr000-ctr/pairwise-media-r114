"""audioadt 核心 API（初始未实现，仅标准库）。"""


class AudioAdt:
    def __init__(self, frame):
        """构造"""
        raise NotImplementedError

    def mdct(self, samples):
        """MDCT"""
        raise NotImplementedError

    def imdct(self, spectrum):
        """IMDCT"""
        raise NotImplementedError

"""audiofft 核心 API（初始未实现，仅标准库）。"""


class AudioFft:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def fft(self, samples):
        """正变换"""
        raise NotImplementedError

    def ifft(self, spectrum):
        """逆变换"""
        raise NotImplementedError

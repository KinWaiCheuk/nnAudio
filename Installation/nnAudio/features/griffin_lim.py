import torch.nn as nn
import torch
import numpy as np
from time import time
from ..utils import *
from ..utils import _TORCH_GTE_1_7


class Griffin_Lim(nn.Module):
    """
    Converting Magnitude spectrograms back to waveforms based on the "fast Griffin-Lim"[1].
    This Griffin Lim is a direct clone from librosa.griffinlim.

    [1] Perraudin, N., Balazs, P., & Søndergaard, P. L. “A fast Griffin-Lim algorithm,”
    IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (pp. 1-4), Oct. 2013.

    Parameters
    ----------
    n_fft : int
        The window size. Default value is 2048.

    n_iter=32 : int
        The number of iterations for Griffin-Lim. The default value is ``32``

    hop_length : int
        The hop (or stride) size. Default value is ``None`` which is equivalent to ``win_length//4``.
        Please make sure the value is the same as the forward STFT.

    window : str
        The windowing function for iSTFT. It uses ``scipy.signal.get_window``, please refer to
        scipy documentation for possible windowing functions. The default value is 'hann'.
        Please make sure the value is the same as the forward STFT.

    center : bool
        Match the centering used for the forward STFT. By default, each frame is
        centered on its time step. With ``center=False``, each frame starts at its
        time step. Use a full-length window with nonzero endpoints, such as
        ``"hamming"``, to cover the unpadded edges.

    momentum : float
        The momentum for the update rule. The default value is ``0.99``.

    device : str
        Choose which device to initialize this layer. Default value is 'cpu'

    """

    def __init__(
        self,
        n_fft,
        n_iter=32,
        hop_length=None,
        win_length=None,
        window="hann",
        center=True,
        pad_mode="reflect",
        momentum=0.99,
        device="cpu",
    ):
        super().__init__()

        self.n_fft = n_fft
        self.win_length = win_length
        self.n_iter = n_iter
        self.center = center
        self.pad_mode = pad_mode
        self.momentum = momentum
        self.device = device
        if win_length == None:
            self.win_length = n_fft
        else:
            self.win_length = win_length
        if hop_length == None:
            self.hop_length = int(self.win_length // 4)
        else:
            self.hop_length = hop_length

        # Creating window function for stft and istft later
        self.w = torch.tensor(
            get_window(window, int(self.win_length), fftbins=True), device=device
        ).float()

    def forward(self, S):
        """
        Convert a batch of magnitude spectrograms to waveforms.

        Parameters
        ----------
        S : torch tensor
            Spectrogram of the shape ``(batch, n_fft//2+1, timesteps)``
        """

        assert (
            S.dim() == 3
        ), "Please make sure your input is in the shape of (batch, freq_bins, timesteps)"

        # torch.polar has no bfloat16 kernel, nor float16 on CPU: compute half input in float32
        if S.dtype in (torch.float16, torch.bfloat16):
            if S.device.type in ("cpu", "cuda") and hasattr(torch, "autocast"):
                with torch.autocast(S.device.type, enabled=False):
                    return self._griffin_lim(S.float()).to(S.dtype)
            return self._griffin_lim(S.float()).to(S.dtype)

        return self._griffin_lim(S)

    def _griffin_lim(self, S):
        # PyTorch 1.11 and 1.12 trim the last sample of an uncentered inverse
        # unless given the full length. The next STFT then loses a frame.
        length = None
        if not self.center:
            length = self.n_fft + (S.size(-1) - 1) * self.hop_length

        phase = 2 * np.pi * torch.rand_like(S)
        if _TORCH_GTE_1_7:
            window = self.w.to(S.device)
            stft_options = {"return_complex": True}
            angles = torch.polar(torch.ones_like(S), phase)
        else:
            # PyTorch 1.6 uses real/imaginary pairs and requires a matching
            # window dtype for istft. Its stft has no return_complex argument.
            window = self.w.to(S)
            stft_options = {}
            angles = torch.stack((phase.cos(), phase.sin()), dim=-1)
            S = S.unsqueeze(-1)

        # Initializing the rebuilt complex spectrogram
        rebuilt = torch.zeros_like(angles)

        for _ in range(self.n_iter):
            tprev = rebuilt  # Saving previous rebuilt complex spec

            # spec2wav conversion
            inverse = torch.istft(
                S * angles,
                self.n_fft,
                self.hop_length,
                win_length=self.win_length,
                window=window,
                center=self.center,
                length=length,
            )
            # wav2spec conversion
            rebuilt = torch.stft(
                inverse,
                self.n_fft,
                self.hop_length,
                win_length=self.win_length,
                window=window,
                center=self.center,
                pad_mode=self.pad_mode,
                **stft_options,
            )

            # Phase update rule
            angles = rebuilt - (self.momentum / (1 + self.momentum)) * tprev

            # Phase normalization
            magnitude = angles.abs() if _TORCH_GTE_1_7 else angles.norm(dim=-1, keepdim=True)
            angles = angles / (magnitude + 1e-16)

        # Using the final phase to reconstruct the waveforms
        inverse = torch.istft(
            S * angles,
            self.n_fft,
            self.hop_length,
            win_length=self.win_length,
            window=window,
            center=self.center,
            length=length,
        )
        return inverse


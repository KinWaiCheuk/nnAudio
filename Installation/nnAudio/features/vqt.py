import warnings

import torch
import torch.nn as nn
import numpy as np
from time import time
from ..librosa_functions import * 
from ..utils import * 
from ..utils import _early_downsample_rate
from .cqt import _cqt_octaves


class VQT(torch.nn.Module):
    """Variable-Q transform with half-kernel padding at each octave.

    Frame ``i`` has nominal center time ``i * hop_length / sr`` seconds,
    using the original input parameters, even with early downsampling.
    """

    _version = 2

    def __init__(
        self, 
        sr=22050, 
        hop_length=512, 
        fmin=32.70, 
        fmax=None, 
        n_bins=84, 
        filter_scale=1,
        bins_per_octave=12, 
        norm=True, 
        basis_norm=1, 
        gamma=0, 
        window='hann', 
        pad_mode='reflect',
        earlydownsample=True, 
        trainable=False, 
        output_format='Magnitude', 
        verbose=True
    ):

        super().__init__()

        if fmax is not None:
            n_bins = int(np.ceil(bins_per_octave * np.log2(fmax / fmin)))

        self.norm = norm
        self.hop_length = hop_length
        self.pad_mode = pad_mode
        self.n_bins = n_bins
        self.earlydownsample = earlydownsample
        self.trainable = trainable
        self.output_format = output_format
        self.filter_scale = filter_scale
        self.bins_per_octave = bins_per_octave
        self.sr = sr
        self.gamma = gamma
        self.basis_norm = basis_norm
        self.window = window

        # It will be used to calculate filter_cutoff and creating CQT kernels
        Q = float(filter_scale)/(2**(1/bins_per_octave)-1)

        # Creating lowpass filter and make it a torch tensor
        if verbose==True:
            print("Creating low pass filter ...", end='\r')
        start = time()
        lowpass_filter = torch.tensor(create_lowpass_filter(
                                                            band_center = 0.50,
                                                            kernelLength=256,
                                                            transitionBandwidth=0.001)
                                                            )

        self.register_buffer('lowpass_filter', lowpass_filter[None,None,:])
        if verbose == True:
            print("Low pass filter created, time used = {:.4f} seconds".format(time()-start))

        n_filters = min(bins_per_octave, n_bins)
        self.n_filters = n_filters
        self.n_octaves = int(np.ceil(float(n_bins) / bins_per_octave))
        if verbose == True:
            print("num_octave = ", self.n_octaves)

        self.fmin_t = fmin * 2 ** (self.n_octaves - 1)
        remainder = n_bins % bins_per_octave

        if remainder==0:
            # Calculate the top bin frequency
            fmax_t = self.fmin_t*2**((bins_per_octave-1)/bins_per_octave)
        else:
            # Calculate the top bin frequency
            fmax_t = self.fmin_t*2**((remainder-1)/bins_per_octave)

        # Adjusting the top minimum bins
        self.fmin_t = fmax_t / 2 ** ((n_filters - 1) / bins_per_octave)
        if fmax_t > sr/2:
            raise ValueError('The top bin {}Hz has exceeded the Nyquist frequency, \
                            please reduce the n_bins'.format(fmax_t))

        self._legacy_downsampling = False
        if self.earlydownsample == True: # Do early downsampling if this argument is True
            if verbose == True:
                print("Creating early downsampling filter ...", end='\r')
            start = time()
            # As in CQT2010v2, only decimate by factors that divide the hop.
            hop_divisor = int(hop_length) & -int(hop_length)
            _, _, legacy_factor = _early_downsample_rate(sr, hop_length, fmax_t, Q, self.n_octaves)
            sr, _, self.downsample_factor, early_downsample_filter, self.earlydownsample = (
                get_early_downsample_params(sr, hop_divisor, fmax_t, Q, self.n_octaves, verbose)
            )
            self._legacy_downsampling = legacy_factor != self.downsample_factor
            self.hop_length = hop_length // self.downsample_factor
            self.register_buffer('early_downsample_filter', early_downsample_filter)
            
            if verbose==True:
                print("Early downsampling filter created, \
                        time used = {:.4f} seconds".format(time()-start))
        else:
            self.downsample_factor = 1.
        
        # For normalization in the end
        # The freqs returned by create_cqt_kernels cannot be used
        # Since that returns only the top octave bins
        # We need the information for all freq bin
        alpha = 2.0 ** (1.0 / bins_per_octave) - 1.0
        freqs = fmin * 2.0 ** (np.r_[0:n_bins] / np.double(bins_per_octave))
        self.frequencies = freqs
        lenghts = np.ceil(Q * sr / (freqs + gamma / alpha))
        
        # get max window length depending on gamma value
        max_len = int(max(lenghts))
        self.n_fft = int(2 ** (np.ceil(np.log2(max_len))))

        lenghts = torch.tensor(lenghts).float()
        self.register_buffer('lenghts', lenghts)
        
        
        self._kernel_sr = sr
        for i, (real, imag) in enumerate(self._create_kernels()):
            if trainable:
                self.register_parameter("cqt_kernels_real_{}".format(i), nn.Parameter(real))
                self.register_parameter("cqt_kernels_imag_{}".format(i), nn.Parameter(imag))
            else:
                self.register_buffer("cqt_kernels_real_{}".format(i), real)
                self.register_buffer("cqt_kernels_imag_{}".format(i), imag)

    def _create_kernels(self):
        """Create the real and imaginary kernels of each octave, top octave first."""
        Q = float(self.filter_scale)/(2**(1/self.bins_per_octave)-1)
        kernels = []
        for i in range(self.n_octaves):
            basis, self.n_fft, _, _ = create_cqt_kernels(Q,
                                                         self._kernel_sr / 2 ** i,
                                                         self.fmin_t * 2 ** -i,
                                                         self.n_filters,
                                                         self.bins_per_octave,
                                                         norm=self.basis_norm,
                                                         window=self.window,
                                                         topbin_check=False,
                                                         gamma=self.gamma)
            kernels.append((
                torch.tensor(basis.real.astype(np.float32)).unsqueeze(1),
                torch.tensor(basis.imag.astype(np.float32)).unsqueeze(1),
            ))
        return kernels

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args, **kwargs):
        # Older checkpoints can contain a filter and normalization lengths
        # computed at the wrong sampling rate. Keep the newly derived buffers.
        if self._legacy_downsampling and local_metadata.get("version", 1) < 2:
            for name in ("early_downsample_filter", "lenghts"):
                key = prefix + name
                if key in state_dict:
                    buffer = getattr(self, name)
                    if buffer is None:
                        del state_dict[key]
                    else:
                        state_dict[key] = buffer
        if self.downsample_factor > 1:
            # Older versions built the kernels for the input rate, so their kernels
            # are longer by the downsampling factor. Use the kernels of this layer.
            replaced = False
            for i, kernels in enumerate(self._create_kernels()):
                for part, kernel in zip(("real", "imag"), kernels):
                    key = "{}cqt_kernels_{}_{}".format(prefix, part, i)
                    length = self.downsample_factor * kernel.shape[-1]
                    if key in state_dict and state_dict[key].shape[-1] == length:
                        state_dict[key] = kernel.to(state_dict[key])
                        replaced = True
            if replaced:
                warnings.warn(
                    "The checkpoint contains VQT kernels for the sampling rate before early "
                    "downsampling. They are replaced, so the output of the layer changes."
                )
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args, **kwargs)

    def forward(self, x, output_format=None, normalization_type='librosa'):
        """
        Convert a batch of waveforms to VQT spectrograms.
        
        Parameters
        ----------
        x : torch tensor
            Input signal should be in either of the following shapes.\n
            1. ``(len_audio)``\n
            2. ``(num_audio, len_audio)``\n
            3. ``(num_audio, 1, len_audio)``
            It will be automatically broadcast to the right shape
        """              
        output_format = output_format or self.output_format
        
        x = broadcast_dim(x)
        if self.earlydownsample==True:
            x = downsampling_by_n(x, self.early_downsample_filter, self.downsample_factor)
        kernels = []
        for i in range(self.n_octaves):
            real = getattr(self, "cqt_kernels_real_{}".format(i))
            imag = getattr(self, "cqt_kernels_imag_{}".format(i))
            half = real.shape[-1] // 2
            if self.pad_mode == "constant":
                padding = nn.ConstantPad1d(half, 0)
            elif self.pad_mode == "reflect":
                padding = nn.ReflectionPad1d(half)
            kernels.append((real, imag, padding))

        vqt = _cqt_octaves(x, self.hop_length, self.lowpass_filter, kernels)
        vqt = vqt[:,-self.n_bins:,:]    # Removing unwanted bottom bins
        # The response of an Lp normalized kernel depends on its length
        if self.basis_norm:
            vqt = vqt * self.downsample_factor ** (1 - 1 / self.basis_norm)

        # Normalize again to get same result as librosa
        if normalization_type == 'librosa':
            vqt = vqt * torch.sqrt(self.lenghts.view(-1,1,1) * self.downsample_factor)
        elif normalization_type == 'convolutional':
            pass
        elif normalization_type == 'wrap':
            vqt *= 2
        else:
            raise ValueError("The normalization_type %r is not part of our current options." % normalization_type)

        if output_format=='Magnitude':
            if self.trainable==False:
                # Getting CQT Amplitude
                return torch.sqrt(vqt.pow(2).sum(-1))
            else:
                return torch.sqrt(vqt.pow(2).sum(-1) + 1e-8)

        elif output_format=='Complex':
            return vqt

        elif output_format=='Phase':
            phase_real = torch.cos(torch.atan2(vqt[:,:,:,1], vqt[:,:,:,0]))
            phase_imag = torch.sin(torch.atan2(vqt[:,:,:,1], vqt[:,:,:,0]))
            return torch.stack((phase_real,phase_imag), -1)

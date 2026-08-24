import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiWaveletCorrelation(nn.Module):
    """
    MultiWaveletCorrelation: a learnable frequency-domain correlation module based on
    DCT-II multi-scale band decomposition.

    Input:  [B, L, C]
    Output: [B, L, C']
    """

    def __init__(self, in_channels, out_channels, num_modes, wavelet='db4', J=5, L=1, mode='cross'):
        super(MultiWaveletCorrelation, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_modes = num_modes
        self.wavelet = wavelet
        self.J = J
        self.L = L
        self.mode = mode

        self.spectral_proj = nn.Linear(in_channels, out_channels)

        # per-band spectral gain + phase parameters
        self.band_gains = nn.Parameter(torch.ones(J))
        self.band_phases = nn.Parameter(torch.zeros(J))

        # band boundaries (cumulative frequencies over [0, L // 2])
        self.register_buffer('band_bounds', self._make_band_bounds(J, L))

    @staticmethod
    def _make_band_bounds(J, L):
        max_freq = max(L // 2, 1)
        bounds = []
        for j in range(1, J + 1):
            frac = j / J
            bounds.append(min(max(int(round(frac * max_freq)), 1), max_freq))
        return torch.tensor(bounds, dtype=torch.long)

    def _band_response(self, freqs, j):
        """Gaussian response of band j centered on its band edge."""
        center = self.band_bounds[j - 1].to(freqs.device)
        bandwidth = max((self.band_bounds[j - 1] -
                         (self.band_bounds[j - 2] if j > 1 else 0)).item(), 1)
        return torch.exp(-((freqs - center) ** 2) / (2.0 * bandwidth ** 2 + 1e-8))

    def forward(self, x):
        B, L, C = x.shape

        # complex DCT-II along the time dimension
        spectrum = torch.fft.rfft(x, dim=1)  # [B, L//2+1, C]
        real = spectrum.real
        imag = spectrum.imag
        n_bins = real.size(1)

        # normalize to unit magnitude so band mixing is scale-free
        magnitude = torch.sqrt(real * real + imag * imag) + 1e-8
        cos_pha = real / magnitude
        sin_pha = imag / magnitude

        freqs = torch.arange(n_bins, device=x.device, dtype=x.dtype).unsqueeze(0)

        mixed_cos = torch.zeros_like(cos_pha)
        mixed_sin = torch.zeros_like(sin_pha)
        for j in range(self.J):
            w = self._band_response(freqs, j + 1)  # [1, n_bins]
            gain = self.band_gains[j] * w
            theta = self.band_phases[j] * w
            cos_theta = torch.cos(theta)
            sin_theta = torch.sin(theta)
            rot_cos = cos_pha * cos_theta - sin_pha * sin_theta
            rot_sin = cos_pha * sin_theta + sin_pha * cos_theta
            mixed_cos = mixed_cos + gain * rot_cos
            mixed_sin = mixed_sin + gain * rot_sin

        # renormalize after band mixing
        mixed_mag = torch.sqrt(mixed_cos * mixed_cos + mixed_sin * mixed_sin) + 1e-8
        new_cos = mixed_cos / mixed_mag
        new_sin = mixed_sin / mixed_mag

        # reconstruct the time domain (DCT-II is self-inverse up to a 2/L factor)
        new_spectrum = torch.complex(new_cos, new_sin)
        x_freq = torch.fft.irfft(new_spectrum, n=L, dim=1) * (2.0 / L)

        return self.spectral_proj(x_freq)

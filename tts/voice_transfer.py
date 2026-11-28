"""OpenVoice V2 tone conversion for the Kyrgyz game clips."""
import json
import sys

import torch
import torch.nn.functional as F
from torchaudio.functional import resample


class VoiceTransfer:
    def __init__(self, assets, device):
        sys.path.insert(0, str(assets / "OpenVoice"))
        from openvoice.models import SynthesizerTrn

        directory = assets / "openvoice-v2"
        config = json.loads((directory / "config.json").read_text())
        data = config["data"]
        self.device = device
        self.rate = data["sampling_rate"]
        self.n_fft = data["filter_length"]
        self.hop = data["hop_length"]
        self.window = torch.hann_window(data["win_length"], device=device)
        self.model = SynthesizerTrn(0, self.n_fft // 2 + 1, n_speakers=data["n_speakers"], **config["model"])
        checkpoint = torch.load(directory / "checkpoint.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model"], strict=False)
        self.model.to(device).eval()

    def spectrogram(self, samples, rate):
        waveform = resample(torch.as_tensor(samples, device=self.device).reshape(1, -1), rate, self.rate)
        pad = (self.n_fft - self.hop) // 2
        waveform = F.pad(waveform, (0, max(0, self.n_fft - waveform.shape[-1])))
        waveform = F.pad(waveform, (pad, pad), mode="reflect")
        spectrum = torch.stft(waveform, self.n_fft, hop_length=self.hop, win_length=self.window.numel(),
                              window=self.window, center=False, return_complex=True)
        return (spectrum.abs().square() + 1e-6).sqrt()

    @torch.inference_mode()
    def embedding(self, samples, rate):
        spectrum = self.spectrogram(samples, rate)
        return self.model.ref_enc(spectrum.transpose(1, 2)).unsqueeze(-1)

    @torch.inference_mode()
    def convert(self, samples, rate, source, target):
        spectrum = self.spectrogram(samples, rate)
        length = torch.tensor([spectrum.shape[-1]], device=self.device)
        audio = self.model.voice_conversion(spectrum, length, sid_src=source, sid_tgt=target, tau=0.3)[0]
        return resample(audio[0, 0], self.rate, rate).cpu().numpy()

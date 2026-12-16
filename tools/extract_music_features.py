#!/usr/bin/env python3
"""Music features of SkatingEVA: a (549, 87) float32 array per jump clip.

This is the extractor used for every music feature in the paper (Section 3.3,
"Music encoder"). The input is the MP4 of one annotated jump clip, i.e. the frame
range given by start_frame and end_frame in data/clips.csv cut from the program
video (25 frames/s) together with its audio track.

Usage:
    python tools/extract_music_features.py CLIP.mp4 [CLIP2.mp4 ...] --out_dir features/

Each output is written as <out_dir>/<clip file name without .mp4>.npy.

Pipeline (tested with librosa 0.10.1 and MoviePy 1.0.3):
  1. MoviePy/FFmpeg decodes the clip MP4 to a 22,050 Hz WAV; librosa loads it as mono.
  2. Per frame (hop 512, n_fft 2048, Hann window, centred frames, about 43.07 frames/s):
       MFCC, 40 coefficients (128 mel bands, DCT-II ortho, c0 kept)   rows   0-39
       MFCC delta, width 9                                             rows  40-79
       |CQT|, 84 bins from C1                                          rows  80-163
       tempogram, 384 lags (window 384, per-frame max normalization)   rows 164-547
       onset strength                                                  row  548
  3. The sequence is mapped to 87 frames: centre crop if longer, zero padding at the
     end if shorter. No temporal resampling is applied, so the 87 music frames do not
     cover the same physical time as the 87 motion frames (see the paper, Section 5.8).

Different FFmpeg builds can decode the same MP4 to slightly different waveforms; the
MFCC and onset rows are the most sensitive to this.

Requirements: numpy, librosa, moviepy (1.x), and an FFmpeg binary.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

SR, HOP, N_FFT, T = 22050, 512, 2048, 87


def load_audio(mp4: str) -> np.ndarray:
    """Decode the audio track of a clip to mono float32 at 22,050 Hz."""
    import librosa
    from moviepy.editor import AudioFileClip
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, 'a.wav')
        clip = AudioFileClip(mp4, fps=SR)
        clip.write_audiofile(wav, fps=SR, logger=None)
        clip.close()
        y, _ = librosa.load(wav, sr=SR, mono=True)
    return y


def features(y: np.ndarray) -> tuple[np.ndarray, int]:
    """Return the (549, 87) feature array and the frame count before crop or padding."""
    import librosa
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40, n_mels=128, n_fft=N_FFT,
                              hop_length=HOP, dct_type=2, norm='ortho')
    d = librosa.feature.delta(mf, width=9)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, n_bins=84,
                           fmin=librosa.note_to_hz('C1')))
    o = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, n_fft=N_FFT)
    tg = librosa.feature.tempogram(onset_envelope=o, sr=SR, hop_length=HOP,
                                   win_length=384, norm=np.inf)
    n = min(mf.shape[1], C.shape[1], tg.shape[1], len(o))
    f = np.vstack([mf[:, :n], d[:, :n], C[:, :n], tg[:, :n], o[None, :n]]).astype(np.float32)
    if n > T:
        c = (n - T) // 2
        return f[:, c:c + T], n
    return np.pad(f, ((0, 0), (0, T - n))), n


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('clips', nargs='+', help='clip MP4 files')
    p.add_argument('--out_dir', required=True, help='output directory for the .npy files')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_err = 0
    for mp4 in args.clips:
        out = out_dir / (Path(mp4).stem + '.npy')
        if out.exists() and not args.overwrite:
            continue
        try:
            f, n = features(load_audio(mp4))
        except Exception as e:  # noqa: BLE001
            print(f'ERROR {mp4}: {e!r}', file=sys.stderr)
            n_err += 1
            continue
        np.save(out, f)
        print(f'{mp4}: {n} frames -> {out}')
    if n_err:
        sys.exit(f'{n_err} clip(s) failed')


if __name__ == '__main__':
    main()

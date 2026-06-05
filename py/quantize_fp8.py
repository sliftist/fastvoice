"""FP8 PTQ for the parakeet encoder via NVIDIA Model Optimizer (ONNX path).

Reads WAVs listed in /data/manifest.json, computes mel features with the
same preprocessor as run_trt.py, feeds them to modelopt.onnx.quantize as
calibration data, and writes /app/model/encoder_fp8.onnx with FP8 Q/DQ
nodes inserted on linear/matmul ops.

The resulting ONNX is consumed by run_trt.py via the TensorRT EP; TRT
honours the Q/DQ nodes and lowers them to actual FP8 ops on Ada/Hopper.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from run_trt import mel_features


def collect_calibration(data_dir: Path, max_samples: int) -> dict[str, np.ndarray]:
    """Return one calibration dict per input tensor: arrays stacked along batch."""
    import soundfile as sf

    manifest = json.loads((data_dir / 'manifest.json').read_text())[:max_samples]
    feats_list, lens_list = [], []
    max_T = 0
    for item in manifest:
        samples, sr = sf.read(data_dir / item['wav'], dtype='float32')
        assert sr == 16000
        f = mel_features(samples)  # [128, T]
        feats_list.append(f)
        lens_list.append(f.shape[1])
        max_T = max(max_T, f.shape[1])

    # Pad to common T so we can stack — encoder accepts dynamic T but modelopt
    # calibration uses fixed-shape numpy arrays per call.
    padded = np.zeros((len(feats_list), 128, max_T), dtype=np.float32)
    for i, f in enumerate(feats_list):
        padded[i, :, : f.shape[1]] = f

    return {
        'audio_signal': padded,
        'length': np.array(lens_list, dtype=np.int64),
    }


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir',   default=os.environ.get('FASTVOICE_MODEL_DIR',   '/app/model'))
    ap.add_argument('--data-dir',    default=os.environ.get('FASTVOICE_DATA_DIR',    '/data'))
    ap.add_argument('--results-dir', default=os.environ.get('FASTVOICE_RESULTS_DIR', '/app/results'))
    ap.add_argument('--src', default='encoder.onnx')
    ap.add_argument('--dst', default='encoder_fp8.onnx',
                    help='Filename inside --results-dir, or absolute path.')
    ap.add_argument('--max-samples', type=int, default=32)
    args = ap.parse_args()

    src = Path(args.model_dir) / args.src
    dst_arg = Path(args.dst)
    dst = dst_arg if dst_arg.is_absolute() else Path(args.results_dir) / dst_arg
    dst.parent.mkdir(parents=True, exist_ok=True)

    print(f'collecting calibration samples from {args.data_dir} (max {args.max_samples})...')
    calib = collect_calibration(Path(args.data_dir), args.max_samples)
    print(f'  audio_signal: {calib["audio_signal"].shape}, length: {calib["length"].shape}')

    from modelopt.onnx.quantization.fp8 import quantize as fp8_quantize
    from onnxruntime.quantization import CalibrationDataReader

    n = calib['audio_signal'].shape[0]

    def _sample(i: int) -> dict:
        return {
            'audio_signal': calib['audio_signal'][i : i + 1],
            'length': calib['length'][i : i + 1],
        }

    class FeatureCalibrationReader(CalibrationDataReader):
        def __init__(self):
            self.idx = 0
        def get_next(self):
            if self.idx >= n:
                return None
            item = _sample(self.idx)
            self.idx += 1
            return item
        def get_first(self):
            # modelopt 0.44 inspects shapes via a separate get_first() probe.
            return _sample(0)
        def rewind(self):
            self.idx = 0

    reader = FeatureCalibrationReader()
    print(f'quantizing {src} → {dst} (FP8, E4M3) with {n} calibration samples...')
    quantized = fp8_quantize(
        onnx_path=str(src),
        calibration_method='max',
        calibration_data_reader=reader,
        output_path=str(dst),
        use_external_data_format=True,
        nodes_to_exclude=[],
    )

    # modelopt 0.44 returns the quantized ModelProto and bumps the opset to 19.
    # Older Split nodes (no num_outputs attribute, no split input) were only
    # valid up to opset 17 — patch them by inferring num_outputs from the output
    # count, then save ourselves (modelopt's output_path is a hint, not a
    # guarantee on this version).
    import onnx
    n_patched = 0
    for node in quantized.graph.node:
        if node.op_type != 'Split':
            continue
        has_split_input = len(node.input) >= 2 and node.input[1] != ''
        has_num_outputs = any(a.name == 'num_outputs' for a in node.attribute)
        if not has_split_input and not has_num_outputs:
            node.attribute.append(onnx.helper.make_attribute('num_outputs', len(node.output)))
            n_patched += 1
    print(f'patched {n_patched} Split nodes with num_outputs attribute (opset 19 requirement).')

    if dst.exists():
        dst.unlink()
    weights_name = dst.name + '.data'
    ext = dst.parent / weights_name
    if ext.exists():
        ext.unlink()
    onnx.save(
        quantized, str(dst),
        save_as_external_data=True, all_tensors_to_one_file=True,
        location=weights_name, size_threshold=1024,
    )
    print(f'wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB graph, {ext.stat().st_size / 1e6:.1f} MB weights)')


if __name__ == '__main__':
    main()

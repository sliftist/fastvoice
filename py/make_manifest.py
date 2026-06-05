"""Walk /data/*.wav and write /data/manifest.json with each file's id, name, and
duration. `text` is set to empty (no WER computed). Used to refresh the manifest
when new test WAVs are dropped in without ground truth.
"""
import json
from pathlib import Path

import soundfile as sf


def main():
    import argparse
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.environ.get('FASTVOICE_DATA_DIR', '/data'))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    entries = []
    for wav in sorted(data_dir.glob('*.wav')):
        info = sf.info(str(wav))
        entries.append({
            'id': wav.stem,
            'wav': wav.name,
            'text': '',
            'duration_s': round(info.frames / info.samplerate, 3),
        })
    out = data_dir / 'manifest.json'
    out.write_text(json.dumps(entries, indent=2))
    print(f'wrote {out}: {len(entries)} entries, '
          f'{sum(e["duration_s"] for e in entries):.1f}s total audio')


if __name__ == '__main__':
    main()

import argparse
import json
from ser_revision.data import prepare


def main():
    parser = argparse.ArgumentParser(description='Build one audio manifest and aligned 45-D traditional features.')
    parser.add_argument('--wav-root', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--max-seconds', type=float, default=3.0)
    args = parser.parse_args()
    if args.max_seconds <= 0:
        parser.error('--max-seconds must be positive')
    print(json.dumps(prepare(args.wav_root, args.out_dir, 16000, args.max_seconds), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

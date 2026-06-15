"""
Step 1 - MERGE LEFT/RIGHT CAMERA TRACKING PARQUETS.

For each chunk pair (*_left.parquet, *_right.parquet) in --input_dir:

  1. Read both long-format parquets (Frame, TrackID, Bodypoint, X, Y).
  2. For each (Frame, TrackID) that appears in BOTH cameras, keep the camera
     whose instance has the most visible body points (the better-tracked one).
     Left wins on ties.
  3. Apply a chunk-aware global Frame offset built from the parquet `num_frames`
     metadata (falls back to max(Frame)+1 when absent), so frames are contiguous
     across the 24-hour timeline.
  4. Pivot long -> wide format (Frame, TrackID, X0..X9, Y0..Y9) which every
     downstream script expects, and write one .pkl per chunk.

A merge_metadata.json is written alongside the chunks with per-chunk row counts,
duplicate-resolution counts, and the global frame offsets.
"""
import os
import re
import glob
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

NUM_BPS_DEFAULT = 10
CHUNK_RE = re.compile(r'chunk(\d+)')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input_dir',  required=True, help='Dir with *_left.parquet / *_right.parquet')
    p.add_argument('--out_dir',    required=True, help='Output dir for merged wide .pkl files')
    p.add_argument('--num_bodypoints', type=int, default=NUM_BPS_DEFAULT)
    p.add_argument('--workers',    type=int, default=os.cpu_count())
    return p.parse_args()


def get_num_frames(parquet_path):
    """num_frames from parquet key-value metadata; fallback to max(Frame)+1.

    Uses fastparquet (no pyarrow). The README's writer stored the entry as
    key='num_frames'; values may come back as bytes or str depending on writer.
    """
    try:
        from fastparquet import ParquetFile
        pf = ParquetFile(parquet_path)
        kv = pf.key_value_metadata or {}
        for k, v in kv.items():
            key = k.decode() if isinstance(k, bytes) else str(k)
            if key == 'num_frames':
                val = v.decode() if isinstance(v, bytes) else v
                return int(val)
    except Exception:
        pass
    df = pd.read_parquet(parquet_path, columns=['Frame'])
    if df.empty:
        return 0
    return int(df['Frame'].max()) + 1


def find_chunk_pairs(input_dir):
    """chunk_id -> (left_path, right_path)."""
    left_files = sorted(glob.glob(os.path.join(input_dir, '*_left.parquet')))
    pairs = {}
    for left in left_files:
        m = CHUNK_RE.search(os.path.basename(left))
        if not m:
            continue
        chunk_id = int(m.group(1))
        right = left.replace('_left.parquet', '_right.parquet')
        if os.path.exists(right):
            pairs[chunk_id] = (left, right)
    return pairs


def worker_merge_chunk(args):
    chunk_id, left_path, right_path, frame_offset, num_bps, out_dir = args

    left  = pd.read_parquet(left_path)
    right = pd.read_parquet(right_path)

    if left.empty and right.empty:
        return {'chunk_id': chunk_id, 'rows': 0, 'frames': 0,
                'duplicates_resolved': 0, 'frame_offset': frame_offset}

    # Encode source: 0=left, 1=right. Lower wins on ties.
    left['_source']  = 0
    right['_source'] = 1
    combined = pd.concat([left, right], ignore_index=True)

    # Count visible bodypoints per (Frame, TrackID, source)
    bp_count = (combined.groupby(['Frame', 'TrackID', '_source']).size()
                        .reset_index(name='_bp_count'))

    # Duplicates = (Frame, TrackID) groups that exist in BOTH cameras
    dup_counts = bp_count.groupby(['Frame', 'TrackID']).size()
    duplicates_resolved = int((dup_counts > 1).sum())

    # Keep the source with the most BPs (descending bp_count, ascending source)
    bp_count = bp_count.sort_values(
        ['Frame', 'TrackID', '_bp_count', '_source'],
        ascending=[True, True, False, True]
    )
    winners = bp_count.drop_duplicates(subset=['Frame', 'TrackID'], keep='first')

    merged = combined.merge(
        winners[['Frame', 'TrackID', '_source']],
        on=['Frame', 'TrackID', '_source'],
        how='inner'
    ).drop(columns=['_source'])

    # Apply global frame offset
    merged['Frame'] = merged['Frame'] + frame_offset

    # Pivot to wide (X0..X9, Y0..Y9)
    wide = merged.pivot_table(
        index=['Frame', 'TrackID'],
        columns='Bodypoint',
        values=['X', 'Y'],
        aggfunc='first'
    )
    wide.columns = [f'{axis}{int(bp)}' for axis, bp in wide.columns]

    # Ensure every BP column exists (fill missing with NaN)
    for i in range(num_bps):
        for axis in ('X', 'Y'):
            col = f'{axis}{i}'
            if col not in wide.columns:
                wide[col] = np.nan

    wide = wide.reset_index()
    coord_cols = [f'{axis}{i}' for i in range(num_bps) for axis in ('X', 'Y')]
    wide = wide[['Frame', 'TrackID'] + coord_cols]
    wide['Frame']   = wide['Frame'].astype(np.int64)
    wide['TrackID'] = wide['TrackID'].astype(np.int64)

    out_path = os.path.join(out_dir, f'merged_chunk{chunk_id:03d}.pkl')
    wide.to_pickle(out_path)

    return {
        'chunk_id': chunk_id,
        'rows': int(len(wide)),
        'frames': int(wide['Frame'].nunique()),
        'duplicates_resolved': duplicates_resolved,
        'frame_offset': int(frame_offset),
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pairs = find_chunk_pairs(args.input_dir)
    if not pairs:
        print(f'No *_left.parquet / *_right.parquet pairs in {args.input_dir}')
        return

    chunk_ids = sorted(pairs.keys())
    print(f'Found {len(chunk_ids)} chunk pairs.')

    # Pass 1: build global frame offsets from num_frames metadata
    print('Building global frame timeline from parquet metadata...')
    offsets, cum = {}, 0
    for cid in chunk_ids:
        left_path, _ = pairs[cid]
        nf = get_num_frames(left_path)
        offsets[cid] = cum
        cum += nf
    print(f'Total global frames across all chunks: {cum:,}')

    # Pass 2: parallel merge
    tasks = [
        (cid, pairs[cid][0], pairs[cid][1], offsets[cid],
         args.num_bodypoints, args.out_dir)
        for cid in chunk_ids
    ]
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in tqdm(ex.map(worker_merge_chunk, tasks),
                        total=len(tasks), desc='Merging chunks'):
            summaries.append(res)

    meta = {
        'total_frames':  int(cum),
        'n_chunks':      len(chunk_ids),
        'frame_offsets': {str(cid): int(offsets[cid]) for cid in chunk_ids},
        'per_chunk':     summaries,
    }
    with open(os.path.join(args.out_dir, 'merge_metadata.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)

    total_rows = sum(s['rows'] for s in summaries)
    total_dups = sum(s['duplicates_resolved'] for s in summaries)
    print('\n=== MERGE SUMMARY ===')
    print(f'  Chunks processed:                {len(summaries)}')
    print(f'  Total (Frame,TrackID) rows kept: {total_rows:,}')
    print(f'  Duplicate (F,T) pairs resolved:  {total_dups:,}')
    print(f'  Output dir:                      {args.out_dir}')


if __name__ == '__main__':
    main()

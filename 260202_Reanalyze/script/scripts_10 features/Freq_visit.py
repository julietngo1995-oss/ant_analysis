import pandas as pd
import numpy as np
import glob, os, re, argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_img', required=True)
    parser.add_argument('--nest_y', type=float, default=2262)
    parser.add_argument('--workers', type=int, default=16)
    # NEW ARG
    parser.add_argument('--cam_nest', default="cam14")
    return parser.parse_args()

def process_file(csv_path, nest_y, cam_nest):
    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.lower() for c in df.columns]
        
        # Filter by Custom Camera ID
        if 'camera' in df.columns: 
            df = df[df['camera'] == cam_nest.lower()] # ensure case match
            
        if df.empty: return None
        
        df = df.dropna(subset=['y'])
        df['bin'] = (df['frame'] - df['frame'].min()) // 14
        
        bin_stats = df.groupby(['trackid', 'bin'])['y'].mean().reset_index()
        bin_stats['state'] = (bin_stats['y'] < nest_y).astype(int) 
        
        bin_stats = bin_stats.sort_values(['trackid', 'bin'])
        bin_stats['trans'] = bin_stats.groupby('trackid')['state'].diff()
        
        visits = bin_stats[bin_stats['trans'] == 1].groupby('trackid').size().reset_index(name='visit_count')
        visits['Filename'] = os.path.basename(csv_path)
        return visits
    except: return None

if __name__ == '__main__':
    args = parse_args()
    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, files, 
                                    [args.nest_y]*len(files), 
                                    [args.cam_nest]*len(files)), 
                            total=len(files)))
    
    valid = [r for r in results if r is not None]
    if not valid: exit()
    raw = pd.concat(valid, ignore_index=True)
    
    master = pd.DataFrame(index=pd.MultiIndex.from_product([files, raw['trackid'].unique()], names=['Filename', 'TrackID'])).reset_index()
    master['Filename'] = master['Filename'].apply(os.path.basename)
    merged = pd.merge(master, raw, left_on=['Filename', 'TrackID'], right_on=['Filename', 'trackid'], how='left').fillna(0)
    
    merged[['Filename', 'TrackID', 'visit_count']].to_csv(os.path.join(args.out_csv, 'nest_visits_per_file.csv'), index=False)
    
    summary = merged.groupby('TrackID')['visit_count'].sum().reset_index()
    summary.to_csv(os.path.join(args.out_csv, 'nest_visits_total_summary.csv'), index=False)
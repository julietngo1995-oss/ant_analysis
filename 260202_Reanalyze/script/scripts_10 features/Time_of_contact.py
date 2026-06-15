import pandas as pd
import numpy as np
import glob, os, re, argparse
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from scipy.ndimage import label

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_img', required=True)
    parser.add_argument('--workers', type=int, default=16)
    return parser.parse_args()

def process_file(csv_path):
    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.lower() for c in df.columns]
        
        centroids = df.groupby(['frame', 'trackid'])[['x', 'y']].mean().reset_index()
        X = centroids.pivot(index='frame', columns='trackid', values='x')
        Y = centroids.pivot(index='frame', columns='trackid', values='y')
        
        res = {}
        total = X.shape[0]
        
        for ant in X.columns:
            dx = X.subtract(X[ant], axis=0)
            dy = Y.subtract(Y[ant], axis=0)
            dists = np.sqrt(dx**2 + dy**2)
            
            # Contact if dist < 300
            mask = (dists < 300)
            mask[ant] = False
            has_contact = mask.any(axis=1).astype(int).values
            
            # Filter consecutive >= 14
            labeled, n_feat = label(has_contact)
            if n_feat > 0:
                lens = np.bincount(labeled)
                valid = np.where(lens >= 14)[0]
                valid = valid[valid > 0]
                count = lens[valid].sum()
            else:
                count = 0
            res[ant] = count / total
            
        return pd.DataFrame({'TrackID': list(res.keys()), 'ratio': list(res.values()), 'Filename': os.path.basename(csv_path)})
    except: return None

if __name__ == '__main__':
    args = parse_args()
    files = glob.glob(os.path.join(args.input, "*.csv"))
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, files), total=len(files)))
        
    valid = [r for r in results if r is not None]
    if not valid: exit()
    raw = pd.concat(valid, ignore_index=True)
    
    master = pd.DataFrame(index=pd.MultiIndex.from_product([raw['Filename'].unique(), raw['TrackID'].unique()], names=['Filename', 'TrackID'])).reset_index()
    merged = pd.merge(master, raw, on=['Filename', 'TrackID'], how='left').fillna(0)
    
    merged.to_csv(os.path.join(args.out_csv, 'time_in_contact_per_file.csv'), index=False)
    summary = merged.groupby('TrackID')['ratio'].mean().reset_index()
    summary.to_csv(os.path.join(args.out_csv, 'time_in_contact_summary.csv'), index=False)
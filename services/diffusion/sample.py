# Toy diffusion sampler: creates a small PNG and metadata
from PIL import Image, ImageDraw
import numpy as np, json
from pathlib import Path

def sample(cond: dict, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # create a toy image (256x256) visualizing drought severity
    img = Image.new('RGB', (256,256), color=(200,200,200))
    d = ImageDraw.Draw(img)
    days = int(cond.get('days', 30))
    severity = min(255, max(0, int(days * 6)))
    d.rectangle([0,0,256,256], fill=(255, 255-severity, 200-severity))
    img_path = out_dir / 'state_map.png'
    img.save(img_path)
    # layers: small numpy array
    layers = np.zeros((3,64,64), dtype=np.float32)
    layers[0] += days/100.0  # vegetation proxy
    layers[1] += (100-days)/100.0 # water proxy
    npy_path = out_dir / 'state_layers.npy'
    np.save(npy_path, layers)
    meta = {
        'cond': cond,
        'seed': 42
    }
    meta_path = out_dir / 'metadata.json'
    json.dump(meta, open(meta_path, 'w'))
    return str(img_path), str(npy_path), str(meta_path)

if __name__ == '__main__':
    sample({'scenario':'drought','days':30}, Path('./data/sims/demo'))
